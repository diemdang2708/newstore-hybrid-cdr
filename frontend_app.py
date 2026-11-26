import html
import math
import os
import random
import re
from datetime import datetime, timedelta, timezone

VN_TZ = timezone(timedelta(hours=7))
from typing import Any, Dict, List, Optional, Tuple

import altair as alt
import pandas as pd
import requests
import streamlit as st

API_BASE = os.getenv("NEWSTORE_API_URL", "http://127.0.0.1:8000/api/v1")


# HẰNG SỐ GIAO DIỆN
GRID_COLS = 5           # số sản phẩm trên 1 hàng của lưới chính
PAGE_SIZE = 40          # 5 cột x 8 hàng = tối đa 40 sản phẩm / trang
REC_CARD_SLOTS = 4      # số thẻ trong khung "Gợi ý dành riêng cho bạn"
SLA_MS = 100            # ngưỡng SLA vẽ trên biểu đồ độ trễ
SHOW_SOLD_COUNT = False # False = ẩn "Đã bán N" (shop mới); số đã bán chỉ dùng để sắp xếp
OPS_WINDOW_DAYS = 7     # KPI "Tổng lượt tương tác ghi nhận (7 ngày qua)"
FONT_FAMILY = "Roboto"

# Tên hiển thị tiếng Việt cho 3 thành phần điểm của mô hình Hybrid

COMPONENT_LABELS = {
    "content": "Nội dung sản phẩm",
    "neural": "Mạng nơ-ron",
    "calibration": "Cân bằng danh mục",
}
COMPONENT_COLORS = ["#1f7a6a", "#f5a524", "#a5dfa0"]

PREFERRED_CATEGORIES = [
    "Chăm Sóc Tóc Và Da Đầu",
    "Chăm Sóc Da Mặt",
    "Chăm Sóc Cơ Thể",
    "Chăm Sóc Cá Nhân",
    "Trang Điểm"
]

# Icon đường dẫn SVG cho khung chính sách ở trang chi tiết
POLICY_ITEMS = [
    (
        '<svg viewBox="0 0 24 24"><path d="M14 18V6a2 2 0 0 0-2-2H4a2 2 0 0 0-2 2v11a1 1 0 0 0 1 1h2"/><path d="M15 18H9"/><path d="M19 18h2a1 1 0 0 0 1-1v-3.65a1 1 0 0 0-.22-.624l-3.48-4.35A1 1 0 0 0 17.52 8H14"/><circle cx="17" cy="18" r="2"/><circle cx="7" cy="18" r="2"/></svg>',
        "Miễn phí vận chuyển",
    ),
    (
        '<svg viewBox="0 0 24 24"><circle cx="12" cy="12" r="10"/><polyline points="12 6 12 12 16 14"/></svg>',
        "Giao nhanh 2H",
    ),
    (
        '<svg viewBox="0 0 24 24"><path d="M20 13c0 5-3.5 7.5-7.66 8.95a1 1 0 0 1-.67-.01C7.5 20.5 4 18 4 13V6a1 1 0 0 1 1-1c2 0 4.5-1.2 6.24-2.72a1.17 1.17 0 0 1 1.52 0C14.51 3.81 17 5 19 5a1 1 0 0 1 1 1z"/><path d="m9 12 2 2 4-4"/></svg>',
        "Đền bù 100%",
    ),
    (
        '<svg viewBox="0 0 24 24"><path d="M3 12a9 9 0 1 0 9-9 9.75 9.75 0 0 0-6.74 2.74L3 8"/><path d="M3 3v5h5"/></svg>',
        "Đổi trả 30 ngày",
    ),
]

st.set_page_config(
    page_title="NEW STORE - Mỹ Phẩm Chính Hãng & Chuẩn Làn Da Việt",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# TỰ ĐỘNG KHỞI CHẠY BACKEND FASTAPI NGẦM TRONG CÙNG TIẾN TRÌNH
import threading
import time
import uvicorn

@st.cache_resource(show_spinner="Đang nạp mô hình AI và khởi động máy chủ dữ liệu...")
def _start_embedded_backend():
    # Nếu cổng 8000 đã chạy sẵn thì dùng luôn
    try:
        if requests.get("http://127.0.0.1:8000/", timeout=1).status_code == 200:
            return True, ""
    except Exception:
        pass

    try:
        from backend_api import app as fastapi_app
    except Exception as exc:
        import traceback
        return False, traceback.format_exc()

    def _run_server():
        uvicorn.run(fastapi_app, host="127.0.0.1", port=8000, log_level="warning")

    thread = threading.Thread(target=_run_server, daemon=True)
    thread.start()

    for _ in range(60):
        try:
            if requests.get("http://127.0.0.1:8000/", timeout=1).status_code == 200:
                return True, ""
        except Exception:
            time.sleep(0.25)
    return False, "Máy chủ FastAPI chưa phản hồi trên cổng 8000."

_ok, _err = _start_embedded_backend()
if not _ok and _err:
    st.error(f"Lỗi nạp Backend: {_err}")


# Các khung được bắt bằng st.container(key=...) -> class "st-key-<key>" ổn định hơn trên Streamlit mới.

_CSS = """
<style>
  /* ---------- 0. FONT TOÀN TRANG (không đụng tới icon Material của Streamlit) ---------- */
  html, body, .stApp,
  .stApp p, .stApp div, .stApp label, .stApp input, .stApp textarea, .stApp button,
  .stApp td, .stApp th, .stApp li, .stApp a, .stApp h1, .stApp h2, .stApp h3, .stApp h4,
  .stApp span:not([data-testid="stIconMaterial"]):not([class*="material"]) {
    font-family: __FONT__, 'Helvetica Neue', Helvetica, sans-serif !important;
  }
  html, body, .stApp { color: #222222; }
  .stApp { background-color: #f6f7f5; }

  /* Ẩn Sidebar, Header, thanh công cụ mặc định của Streamlit */
  section[data-testid="stSidebar"],
  [data-testid="collapsedControl"],
  header[data-testid="stHeader"],
  [data-testid="stToolbar"],
  [data-testid="stDecoration"],
  footer {
    display: none !important;
  }
  .block-container {
    padding-top: 0.6rem !important;
    padding-bottom: 2.5rem !important;
    max-width: 1420px;
  }

  /* ---------- KHUNG THẺ CHUNG (st.container(key="card_...")) ---------- */
  div[class*="st-key-card_"] {
    background-color: #ffffff;
    border: 1px solid #e5e7eb;
    border-radius: 12px;
    padding: 16px 18px;
  }

  /* ---------- 1. THANH CHUYỂN CHẾ ĐỘ (CỬA HÀNG | PHÂN TÍCH NỘI BỘ) ---------- */
  .st-key-top_tabs {
    border-bottom: 1px solid #e5e7eb;
    margin-bottom: 8px;
  }
  .st-key-top_tabs div[data-testid="stHorizontalBlock"] { align-items: center; gap: 0.5rem; }
  .st-key-top_tabs button {
    background: transparent !important;
    border: none !important;
    border-bottom: 3px solid transparent !important;
    border-radius: 0 !important;
    box-shadow: none !important;
    min-height: 46px !important;
    padding: 4px 8px !important;
    display: flex;
    align-items: center;
    justify-content: center;
  }
  .st-key-top_tabs button p {
    font-size: 15px !important;
    font-weight: 700 !important;
    line-height: 1.2 !important;
    margin: 0 !important;
    white-space: nowrap;
  }
  .st-key-top_tabs button[kind="secondary"],
  .st-key-top_tabs button[kind="secondary"] p { color: #6b7280 !important; }
  .st-key-top_tabs button[kind="secondary"]:hover,
  .st-key-top_tabs button[kind="secondary"]:hover p { color: #255c3c !important; }
  .st-key-top_tabs button[kind="primary"],
  .st-key-top_tabs button[kind="primary"] p { color: #255c3c !important; }
  .st-key-top_tabs button[kind="primary"] { border-bottom: 3px solid #255c3c !important; }

  /* ---------- 2. HEADER CỬA HÀNG XANH LÁ ĐẬM ---------- */
  div[class*="st-key-hsk_header"] {
    background-color: #255c3c;
    border-radius: 10px;
    padding: 14px 24px;
    margin-bottom: 10px;
  }
  div[class*="st-key-hsk_header"] div[data-testid="stHorizontalBlock"] {
    align-items: center !important;
    gap: 16px;
  }
  div[class*="st-key-hsk_header"] div[data-testid="stColumn"] {
    display: flex;
    flex-direction: column;
    justify-content: center;
  }
  div[class*="st-key-hsk_header"] div[data-testid="stMarkdownContainer"] { margin: 0 !important; }
  .hsk-logo-text {
    color: #ffffff;
    font-size: 30px;
    font-weight: 800;
    letter-spacing: 1px;
    line-height: 1;
    margin: 0;
    padding: 0;
  }
  div[class*="st-key-hsk_header"] div[data-baseweb="input"],
  div[class*="st-key-hsk_header"] div[data-baseweb="base-input"] {
    background-color: #ffffff !important;
    border-radius: 8px !important;
    border: none !important;
  }
  div[class*="st-key-hsk_header"] input {
    color: #222222 !important;
    font-size: 14px !important;
  }
  div[class*="st-key-hsk_header"] div[data-testid="stTextInput"] { margin: 0; }
  /* Nút Đăng nhập / Đăng ký và nút Giỏ hàng trên thanh xanh */
  .st-key-toggle_auth_btn button,
  .st-key-toggle_cart_btn button {
    background-color: transparent !important;
    border: 1px solid rgba(255, 255, 255, 0.85) !important;
    color: #ffffff !important;
    border-radius: 8px !important;
    box-shadow: none !important;
    min-height: 42px !important;
    padding: 6px 12px !important;
    white-space: nowrap !important;
    position: relative;
    overflow: visible !important;
  }
  .st-key-toggle_auth_btn button p,
  .st-key-toggle_cart_btn button p {
    color: #ffffff !important;
    font-size: 14px !important;
    font-weight: 700 !important;
    margin: 0 !important;
  }
  .st-key-toggle_auth_btn button:hover,
  .st-key-toggle_cart_btn button:hover { background-color: rgba(255, 255, 255, 0.16) !important; }
  .st-key-toggle_cart_btn button span[data-testid="stIconMaterial"] { font-size: 22px !important; color: #ffffff !important; }
  /* Trang chi tiết: nút Đăng nhập / Đăng ký không viền */
  .st-key-hsk_header_flat .st-key-toggle_auth_btn button { border: none !important; }

  /* ---------- 3. DẢI DANH MỤC NGANG ---------- */
  .st-key-cat_strip {
    background-color: #ffffff;
    border: 1px solid #e5e7eb;
    border-radius: 10px;
    padding: 0 10px;
    margin-bottom: 14px;
  }
  .st-key-cat_strip div[data-testid="stHorizontalBlock"] { align-items: stretch; gap: 0; }
  .st-key-cat_strip button {
    background: transparent !important;
    border: none !important;
    border-bottom: 3px solid transparent !important;
    border-radius: 0 !important;
    box-shadow: none !important;
    min-height: 54px !important;
    padding: 0 6px !important;
    display: flex;
    align-items: center;
    justify-content: center;
    color: #333333 !important;
  }
  .st-key-cat_strip button p {
    font-size: 15px !important;
    font-weight: 700 !important;
    line-height: 1.2 !important;
    margin: 0 !important;
    white-space: nowrap;
    color: inherit !important;
  }
  .st-key-cat_strip button:hover { background: #f3faf5 !important; color: #255c3c !important; }
  .st-key-cat_strip button[kind="primary"] {
    color: #255c3c !important;
    border-bottom: 3px solid #f57224 !important;
  }

  /* ---------- 4. KHUNG GỢI Ý DÀNH RIÊNG CHO BẠN (THẺ XANH LÁ NHẠT) ---------- */
  .st-key-rec_section {
    background-color: #ffffff;
    border: 1px solid #dfe8e2;
    border-radius: 12px;
    padding: 14px 16px 16px 16px;
    margin-bottom: 16px;
  }
  .rec-header-title {
    color: #1b4d32;
    font-size: 16px;
    font-weight: 800;
    text-transform: uppercase;
    letter-spacing: 0.3px;
    padding-left: 10px;
    border-left: 4px solid #f57224;
    margin-bottom: 4px;
  }
  div[class*="st-key-rec_card_"] {
    position: relative;
    background-color: #e8f5ec;
    border: 1px solid #bfe3cb;
    border-radius: 10px;
    padding: 10px;
    transition: box-shadow 0.15s ease, border-color 0.15s ease, transform 0.15s ease;
  }
  div[class*="st-key-rec_card_"]:hover {
    border-color: #255c3c;
    box-shadow: 0 4px 12px rgba(37, 92, 60, 0.2);
    transform: translateY(-2px);
  }
  .rec-card-top { display: flex; align-items: flex-start; gap: 10px; margin-bottom: 4px; }
  .rec-thumb {
    width: 68px;
    height: 68px;
    object-fit: contain;
    flex-shrink: 0;
    background: #ffffff;
    border-radius: 6px;
    border: 1px solid #d3ebdb;
  }
  .rec-info { flex: 1; min-width: 0; }
  .rec-brand {
    color: #255c3c;
    font-size: 11.5px;
    font-weight: 700;
    margin-bottom: 1px;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
  }
  .rec-card-name {
    color: #222222;
    font-size: 12px;
    line-height: 1.35;
    height: 32px;
    overflow: hidden;
    display: -webkit-box;
    -webkit-line-clamp: 2;
    -webkit-box-orient: vertical;
    margin-bottom: 4px;
  }
  .rec-old-row { display: flex; align-items: center; gap: 4px; min-height: 16px; }
  .rec-old-price { color: #6b7280; font-size: 11px; text-decoration: line-through; }
  .rec-disc-tag {
    background-color: #f57224;
    color: #ffffff;
    font-size: 10px;
    font-weight: 700;
    padding: 1px 4px;
    border-radius: 3px;
  }
  .rec-sale-price { color: #d9531e; font-size: 15px; font-weight: 800; margin-top: 1px; }

  /* ---------- 5. THANH LỌC + SẮP XẾP + LƯỚI SẢN PHẨM 5 CỘT ---------- */
  div[data-baseweb="select"] > div {
    background-color: #ffffff !important;
    border: 1px solid #d1d5db !important;
    border-radius: 8px !important;
  }
  .sort-label { padding-top: 8px; font-weight: 700; text-align: right; color: #374151; font-size: 14px; }
  div.st-key-sort_best_btn div.stButton > button,
  div.st-key-sort_asc_btn div.stButton > button,
  div.st-key-sort_desc_btn div.stButton > button {
    background-color: #ffffff !important;
    color: #374151 !important;
    border: 1px solid #d1d5db !important;
    border-radius: 8px !important;
    min-height: 40px !important;
    white-space: nowrap !important;
  }
  div.st-key-sort_best_btn div.stButton > button p,
  div.st-key-sort_asc_btn div.stButton > button p,
  div.st-key-sort_desc_btn div.stButton > button p { font-size: 13.5px !important; font-weight: 700 !important; }
  div.st-key-sort_best_btn div.stButton > button[kind="primary"],
  div.st-key-sort_asc_btn div.stButton > button[kind="primary"],
  div.st-key-sort_desc_btn div.stButton > button[kind="primary"] {
    background-color: #e8f5ec !important;
    color: #1b4d32 !important;
    border-color: #255c3c !important;
  }

  div[class*="st-key-pcard_"] {
    position: relative;
    background-color: #ffffff;
    border: 1px solid #e5e7eb;
    border-radius: 10px;
    padding: 10px 10px 12px 10px;
    transition: box-shadow 0.15s ease, border-color 0.15s ease, transform 0.15s ease;
  }
  div[class*="st-key-pcard_"]:hover {
    border-color: #255c3c;
    box-shadow: 0 6px 16px rgba(37, 92, 60, 0.18);
    transform: translateY(-2px);
  }
  .prod-img-box {
    position: relative;
    width: 100%;
    height: 160px;
    display: flex;
    align-items: center;
    justify-content: center;
    background: #ffffff;
    margin-bottom: 8px;
    overflow: hidden;
  }
  .prod-img-box img { max-height: 156px; max-width: 100%; object-fit: contain; }
  .img-disc-tag {
    position: absolute;
    top: 0;
    left: 0;
    background-color: #f57224;
    color: #ffffff;
    font-size: 11.5px;
    font-weight: 700;
    padding: 2px 7px;
    border-radius: 4px;
  }
  .hsk-card-brand {
    color: #255c3c;
    font-size: 12px;
    font-weight: 700;
    margin-bottom: 2px;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
  }
  .hsk-card-title {
    color: #222222;
    font-size: 13px;
    line-height: 1.35;
    height: 35px;
    overflow: hidden;
    display: -webkit-box;
    -webkit-line-clamp: 2;
    -webkit-box-orient: vertical;
    margin-bottom: 6px;
  }
  .hsk-old-price { color: #6b7280; text-decoration: line-through; font-size: 12px; min-height: 16px; display: block; }
  .hsk-sale-price { color: #d9531e; font-size: 17px; font-weight: 800; margin: 1px 0 6px 0; }
  .hsk-rating { font-size: 11.5px; color: #4b5563; margin: 0 0 6px 0; }
  .hsk-star { color: #f5b301; }

  /* Lớp phủ trong suốt: bấm vào bất kỳ chỗ nào của thẻ để mở chi tiết */
  div[class*="st-key-open_"] {
    position: absolute !important;
    top: 0;
    left: 0;
    right: 0;
    bottom: 0;
    width: 100% !important;
    height: 100% !important;
    margin: 0 !important;
    z-index: 5;
  }
  div[class*="st-key-open_"] div.stButton,
  div[class*="st-key-open_"] button { width: 100% !important; height: 100% !important; }
  div[class*="st-key-open_"] button { opacity: 0; cursor: pointer; }
  /* Nút thêm giỏ hàng nằm trên lớp phủ */
  div[class*="st-key-add_"] { position: relative !important; z-index: 10; }
  div[class*="st-key-add_"] button { min-height: 36px !important; }
  div[class*="st-key-add_"] button p { font-size: 12.5px !important; font-weight: 700 !important; margin: 0 !important; }
  div[class*="st-key-add_"] button span[data-testid="stIconMaterial"] { font-size: 19px !important; }

  /* Nút chính (cam) dùng chung */
  div.stButton > button[kind="primary"] {
    background-color: #f57224 !important;
    border-color: #f57224 !important;
    color: #ffffff !important;
    font-weight: 700 !important;
  }
  div.stButton > button[kind="primary"] p { color: #ffffff !important; }
  div.stButton > button[kind="primary"]:hover {
    background-color: #d9531e !important;
    border-color: #d9531e !important;
  }
  /* Các tab điều hướng đã đặt màu riêng nên không bị nút cam chung ghi đè */
  .st-key-top_tabs div.stButton > button[kind="primary"],
  .st-key-top_tabs div.stButton > button[kind="primary"]:hover {
    background-color: transparent !important;
    border-bottom-color: #255c3c !important;
  }
  .st-key-top_tabs div.stButton > button[kind="primary"] p { color: #255c3c !important; }
  .st-key-cat_strip div.stButton > button[kind="primary"],
  .st-key-cat_strip div.stButton > button[kind="primary"]:hover {
    background-color: transparent !important;
    border-color: transparent !important;
    border-bottom-color: #f57224 !important;
  }
  .st-key-cat_strip div.stButton > button[kind="primary"]:hover { background-color: #f3faf5 !important; }
  .st-key-cat_strip div.stButton > button[kind="primary"] p { color: #255c3c !important; }
  /* Nút sắp xếp đang chọn: chữ xanh đậm (không bị chữ trắng của nút cam chung ghi đè) */
  div.st-key-sort_best_btn div.stButton > button[kind="primary"] p,
  div.st-key-sort_asc_btn div.stButton > button[kind="primary"] p,
  div.st-key-sort_desc_btn div.stButton > button[kind="primary"] p { color: #1b4d32 !important; }
  div.st-key-sort_best_btn div.stButton > button[kind="primary"]:hover,
  div.st-key-sort_asc_btn div.stButton > button[kind="primary"]:hover,
  div.st-key-sort_desc_btn div.stButton > button[kind="primary"]:hover {
    background-color: #d9efe0 !important;
    border-color: #255c3c !important;
  }

  /* ---------- 6. TRANG CHI TIẾT SẢN PHẨM ---------- */
  .detail-breadcrumb { font-size: 12.5px; color: #555555; padding-top: 8px; }
  .detail-breadcrumb strong { color: #111827; font-weight: 700; }
  .detail-breadcrumb .crumb-sep { color: #9ca3af; margin: 0 5px; }
  div.st-key-back_to_store_btn div.stButton > button {
    background: transparent !important;
    border: none !important;
    box-shadow: none !important;
    color: #255c3c !important;
    white-space: nowrap !important;
  }
  div.st-key-back_to_store_btn div.stButton > button p { font-size: 13px !important; font-weight: 700 !important; color: #255c3c !important; }
  .detail-brand-pill {
    display: inline-block;
    background: #255c3c;
    color: #ffffff;
    font-weight: 700;
    font-size: 11.5px;
    padding: 3px 10px;
    border-radius: 4px;
    text-transform: uppercase;
    margin-bottom: 8px;
  }
  .detail-title { font-size: 20px; font-weight: 700; color: #111827; line-height: 1.35; margin-bottom: 2px; }
  .detail-subtitle { font-size: 13.5px; color: #374151; margin-bottom: 8px; }
  .flash-badge {
    display: inline-block;
    background: #f57224;
    color: #ffffff;
    font-size: 11px;
    font-weight: 700;
    padding: 2px 8px;
    border-radius: 4px;
    margin-right: 8px;
  }
  .detail-stars { color: #f5b301; font-size: 14px; letter-spacing: 1px; }
  .detail-price-box {
    background: #fff7f1;
    border: 1px solid #fde3d1;
    border-radius: 10px;
    padding: 12px 16px;
    margin: 10px 0 12px 0;
  }
  .detail-sale-price { color: #d9531e; font-size: 28px; font-weight: 800; }
  .detail-vat-note { font-size: 12.5px; color: #374151; margin-left: 8px; }
  .detail-market-row { font-size: 13px; color: #4b5563; margin-top: 6px; }
  .detail-market-row .old { text-decoration: line-through; font-weight: 700; color: #6b7280; }
  .detail-market-row .save-chip {
    display: inline-block;
    background: #ffe8d6;
    color: #d9531e;
    font-weight: 700;
    padding: 1px 8px;
    border-radius: 10px;
    margin-left: 6px;
  }
  .vol-pill {
    display: inline-block;
    border: 1.5px solid #f0b08a;
    background: #fff7f1;
    color: #333333;
    font-weight: 700;
    font-size: 12.5px;
    padding: 3px 14px;
    border-radius: 14px;
    margin: 4px 0 10px 0;
  }
  .qty-box {
    text-align: center;
    font-weight: 700;
    border: 1px solid #d1d5db;
    border-radius: 4px;
    padding: 3px 0;
    background: #ffffff;
  }
  div.st-key-det_qty_minus div.stButton > button,
  div.st-key-det_qty_plus div.stButton > button {
    background: transparent !important;
    border: none !important;
    box-shadow: none !important;
    color: #374151 !important;
    font-size: 18px !important;
  }
  div.st-key-det_buy_now_btn div.stButton > button {
    background-color: #b9532f !important;
    border-color: #b9532f !important;
    color: #ffffff !important;
  }
  div.st-key-det_buy_now_btn div.stButton > button p { color: #ffffff !important; font-weight: 700 !important; }
  div.st-key-det_add_cart_btn div.stButton > button,
  div.st-key-det_buy_now_btn div.stButton > button {
    min-height: 42px !important;
    letter-spacing: 0.3px;
  }
  div.st-key-det_add_cart_btn div.stButton > button p,
  div.st-key-det_buy_now_btn div.stButton > button p { font-size: 13.5px !important; font-weight: 700 !important; margin: 0 !important; }
  .detail-thumb {
    width: 100%;
    aspect-ratio: 1 / 1;
    object-fit: contain;
    border: 1px solid #e5e7eb;
    border-radius: 4px;
    background: #ffffff;
  }
  .detail-thumb.sel { border: 2px solid #255c3c; }
  div[class*="st-key-thumb_"] div.stButton > button {
    background: transparent !important;
    border: none !important;
    box-shadow: none !important;
    min-height: 16px !important;
    padding: 0 !important;
    color: #255c3c !important;
    font-size: 11px !important;
  }
  /* Khung chính sách: chữ đậm */
  .policy-box {
    min-height: 300px;
    display: flex;
    flex-direction: column;
    justify-content: space-evenly;
    gap: 6px;
    font-size: 14px;
    color: #111827;
  }
  .policy-row { display: flex; align-items: center; gap: 10px; }
  .policy-row span { font-weight: 700; }
  .policy-row svg {
    width: 22px;
    height: 22px;
    flex-shrink: 0;
    stroke: #255c3c;
    fill: none;
    stroke-width: 1.8;
    stroke-linecap: round;
    stroke-linejoin: round;
  }
  /* Tab Mô tả / Thông số / Thành phần / Hướng dẫn sử dụng / Hỏi đáp */
  button[data-baseweb="tab"], button[role="tab"] { font-size: 14.5px; font-weight: 500; }
  button[data-baseweb="tab"][aria-selected="true"], button[role="tab"][aria-selected="true"] { color: #111827 !important; font-weight: 700; }
  div[data-baseweb="tab-highlight"] { background-color: #255c3c !important; }
  /* Bảng thông số: cột Thuộc tính tô đậm + nền xanh nhạt */
  .spec-table { width: 100%; border-collapse: collapse; font-size: 14px; background: #ffffff; border: 1px solid #e5e7eb; border-radius: 8px; overflow: hidden; }
  .spec-table thead th {
    background: #f3f4f6;
    color: #374151;
    text-align: left;
    padding: 10px 14px;
    font-weight: 700;
    border-bottom: 1px solid #e5e7eb;
  }
  .spec-table tbody th {
    width: 28%;
    background: #e8f5ec;
    color: #1b4d32;
    text-align: left;
    padding: 10px 14px;
    font-weight: 700;
    border-bottom: 1px solid #d3ebdb;
  }
  .spec-table tbody td { padding: 10px 14px; color: #222222; border-bottom: 1px solid #f0f1f3; }
  .rich-desc-container { font-size: 13.5px; line-height: 1.68; color: #222222; padding: 6px 2px; }
  .rich-desc-p { margin: 0 0 10px 0; }
  .rich-desc-variant { font-size: 14.5px; font-weight: 700; color: #255c3c; margin: 14px 0 6px 0; }
  .rich-desc-question { font-size: 14px; font-weight: 700; color: #111827; margin: 12px 0 5px 0; }
  .rich-desc-bullet { margin: 0 0 5px 14px; }

  /* ---------- 7. BANNER, KPI, BIỂU ĐỒ, BẢNG TRANG PHÂN TÍCH NỘI BỘ ---------- */
  .st-key-ops_banner {
    background-color: #255c3c;
    border-radius: 12px;
    padding: 18px 22px 18px 22px;
    margin-bottom: 14px;
  }
  .ops-banner-title { color: #ffffff; font-size: 22px; font-weight: 800; margin-bottom: 4px; }
  .st-key-ops_banner div[data-testid="stHorizontalBlock"] { gap: 0.6rem; }
  .st-key-ops_banner button {
    min-height: 42px !important;
    border-radius: 8px !important;
    box-shadow: none !important;
    white-space: nowrap !important;
  }
  .st-key-ops_banner button p { font-size: 14.5px !important; font-weight: 700 !important; margin: 0 !important; }
  .st-key-ops_banner button[kind="secondary"] {
    background-color: transparent !important;
    border: 1px solid rgba(255, 255, 255, 0.85) !important;
    color: #ffffff !important;
  }
  .st-key-ops_banner button[kind="secondary"] p { color: #ffffff !important; }
  .st-key-ops_banner button[kind="secondary"]:hover { background-color: rgba(255, 255, 255, 0.16) !important; }
  .st-key-ops_banner button[kind="primary"] {
    background-color: #f57224 !important;
    border: 1px solid #f57224 !important;
    color: #ffffff !important;
  }
  .ops-chart-title {
    text-align: center;
    font-weight: 800;
    font-size: 15.5px;
    color: #1b4d32;
    margin-bottom: 6px;
  }
  .ops-kpi-card {
    background: #ffffff;
    border: 1px solid #e5e7eb;
    border-left: 5px solid #255c3c;
    border-radius: 10px;
    padding: 16px 12px;
    text-align: center;
    height: 100%;
    box-shadow: 0 1px 3px rgba(0, 0, 0, 0.05);
  }
  .ops-kpi-label { font-size: 13px; color: #374151; font-weight: 700; min-height: 38px; margin-bottom: 6px; }
  .ops-kpi-value { font-size: 26px; font-weight: 800; color: #255c3c; }
  .ops-table-wrap {
    border: 1px solid #e5e7eb;
    border-radius: 10px;
    overflow: auto;
    max-height: 430px;
    margin-top: 8px;
    background: #ffffff;
  }
  .ops-table { width: 100%; border-collapse: collapse; font-size: 12.5px; background: #ffffff; }
  .ops-table thead th {
    background-color: #255c3c;
    color: #ffffff;
    text-align: left;
    padding: 11px 12px;
    font-weight: 700;
    position: sticky;
    top: 0;
  }
  .ops-table tbody td { padding: 9px 12px; border-bottom: 1px solid #f3f4f6; }
  .ops-table tbody tr:nth-child(even) td { background: #f7faf8; }
  .ops-table tbody tr:hover td { background: #eef7f1; }
  .ev-pill, .status-pill {
    display: inline-block;
    padding: 2px 10px;
    border-radius: 999px;
    font-size: 11.5px;
    font-weight: 700;
    white-space: nowrap;
  }
  .ev-view, .ev-click { background: #e0f2fe; color: #075985; }
  .ev-add_to_cart { background: #ffedd5; color: #9a3412; }
  .ev-remove_from_cart { background: #fee2e2; color: #991b1b; }
  .ev-purchase { background: #dcfce7; color: #166534; }
  .status-pill { background: #dcfce7; color: #166534; }
</style>
"""
st.markdown(_CSS.replace("__FONT__", FONT_FAMILY), unsafe_allow_html=True)


# HÀM TIỆN ÍCH ĐỊNH DẠNG

def format_vnd(val: Any) -> str:
    return f"{int(val or 0):,}".replace(",", ".") + "đ"
def format_vnd_symbol(val: Any) -> str:
    """Định dạng '267.000 ₫' dùng cho trang chi tiết."""
    return f"{int(val or 0):,}".replace(",", ".") + " ₫"
def format_count(n: Any) -> str:
    """215800 -> '215.8k'; số nhỏ giữ nguyên."""
    n = int(n or 0)
    if n >= 1000:
        return f"{n / 1000:.1f}k"
    return str(n)
def calc_discount(price: int, orig_price: int, disc_pct: int) -> int:
    if disc_pct and disc_pct > 0:
        return int(disc_pct)
    if orig_price > price > 0:
        return int(round((orig_price - price) / orig_price * 100))
    return 0
def get_rating(prod: Dict[str, Any]) -> Tuple[Optional[float], Optional[int]]:
    """Backend hiện chưa trả điểm đánh giá; nếu sau này có các trường này thì giao diện tự hiển thị."""
    rating: Optional[float] = None
    for key in ("rating", "rating_avg", "avg_rating", "average_rating"):
        try:
            val = float(prod.get(key))
            if val > 0:
                rating = val
                break
        except (TypeError, ValueError):
            continue
    reviews: Optional[int] = None
    for key in ("review_count", "reviews", "num_reviews", "rating_count"):
        try:
            val_i = int(prod.get(key))
            if val_i >= 0:
                reviews = val_i
                break
        except (TypeError, ValueError):
            continue
    return rating, reviews
def build_breadcrumb(prod: Dict[str, Any]) -> List[str]:
    """Tách category_path thành các cấp; nếu trống thì ghép từ category_lvl1/lvl2/leaf."""
    raw = str(prod.get("category_path") or "").strip()
    # Chỉ tách theo '>' '»' '›' '→' '|' hoặc dấu '/' dính liền chữ (tránh cắt 'Kem Dưỡng / Dầu Dưỡng')
    parts = [p.strip() for p in re.split(r"\s*(?:>|»|›|→|\|)\s*|(?<=\S)/(?=\S)", raw) if p and p.strip()]
    if not parts:
        for key in ("category_lvl1", "category_lvl2", "category_leaf"):
            v = str(prod.get(key) or "").strip()
            if v:
                parts.append(v)
    if parts and parts[0].lower() == "trang chủ":
        parts = parts[1:]
    dedup: List[str] = []
    for p in parts:
        if not dedup or dedup[-1].lower() != p.lower():
            dedup.append(p)
    return dedup
def parse_ts(value: Any) -> Optional[datetime]:
    try:
        return datetime.strptime(str(value), "%Y-%m-%d %H:%M:%S")
    except Exception:
        return None
def format_ts_vi(value: Any) -> str:
    """'2026-11-20 10:13:54' -> '20/11/2026 10:13:54 SA' (SA = sáng, CH = chiều)."""
    dt = parse_ts(value)
    if dt is None:
        return str(value)
    return dt.strftime("%d/%m/%Y %I:%M:%S") + (" SA" if dt.hour < 12 else " CH")

def df_to_csv_bytes(df: pd.DataFrame) -> bytes:
    """utf-8-sig để Excel đọc đúng tiếng Việt."""
    return df.to_csv(index=False).encode("utf-8-sig")

EVENT_LABELS = {
    "view": "Xem sản phẩm",
    "click": "Nhấp xem chi tiết",
    "add_to_cart": "Thêm vào giỏ",
    "remove_from_cart": "Xóa khỏi giỏ",
    "purchase": "Mua hàng",
}
def short_model_name(mode_label: Any) -> str:
    text = str(mode_label or "")
    if "Hybrid" in text:
        return "HybridNeuralCDR"
    if text:
        return "Content (dự phòng)"
    return "HybridNeuralCDR"

_ABBR_RE = re.compile(r"\b(?:TP|TX|TT|Tp|Q|P|Dr|Mr|Ms|Mrs|St|Co|Ltd|Inc|No)\.(?=\s)")
def format_rich_vietnamese_text(raw_text: str) -> str:
    """Chuẩn hóa định dạng đoạn văn, câu hỏi và danh sách gạch đầu dòng tiếng Việt."""
    if not raw_text or not raw_text.strip():
        return "<p class='rich-desc-p'>Thông tin đang được cập nhật từ nhà sản xuất.</p>"
    txt = re.sub(r"\s+", " ", raw_text).strip()
    txt = html.escape(txt)
    txt = re.sub(
        r"(?:^|\s+)(\d+\.\s+[^.!?:]{5,120}?)(?=\s+(?:Thành phần|Công dụng|Ưu thế|Đối tượng|Hướng dẫn|Cách dùng|Công thức|Với thành phần|Kết cấu|Sản phẩm|Sữa|Nước|Kem|Gel|Tinh))",
        r"\n\n[[VARIANT]]\1[[/VARIANT]]\n",
        txt,
    )
    txt = re.sub(
        r"(?:^|\s+)([A-ZÀ-Ỹ][^.!?]{10,125}\?)",
        r"\n\n[[QUESTION]]\1[[/QUESTION]]\n",
        txt,
    )
    label_patterns = [
        r"Đối tượng sử dụng[^:]{0,70}:",
        r"Phù hợp với[^:]{0,55}:",
        r"Ưu thế nổi bật[^:]{0,70}:",
        r"Công dụng chính[^:]{0,70}:",
        r"Công dụng[^:]{0,45}:",
        r"Hiệu quả nổi bật[^:]{0,70}:",
        r"Độ an toàn[^:]{0,70}:",
        r"Độ lành tính:",
        r"Công thức không chứa:",
        r"Thành phần chính:",
        r"Thành phần chi tiết:",
        r"Thành phần đầy đủ:",
        r"Hướng dẫn bảo quản[^:]{0,70}:",
        r"Hướng dẫn sử dụng[^:]{0,55}:",
        r"Cách sử dụng:",
        r"Cách dùng:",
        r"Lưu ý:",
        r"Xuất xứ thương hiệu:",
        r"Nơi sản xuất:",
        r"Hạn sử dụng:",
        r"Quy cách đóng gói:",
    ]
    combined_label_re = r"(?:^|\s+)(" + "|".join(label_patterns) + r")"
    txt = re.sub(combined_label_re, r"\n\n<strong>\1</strong>", txt)
    txt = re.sub(r"\s*[•▪]\s*", r"\n• ", txt)
    paragraphs = [p.strip() for p in txt.split("\n") if p.strip()]
    html_parts: List[str] = []
    for p in paragraphs:
        if p.startswith("[[VARIANT]]") and p.endswith("[[/VARIANT]]"):
            clean_v = p.replace("[[VARIANT]]", "").replace("[[/VARIANT]]", "")
            html_parts.append(f"<div class='rich-desc-variant'>{clean_v}</div>")
        elif p.startswith("[[QUESTION]]") and p.endswith("[[/QUESTION]]"):
            clean_q = p.replace("[[QUESTION]]", "").replace("[[/QUESTION]]", "")
            html_parts.append(f"<div class='rich-desc-question'>{clean_q}</div>")
        elif p.startswith("• "):
            html_parts.append(f"<div class='rich-desc-bullet'>{p}</div>")
        
        else:
            # >>> SỬA: bảo vệ chữ viết tắt, chỉ chia đoạn khi quá dài, không để câu mồ côi <<<
            protected = _ABBR_RE.sub(lambda m: m.group(0)[:-1] + "∯", p)
            sentences = [
                s.replace("∯", ".")
                for s in re.split(r"(?<=[.!])\s+(?=[A-ZÀ-Ỹ0-9])", protected)
            ]
            if len(sentences) > 4:
                chunks = [sentences[i : i + 3] for i in range(0, len(sentences), 3)]
                if len(chunks) > 1 and len(chunks[-1]) == 1:
                    chunks[-2].extend(chunks.pop())   # gộp câu lẻ cuối vào đoạn trước
                for ch in chunks:
                    html_parts.append(f"<p class='rich-desc-p'>{' '.join(ch)}</p>")
            else:
                html_parts.append(f"<p class='rich-desc-p'>{p}</p>")


    return "".join(html_parts)

def api_get(path: str, params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    resp = requests.get(f"{API_BASE}{path}", params=params, timeout=15)
    resp.raise_for_status()
    return resp.json()

def api_post(path: str, payload: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    resp = requests.post(f"{API_BASE}{path}", json=payload or {}, timeout=15)
    resp.raise_for_status()
    return resp.json()

@st.cache_data(ttl=60, show_spinner=False)
def fetch_all_products(
    category: str, brand: str, search: str, min_price: Optional[int], max_price: Optional[int]
) -> List[Dict[str, Any]]:
    """Backend không có kiểu sắp xếp 'bán chạy nhất' nên lấy toàn bộ kết quả lọc rồi sắp xếp theo sold_count tại đây."""
    items: List[Dict[str, Any]] = []
    page = 1
    while page <= 80:
        resp = api_get(
            "/products",
            params={
                "category": category or None,
                "brand": brand or None,
                "search": search or None,
                "min_price": min_price,
                "max_price": max_price,
                "page": page,
                "page_size": 80,
            },
        )
        items.extend(resp.get("items", []))
        if page >= int(resp.get("total_pages", 1)):
            break
        page += 1
    return items

# KIỂM TRA KẾT NỐI BACKEND

try:
    catalog_meta = api_get("/catalog/meta")
except Exception:
    st.error("Chưa kết nối được tới máy chủ dữ liệu. Vui lòng khởi chạy backend_api.py ở cổng 8000 trước.")
    if st.button("Thử kết nối lại", type="primary"):
        st.rerun()
    st.stop()


# KHỞI TẠO SESSION STATE

defaults = {
    "view_mode": "Cửa hàng",
    "session_id": "KH-DEMO-01",
    "customer_name": "Khách hàng 01",
    "is_logged_in": False,
    "show_auth_box": False,
    "show_cart_drawer": False,
    "selected_detail": None,
    "selected_thumb_idx": 0,
    "detail_qty": 1,
    "selected_cat": "all",
    "selected_brand": "all",
    "selected_price_range": "all",
    "sort_by": "bestseller",
    "search_kw": "",
    "page_num": 1,
}
for k, v in defaults.items():
    if k not in st.session_state:
        st.session_state[k] = v


def send_behavior_event(event_type: str, item_idx: int, product_hint: Optional[Dict[str, Any]] = None):
    """Gửi sự kiện hành vi tới backend (backend tự ghi nhật ký vào SQLite cho trang Phân tích nội bộ)."""
    return api_post(
        "/events",
        {
            "session_id": st.session_state.session_id,
            "customer_name": st.session_state.customer_name,
            "event_type": event_type,
            "item_idx": int(item_idx),
        },
    )


def update_cart_quantity(item_idx: int, delta: int):
    return api_post(
        "/cart/qty",
        {
            "session_id": st.session_state.session_id,
            "item_idx": int(item_idx),
            "delta": int(delta),
        },
    )


def open_product_detail(item_idx: int):
    detail = api_get(f"/products/{item_idx}")
    send_behavior_event("view", item_idx, detail)
    st.session_state.selected_detail = detail
    st.session_state.selected_thumb_idx = 0
    st.session_state.detail_qty = 1


def style_chart(chart):
    """Áp font Arial + màu chữ/lưới đồng bộ cho biểu đồ Altair (dùng cùng theme=None)."""
    return (
        chart.configure(font=FONT_FAMILY, background="#ffffff")
        .configure_view(strokeWidth=0)
        .configure_axis(
            labelFont=FONT_FAMILY,
            titleFont=FONT_FAMILY,
            labelColor="#374151",
            titleColor="#374151",
            gridColor="#e5e7eb",
            labelFontSize=12,
            titleFontSize=13,
            titleFontWeight="bold",
        )
        .configure_legend(labelFont=FONT_FAMILY, labelFontSize=12.5, labelColor="#222222", symbolSize=140)
    )


session_data = api_get(f"/session/{st.session_state.session_id}")
rec_state = session_data.get("recommendation_state", {})
cart_items = session_data.get("cart", [])
total_cart_qty = sum(x.get("qty", 1) for x in cart_items)
total_cart_money = sum(x.get("subtotal", 0) for x in cart_items)

in_detail_view = (
    st.session_state.view_mode == "Cửa hàng" and st.session_state.selected_detail is not None
)

# THANH CHUYỂN TRANG TRÊN CÙNG (CỬA HÀNG | PHÂN TÍCH NỘI BỘ) - 2 NÚT BẰNG NHAU, CHỮ ĐẬM
# (trang chi tiết không có thanh này)

if st.session_state.view_mode == "Cửa hàng" and not in_detail_view:
    with st.container(key="top_tabs"):
        top_nav1, top_nav2, _ = st.columns([1, 1, 6], gap="small")
        with top_nav1:
            if st.button("Cửa hàng", key="nav_store_btn", type="primary", width="stretch"):
                st.session_state.view_mode = "Cửa hàng"
                st.rerun()
        with top_nav2:
            if st.button("Phân tích nội bộ", key="nav_ops_btn", type="secondary", width="stretch"):
                st.session_state.view_mode = "Phân tích nội bộ"
                st.session_state.selected_detail = None
                st.rerun()


# MÀN HÌNH 1 & 2: CỬA HÀNG & CHI TIẾT SẢN PHẨM

if st.session_state.view_mode == "Cửa hàng":
    account_label = (
        f"👤 {st.session_state.customer_name}"
        if st.session_state.is_logged_in
        else "Đăng nhập / Đăng ký"
    )

    # THANH HEADER XANH: NEW STORE | TÌM KIẾM | ĐĂNG NHẬP | GIỎ HÀNG
    with st.container(key="hsk_header_flat" if in_detail_view else "hsk_header"):
        h_logo, h_search, h_auth, h_cart = st.columns([1.5, 4.2, 1.5, 1.25], gap="medium")
        with h_logo:
            # Huy hiệu số lượng màu cam ở góc nút giỏ hàng (số được chèn động bằng CSS)
            badge_css = ""
            if total_cart_qty > 0:
                badge_css = (
                    "<style>"
                    'div.st-key-toggle_cart_btn div.stButton > button[kind]::after {'
                    f'content: "{int(total_cart_qty)}"; position: absolute; top: -8px; right: -6px;'
                    "min-width: 19px; height: 19px; padding: 0 5px; box-sizing: border-box;"
                    "border-radius: 10px; background: #f57224; color: #ffffff; font-size: 11px;"
                    "font-weight: 700; line-height: 19px; text-align: center;}"
                    "</style>"
                )
            st.markdown(
                f'{badge_css}<div class="hsk-logo-text">NEW STORE</div>',
                unsafe_allow_html=True,
            )
        with h_search:
            kw_input = st.text_input(
                "Tìm kiếm",
                value=st.session_state.search_kw,
                placeholder="Tìm sản phẩm, thương hiệu bạn mong muốn..." if not in_detail_view else "Tìm kiếm sản phẩm, thương hiệu...",
                label_visibility="collapsed",
            )
            if kw_input != st.session_state.search_kw:
                st.session_state.search_kw = kw_input
                st.session_state.selected_detail = None
                st.session_state.page_num = 1
                st.rerun()
        with h_auth:
            if st.button(account_label, key="toggle_auth_btn", type="secondary", width="stretch"):
                st.session_state.show_auth_box = not st.session_state.show_auth_box
                st.session_state.show_cart_drawer = False
                st.rerun()
        with h_cart:
            if st.button(
                "Giỏ hàng",
                key="toggle_cart_btn",
                icon=":material/shopping_cart:",
                type="secondary",
                width="stretch",
            ):
                st.session_state.show_cart_drawer = not st.session_state.show_cart_drawer
                st.session_state.show_auth_box = False
                st.rerun()

    # Khối Đăng nhập / Đăng ký
    if st.session_state.show_auth_box:
        with st.container(key="card_auth"):
            tab_in, tab_up = st.tabs(["Đăng nhập", "Đăng ký thành viên mới"])
            with tab_in:
                a1, a2, a3 = st.columns([2, 2, 1])
                in_phone = a1.text_input("Mã phiên / Số điện thoại", value=st.session_state.session_id)
                in_name = a2.text_input("Tên hiển thị", value=st.session_state.customer_name)
                if a3.button("Xác nhận", key="do_login_btn", type="primary", width="stretch"):
                    st.session_state.session_id = in_phone.strip() or "KH-DEMO-01"
                    st.session_state.customer_name = in_name.strip() or "Khách hàng 01"
                    st.session_state.is_logged_in = True
                    st.session_state.show_auth_box = False
                    st.rerun()
            with tab_up:
                u1, u2, u3 = st.columns([2, 2, 1])
                up_name = u1.text_input("Họ và tên", placeholder="Nguyễn Văn A")
                up_phone = u2.text_input("Số điện thoại", placeholder="0901234XXX")
                if u3.button("Đăng ký", key="do_reg_btn", type="primary", width="stretch"):
                    new_sid = up_phone.strip() or f"KH-{random.randint(1000, 9999)}"
                    new_cname = up_name.strip() or "Thành viên mới"
                    api_post("/session/reset", {"session_id": new_sid, "customer_name": new_cname})
                    st.session_state.session_id = new_sid
                    st.session_state.customer_name = new_cname
                    st.session_state.is_logged_in = True
                    st.session_state.show_auth_box = False
                    st.rerun()

    # Ngăn Giỏ hàng
    if st.session_state.show_cart_drawer:
        with st.container(key="card_cart"):
            c_head1, c_head2 = st.columns([4.5, 1])
            c_head1.markdown(f"**Giỏ hàng của bạn ({total_cart_qty} sản phẩm)**")
            if c_head2.button("Đóng", key="close_cart_btn", width="stretch"):
                st.session_state.show_cart_drawer = False
                st.rerun()
            if not cart_items:
                st.info("Giỏ hàng hiện chưa có sản phẩm nào.")
            else:
                for c_item in cart_items:
                    idx_k = c_item["item_idx"]
                    r1, r2, r3, r4, r5 = st.columns([4.2, 1.3, 1.3, 1.4, 0.8])
                    r1.markdown(f"**{c_item['product_name']}** ({c_item['brand']})")
                    r2.write(format_vnd(c_item["price"]))
                    q_col1, q_col2, q_col3 = r3.columns(3)
                    if q_col1.button("-", key=f"c_dec_{idx_k}"):
                        update_cart_quantity(idx_k, -1)
                        st.rerun()
                    q_col2.markdown(
                        f"<div style='text-align:center;padding-top:4px;'>{c_item['qty']}</div>",
                        unsafe_allow_html=True,
                    )
                    if q_col3.button("+", key=f"c_inc_{idx_k}"):
                        update_cart_quantity(idx_k, 1)
                        st.rerun()
                    r4.markdown(f":orange[**{format_vnd(c_item['subtotal'])}**]")
                    if r5.button("Xóa", key=f"c_del_{idx_k}"):
                        send_behavior_event("remove_from_cart", idx_k, c_item)
                        st.rerun()
                st.markdown("---")
                f_tot1, f_tot2 = st.columns([4, 1.3])
                f_tot1.markdown(
                    f"**Tổng thanh toán ({total_cart_qty} sản phẩm):** :orange[**{format_vnd(total_cart_money)}**]"
                )
                if f_tot2.button("Đặt hàng ngay", key="checkout_btn", type="primary", width="stretch"):
                    for c_item in cart_items:
                        send_behavior_event("purchase", c_item["item_idx"], c_item)
                    st.toast("Đặt hàng thành công!")
                    st.rerun()

    
    # CHẾ ĐỘ CHI TIẾT SẢN PHẨM
    
    if in_detail_view:
        dp = st.session_state.selected_detail
        dp_idx = dp.get("item_idx", 0)
        dp_disc = calc_discount(dp.get("price", 0), dp.get("original_price", 0), dp.get("discount_pct", 0))
        saved_amount = max(int(dp.get("original_price", 0)) - int(dp.get("price", 0)), 0)
        crumbs = build_breadcrumb(dp)
        cat_trail = " › ".join(crumbs) if crumbs else dp.get("category_lvl1", "Chăm Sóc Da Mặt")

        # Thanh breadcrumb + nút quay lại
        sep = "<span class='crumb-sep'>&rsaquo;</span>"
        crumb_html = sep.join(
            ["Trang chủ"]
            + [html.escape(c) for c in crumbs]
            + [f"<strong>{html.escape(dp['product_name'])}</strong>"]
        )
        bc1, bc2 = st.columns([5.3, 1.1])
        bc1.markdown(f"<div class='detail-breadcrumb'>{crumb_html}</div>", unsafe_allow_html=True)
        if bc2.button("← Quay lại cửa hàng", key="back_to_store_btn", width="stretch"):
            st.session_state.selected_detail = None
            st.rerun()

        left_main, right_policy = st.columns([3.35, 1.0], gap="medium")

        # Khung chính: ảnh + thông tin sản phẩm
        with left_main:
            with st.container(key="card_detail_main"):
                col_img, col_info = st.columns([1.15, 2.05], gap="large")

                # Cột 1: Ảnh chính + dãy thumbnail
                with col_img:
                    gallery_imgs = dp.get("images") or dp.get("image_urls") or []
                    if isinstance(gallery_imgs, str):
                        gallery_imgs = [gallery_imgs]
                    if not gallery_imgs and dp.get("image_url"):
                        gallery_imgs = [dp["image_url"]]
                    if gallery_imgs:
                        sel_t = min(st.session_state.selected_thumb_idx, len(gallery_imgs) - 1)
                        st.image(gallery_imgs[sel_t], width="stretch")
                        if len(gallery_imgs) > 1:
                            t_cols = st.columns(min(len(gallery_imgs), 5), gap="small")
                            for t_i, t_url in enumerate(gallery_imgs[:5]):
                                with t_cols[t_i]:
                                    sel_cls = " sel" if t_i == sel_t else ""
                                    st.markdown(
                                        f"<img class='detail-thumb{sel_cls}' src='{html.escape(str(t_url))}' alt='' />",
                                        unsafe_allow_html=True,
                                    )
                                    if st.button(
                                        "●" if t_i == sel_t else "○",
                                        key=f"thumb_{dp_idx}_{t_i}",
                                        width="stretch",
                                    ):
                                        st.session_state.selected_thumb_idx = t_i
                                        st.rerun()

                # Cột 2: Thông tin sản phẩm, giá, dung tích, số lượng, nút mua
                with col_info:
                    st.markdown(
                        f"<div class='detail-brand-pill'>{html.escape(dp.get('brand', 'NEW STORE'))}</div>",
                        unsafe_allow_html=True,
                    )
                    st.markdown(f"<div class='detail-title'>{html.escape(dp['product_name'])}</div>", unsafe_allow_html=True)
                    if dp.get("subtitle"):
                        st.markdown(f"<div class='detail-subtitle'>{html.escape(dp['subtitle'])}</div>", unsafe_allow_html=True)

                    rating_val, review_cnt = get_rating(dp)
                    if rating_val is not None:
                        full_stars = max(0, min(5, int(round(rating_val))))
                        stars_html = f"<span class='detail-stars'>{'★' * full_stars}{'☆' * (5 - full_stars)}</span>"
                    else:
                        stars_html = (
                            f"<span style='font-size:12.5px;color:#555555;'>Đã bán {int(dp.get('sold_count', 0)):,}</span>"
                            if SHOW_SOLD_COUNT
                            else ""
                        )
                    flash_html = "<span class='flash-badge'>⚡ Flash Sale</span>" if dp_disc > 0 else ""
                    if flash_html or stars_html:
                        st.markdown(f"{flash_html}{stars_html}", unsafe_allow_html=True)

                    market_line = ""
                    if int(dp.get("original_price", 0)) > int(dp.get("price", 0)):
                        market_line = (
                            f"<div class='detail-market-row'>Giá gốc: <span class='old'>{format_vnd_symbol(dp['original_price'])}</span>"
                            f"<span class='save-chip'>Tiết kiệm {format_vnd_symbol(saved_amount)} ({dp_disc}%)</span></div>"
                        )
                    st.markdown(
                        f"<div class='detail-price-box'>"
                        f"<span class='detail-sale-price'>{format_vnd_symbol(dp['price'])}</span>"
                        f"<span class='detail-vat-note'>(Đã bao gồm VAT)</span>"
                        f"{market_line}</div>",
                        unsafe_allow_html=True,
                    )

                    vol_text = html.escape(str(dp.get("volume") or "Tiêu chuẩn"))
                    st.markdown(f"**Dung Tích:** {vol_text}", unsafe_allow_html=True)
                    st.markdown(f"<div class='vol-pill'>{vol_text}</div>", unsafe_allow_html=True)

                    q_lbl, q_m, q_v, q_p, _ = st.columns([0.9, 0.4, 0.5, 0.4, 3.6], gap="small")
                    q_lbl.markdown("<div style='padding-top:5px;font-weight:700;'>Số lượng:</div>", unsafe_allow_html=True)
                    if q_m.button("−", key="det_qty_minus", width="stretch"):
                        st.session_state.detail_qty = max(1, st.session_state.detail_qty - 1)
                        st.rerun()
                    q_v.markdown(f"<div class='qty-box'>{st.session_state.detail_qty}</div>", unsafe_allow_html=True)
                    if q_p.button("+", key="det_qty_plus", width="stretch"):
                        st.session_state.detail_qty += 1
                        st.rerun()

                    cta1, cta2, _ = st.columns([1.5, 1.2, 1.3])
                    if cta1.button(
                        "THÊM GIỎ HÀNG",
                        key="det_add_cart_btn",
                        icon=":material/add_shopping_cart:",
                        type="primary",
                        width="stretch",
                    ):
                        send_behavior_event("add_to_cart", dp_idx, dp)
                        if st.session_state.detail_qty > 1:
                            update_cart_quantity(dp_idx, st.session_state.detail_qty - 1)
                        st.toast("Đã thêm sản phẩm vào giỏ hàng!")
                        st.rerun()
                    if cta2.button("MUA NGAY", key="det_buy_now_btn", type="secondary", width="stretch"):
                        send_behavior_event("add_to_cart", dp_idx, dp)
                        if st.session_state.detail_qty > 1:
                            update_cart_quantity(dp_idx, st.session_state.detail_qty - 1)
                        st.session_state.show_cart_drawer = True
                        st.rerun()

        # Khung chính sách 4 mục (chữ đậm)
        with right_policy:
            with st.container(key="card_detail_policy"):
                policy_rows = "".join(
                    f'<div class="policy-row">{svg}<span>{html.escape(label)}</span></div>'
                    for svg, label in POLICY_ITEMS
                )
                st.markdown(f'<div class="policy-box">{policy_rows}</div>', unsafe_allow_html=True)

        # Cụm Tab Mô tả / Thông số / Thành phần / Hướng dẫn sử dụng / Hỏi đáp
        with st.container(key="card_detail_tabs"):
            t_desc, t_spec, t_ing, t_use, t_qa = st.tabs(
                ["Mô tả", "Thông số", "Thành phần", "Hướng dẫn sử dụng", "Hỏi đáp"]
            )
            with t_desc:
                st.markdown(
                    f"<div class='rich-desc-container'>{format_rich_vietnamese_text(dp.get('description', ''))}</div>",
                    unsafe_allow_html=True,
                )
            with t_spec:
                spec_rows = [
                    ("Thương hiệu", dp.get("brand", "")),
                    ("Dung tích / Quy cách", dp.get("volume") or "Tiêu chuẩn"),
                    ("Loại da phù hợp", dp.get("skin_type") or "Mọi loại da"),
                    ("Xuất xứ", dp.get("origin") or "Chính hãng"),
                    ("Danh mục", cat_trail),
                ]
                spec_body = "".join(
                    f"<tr><th>{html.escape(str(k_))}</th><td>{html.escape(str(v_))}</td></tr>" for k_, v_ in spec_rows
                )
                st.markdown(
                    "<table class='spec-table'><thead><tr><th>Thuộc tính</th><th>Giá trị</th></tr></thead>"
                    f"<tbody>{spec_body}</tbody></table>",
                    unsafe_allow_html=True,
                )
            with t_ing:
                st.markdown(
                    f"<div class='rich-desc-container'>{format_rich_vietnamese_text(dp.get('ingredients', ''))}</div>",
                    unsafe_allow_html=True,
                )
            with t_use:
                st.markdown(
                    f"<div class='rich-desc-container'>{format_rich_vietnamese_text(dp.get('usage', ''))}</div>",
                    unsafe_allow_html=True,
                )
            with t_qa:
                st.markdown(
                    "<div class='rich-desc-container'>Chưa có câu hỏi nào dành cho sản phẩm này.</div>",
                    unsafe_allow_html=True,
                )

    
    # CHẾ ĐỘ TRANG CHỦ CỬA HÀNG: DANH MỤC + 4 THẺ GỢI Ý + THANH LỌC + LƯỚI 5 CỘT x 8 HÀNG
    
    else:
        # DẢI DANH MỤC NGANG (Tất cả + tối đa 5 nhóm)
        meta_cat_names = [c["name"] if isinstance(c, dict) else str(c) for c in catalog_meta.get("categories", [])]
        meta_lower = {n.lower(): n for n in meta_cat_names}
        ordered_cats = [meta_lower[p.lower()] for p in PREFERRED_CATEGORIES if p.lower() in meta_lower]
        ordered_cats += [n for n in meta_cat_names if n not in ordered_cats]
        cat_list = ["all"] + ordered_cats[:5]

        with st.container(key="cat_strip"):
            cat_cols = st.columns(len(cat_list), gap="small")
            for idx_c, cname in enumerate(cat_list):
                label_c = "Tất cả" if cname == "all" else cname
                is_active_cat = st.session_state.selected_cat == cname
                with cat_cols[idx_c]:
                    if st.button(
                        label_c,
                        key=f"hsk_cat_{idx_c}",
                        type="primary" if is_active_cat else "secondary",
                        width="stretch",
                    ):
                        st.session_state.selected_cat = cname
                        st.session_state.page_num = 1
                        st.rerun()

        # 1. KHỐI GỢI Ý DÀNH RIÊNG CHO BẠN (5 THẺ XANH NHẠT, CHỈ CÓ NÚT GIỎ HÀNG)
        rec_items = (rec_state.get("recommendations") or rec_state.get("items") or [])[:REC_CARD_SLOTS]
        with st.container(key="rec_section"):
            st.markdown('<div class="rec-header-title">GỢI Ý DÀNH RIÊNG CHO BẠN</div>', unsafe_allow_html=True)
            if rec_items:
                rec_cols = st.columns(REC_CARD_SLOTS, gap="small")
                for r_i, item in enumerate(rec_items):
                    r_idx = int(item["item_idx"])
                    r_disc = calc_discount(
                        item.get("price", 0),
                        item.get("original_price", 0),
                        item.get("discount_pct", 0),
                    )
                    old_html = ""
                    if int(item.get("original_price", 0)) > int(item.get("price", 0)):
                        disc_badge = f"<span class='rec-disc-tag'>-{r_disc}%</span>" if r_disc > 0 else ""
                        old_html = (
                            f"<div class='rec-old-row'>"
                            f"<span class='rec-old-price'>{format_vnd(item['original_price'])}</span>"
                            f"{disc_badge}</div>"
                        )
                    with rec_cols[r_i]:
                        with st.container(key=f"rec_card_{r_i}_{r_idx}"):
                            st.markdown(
                                f"<div class='rec-card-top'>"
                                f"<img class='rec-thumb' src=\"{html.escape(item.get('image_url', ''))}\" alt='' />"
                                f"<div class='rec-info'>"
                                f"<div class='rec-brand'>{html.escape(item.get('brand', ''))}</div>"
                                f"<div class='rec-card-name' title=\"{html.escape(item.get('product_name', ''), quote=True)}\">"
                                f"{html.escape(item.get('product_name', ''))}</div>"
                                f"{old_html}"
                                f"<div class='rec-sale-price'>{format_vnd(item.get('price', 0))}</div>"
                                f"</div></div>",
                                unsafe_allow_html=True,
                            )
                            # Lớp phủ trong suốt: bấm vào thẻ để xem chi tiết
                            if st.button("Xem chi tiết", key=f"open_rec_{r_i}_{r_idx}", width="stretch"):
                                open_product_detail(r_idx)
                                st.rerun()
                            if st.button(
                                "Thêm vào giỏ",
                                key=f"add_rec_{r_i}_{r_idx}",
                                icon=":material/add_shopping_cart:",
                                type="primary",
                                width="stretch",
                            ):
                                send_behavior_event("add_to_cart", r_idx, item)
                                st.toast("Đã thêm vào giỏ hàng!")
                                st.rerun()
            else:
                st.caption("Chưa có dữ liệu gợi ý.")

        # 2. THANH LỌC (THƯƠNG HIỆU, KHOẢNG GIÁ) & SẮP XẾP
        f_brand, f_price, f_space, f_sort_lbl, f_s1, f_s2, f_s3 = st.columns([1.3, 1.3, 1.6, 0.65, 1.05, 1.2, 1.2])
        brand_names = [b["name"] if isinstance(b, dict) else str(b) for b in catalog_meta.get("brands", [])]
        brands_list = ["all"] + brand_names
        with f_brand:
            chosen_b = st.selectbox(
                "Thương hiệu",
                options=brands_list,
                index=brands_list.index(st.session_state.selected_brand) if st.session_state.selected_brand in brands_list else 0,
                format_func=lambda x: "Thương hiệu" if x == "all" else x,
                label_visibility="collapsed",
            )
            if chosen_b != st.session_state.selected_brand:
                st.session_state.selected_brand = chosen_b
                st.session_state.page_num = 1
                st.rerun()

        price_opts = ["all", "under_200", "200_500", "over_500"]
        price_labels = {
            "all": "Khoảng giá",
            "under_200": "Dưới 200.000đ",
            "200_500": "200.000đ - 500.000đ",
            "over_500": "Trên 500.000đ",
        }
        with f_price:
            chosen_p = st.selectbox(
                "Khoảng giá",
                options=price_opts,
                index=price_opts.index(st.session_state.selected_price_range),
                format_func=lambda x: price_labels[x],
                label_visibility="collapsed",
            )
            if chosen_p != st.session_state.selected_price_range:
                st.session_state.selected_price_range = chosen_p
                st.session_state.page_num = 1
                st.rerun()

        f_sort_lbl.markdown("<div class='sort-label'>Sắp xếp</div>", unsafe_allow_html=True)
        if f_s1.button(
            "Bán chạy nhất",
            key="sort_best_btn",
            type="primary" if st.session_state.sort_by == "bestseller" else "secondary",
            width="stretch",
        ):
            st.session_state.sort_by = "bestseller"
            st.session_state.page_num = 1
            st.rerun()
        if f_s2.button(
            "Giá thấp đến cao",
            key="sort_asc_btn",
            type="primary" if st.session_state.sort_by == "price_asc" else "secondary",
            width="stretch",
        ):
            st.session_state.sort_by = "price_asc"
            st.session_state.page_num = 1
            st.rerun()
        if f_s3.button(
            "Giá cao đến thấp",
            key="sort_desc_btn",
            type="primary" if st.session_state.sort_by == "price_desc" else "secondary",
            width="stretch",
        ):
            st.session_state.sort_by = "price_desc"
            st.session_state.page_num = 1
            st.rerun()

        # 3. LƯỚI SẢN PHẨM CHÍNH: 5 CỘT, TỐI ĐA 40 SẢN PHẨM / TRANG
        flt_category = "" if st.session_state.selected_cat == "all" else st.session_state.selected_cat
        flt_brand = "" if st.session_state.selected_brand == "all" else st.session_state.selected_brand
        flt_min: Optional[int] = None
        flt_max: Optional[int] = None
        if st.session_state.selected_price_range == "under_200":
            flt_max = 200000
        elif st.session_state.selected_price_range == "200_500":
            flt_min, flt_max = 200000, 500000
        elif st.session_state.selected_price_range == "over_500":
            flt_min = 500000

        if st.session_state.sort_by == "bestseller":
            # Số đã bán chỉ dùng để xếp vị trí (lớn -> bé), không hiển thị ra giao diện
            all_items = fetch_all_products(flt_category, flt_brand, st.session_state.search_kw, flt_min, flt_max)
            all_items = sorted(all_items, key=lambda x: -int(x.get("sold_count") or 0))
            total_pages = max(math.ceil(len(all_items) / PAGE_SIZE), 1)
            st.session_state.page_num = min(st.session_state.page_num, total_pages)
            start_i = (st.session_state.page_num - 1) * PAGE_SIZE
            prod_items = all_items[start_i : start_i + PAGE_SIZE]
        else:
            prod_resp = api_get(
                "/products",
                params={
                    "category": flt_category or None,
                    "brand": flt_brand or None,
                    "search": st.session_state.search_kw or None,
                    "min_price": flt_min,
                    "max_price": flt_max,
                    "sort": st.session_state.sort_by,
                    "page": st.session_state.page_num,
                    "page_size": PAGE_SIZE,
                },
            )
            prod_items = prod_resp.get("items", [])
            total_pages = int(prod_resp.get("total_pages", 1))

        if not prod_items:
            st.info("Không tìm thấy sản phẩm phù hợp với điều kiện lọc.")
        else:
            for row_start in range(0, len(prod_items), GRID_COLS):
                row_slice = prod_items[row_start : row_start + GRID_COLS]
                grid_cols = st.columns(GRID_COLS, gap="small")
                for c_i, p in enumerate(row_slice):
                    p_idx = int(p["item_idx"])
                    p_disc = calc_discount(
                        p.get("price", 0),
                        p.get("original_price", 0),
                        p.get("discount_pct", 0),
                    )
                    has_old = int(p.get("original_price", 0)) > int(p.get("price", 0))
                    disc_tag = f"<span class='img-disc-tag'>-{p_disc}%</span>" if (has_old and p_disc > 0) else ""
                    old_html = (
                        f"<span class='hsk-old-price'>{format_vnd(p['original_price'])}</span>"
                        if has_old
                        else "<span class='hsk-old-price'>&nbsp;</span>"
                    )
                    p_rating, p_reviews = get_rating(p)
                    rating_html = ""
                    if p_rating is not None:
                        rv = f" ({p_reviews})" if p_reviews is not None else ""
                        rating_html = f"<div class='hsk-rating'><span class='hsk-star'>★</span> {p_rating:.1f}{rv}</div>"
                    with grid_cols[c_i]:
                        with st.container(key=f"pcard_{st.session_state.page_num}_{row_start + c_i}_{p_idx}"):
                            st.markdown(
                                f"<div class='prod-img-box'><img src=\"{html.escape(p.get('image_url', ''))}\" alt='' />{disc_tag}</div>"
                                f"<div class='hsk-card-brand'>{html.escape(p.get('brand', ''))}</div>"
                                f"<div class='hsk-card-title' title=\"{html.escape(p.get('product_name', ''), quote=True)}\">"
                                f"{html.escape(p.get('product_name', ''))}</div>"
                                f"{old_html}"
                                f"<div class='hsk-sale-price'>{format_vnd(p.get('price', 0))}</div>"
                                f"{rating_html}",
                                unsafe_allow_html=True,
                            )
                            # Lớp phủ trong suốt: bấm vào thẻ sản phẩm để xem chi tiết
                            if st.button(
                                "Xem chi tiết",
                                key=f"open_p_{st.session_state.page_num}_{row_start + c_i}_{p_idx}",
                                width="stretch",
                            ):
                                open_product_detail(p_idx)
                                st.rerun()
                            if st.button(
                                "Thêm vào giỏ",
                                key=f"add_p_{st.session_state.page_num}_{row_start + c_i}_{p_idx}",
                                icon=":material/add_shopping_cart:",
                                type="primary",
                                width="stretch",
                            ):
                                send_behavior_event("add_to_cart", p_idx, p)
                                st.toast("Đã thêm vào giỏ hàng!")
                                st.rerun()

            if total_pages > 1:
                pg1, pg2, pg3, pg4, pg5 = st.columns([3, 1, 1.4, 1, 3])
                if pg2.button("‹ Trước", disabled=st.session_state.page_num <= 1, width="stretch"):
                    st.session_state.page_num -= 1
                    st.rerun()
                pg3.markdown(
                    f"<div style='text-align:center;padding-top:6px;font-weight:700;color:#255c3c;'>Trang {st.session_state.page_num} / {total_pages}</div>",
                    unsafe_allow_html=True,
                )
                if pg4.button("Sau ›", disabled=st.session_state.page_num >= total_pages, width="stretch"):
                    st.session_state.page_num += 1
                    st.rerun()


# PHÂN TÍCH NỘI BỘ
else:
    # Banner xanh lá đậm: tiêu đề + 2 nút bằng nhau (nút đang chọn màu cam)
    with st.container(key="ops_banner"):
        st.markdown(
            '<div class="ops-banner-title">NEW STORE - Phân Tích Vận Hành Hệ Thống Gợi Ý</div>',
            unsafe_allow_html=True,
        )
        b_store, b_ops, _ = st.columns([1, 1, 6], gap="small")
        if b_store.button("Cửa hàng", key="ops_to_store", type="secondary", width="stretch"):
            st.session_state.view_mode = "Cửa hàng"
            st.rerun()
        if b_ops.button("Phân tích nội bộ", key="ops_stay_btn", type="primary", width="stretch"):
            st.rerun()

    # Dữ liệu vận hành lấy từ SQLite qua backend: KPI + nhật ký trong 7 ngày gần nhất
    try:
        dash = api_get(
            "/ops/dashboard",
            params={"days": OPS_WINDOW_DAYS, "session_id": st.session_state.session_id},
        )
    except Exception:
        dash = {}
        st.warning("Chưa lấy được dữ liệu vận hành từ backend.")

    logs_data = dash.get("logs_data", {}) or {}
    ops_stats = logs_data.get("stats", {}) or {}
    ops_logs = logs_data.get("logs", []) or []
    recent_latency = logs_data.get("recent_latency", []) or []
    dash_rec = dash.get("recommendation_state") or rec_state
    dash_recs = dash_rec.get("recommendations") or dash_rec.get("items") or []
    model_name = short_model_name(dash_rec.get("model_mode"))

    avg_lat = float(ops_stats.get("avg_latency", 0.0) or 0.0)
    max_lat = float(ops_stats.get("max_latency", 0.0) or 0.0)
    total_ev = int(ops_stats.get("total_events", 0) or 0)
    hybrid_ratio = dash_rec.get("hybrid_ratio", {}) or {}
    neural_pct = int(hybrid_ratio.get("neural_pct", 0) or 0)
    content_pct = int(hybrid_ratio.get("content_pct", 100 - neural_pct) or 0)
    div_cats = int(dash_rec.get("distinct_categories", 0) or 0)
    div_total = len(dash_recs)

    # 1. HÀNG 4 THẺ KPI
    k1, k2, k3, k4 = st.columns(4, gap="medium")
    k1.markdown(
        f"""
        <div class="ops-kpi-card">
          <div class="ops-kpi-label">Độ trễ phản hồi API<br/>(Trung bình / Đỉnh)</div>
          <div class="ops-kpi-value">{avg_lat:.1f} ms / {max_lat:.1f} ms</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    k2.markdown(
        f"""
        <div class="ops-kpi-card">
          <div class="ops-kpi-label">Tổng lượt tương tác ghi nhận<br/>({OPS_WINDOW_DAYS} ngày qua)</div>
          <div class="ops-kpi-value">{format_count(total_ev)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    k3.markdown(
        f"""
        <div class="ops-kpi-card">
          <div class="ops-kpi-label">Tỷ trọng đóng góp Hybrid AI<br/>(Mạng nơ-ron / Nội dung)</div>
          <div class="ops-kpi-value">{neural_pct}% / {content_pct}%</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    k4.markdown(
        f"""
        <div class="ops-kpi-card">
          <div class="ops-kpi-label">Độ đa dạng danh mục gợi ý<br/>(Lần tương tác)</div>
          <div class="ops-kpi-value">{div_cats} / {div_total} nhóm</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown("<div style='height:10px;'></div>", unsafe_allow_html=True)

    # 2. HAI BIỂU ĐỒ SONG SONG (ĐÓNG GÓP HYBRID AI & ĐỘ TRỄ API)
    ch_left, ch_right = st.columns(2, gap="medium")

    with ch_left:
        with st.container(key="card_chart_left"):
            st.markdown("<div class='ops-chart-title'>Phân Tích Đóng Góp Điểm Hybrid AI</div>", unsafe_allow_html=True)
            attr_rows: List[Dict[str, Any]] = []
            comp_order = list(COMPONENT_LABELS.values())
            for rank_i, it in enumerate(dash_recs[:8], start=1):
                sb = it.get("score_breakdown", {}) or {}
                parts = {
                    COMPONENT_LABELS["content"]: max(float(sb.get("content", 0) or 0), 0.0),
                    COMPONENT_LABELS["neural"]: max(float(sb.get("neural", 0) or 0), 0.0),
                    COMPONENT_LABELS["calibration"]: max(float(sb.get("calibration", 0) or 0), 0.0),
                }
                tot_parts = sum(parts.values())
                if tot_parts <= 0:
                    continue
                for ord_i, (comp_name, comp_val) in enumerate(parts.items(), start=1):
                    attr_rows.append(
                        {"rank": str(rank_i), "component": comp_name, "pct": comp_val / tot_parts * 100.0, "ord": ord_i}
                    )
            if attr_rows:
                df_attr = pd.DataFrame(attr_rows)
                bar_chart = (
                    alt.Chart(df_attr)
                    .mark_bar(size=34)
                    .encode(
                        x=alt.X("rank:N", title="Thứ hạng sản phẩm gợi ý", axis=alt.Axis(labelAngle=0)),
                        y=alt.Y(
                            "pct:Q",
                            scale=alt.Scale(domain=[0, 100]),
                            title="Tỷ lệ đóng góp (%)",
                            axis=alt.Axis(values=[0, 20, 40, 60, 80, 100]),
                        ),
                        color=alt.Color(
                            "component:N",
                            scale=alt.Scale(domain=comp_order, range=COMPONENT_COLORS),
                            legend=alt.Legend(orient="top", title=None),
                        ),
                        order=alt.Order("ord:Q", sort="ascending"),
                        tooltip=[
                            alt.Tooltip("rank:N", title="Thứ hạng"),
                            alt.Tooltip("component:N", title="Thành phần"),
                            alt.Tooltip("pct:Q", title="Tỷ trọng (%)", format=".1f"),
                        ],
                    )
                    .properties(height=260)
                )
                st.altair_chart(style_chart(bar_chart), width="stretch", theme=None)
            else:
                st.info("Chưa có dữ liệu gợi ý để phân tích.")

    with ch_right:
        with st.container(key="card_chart_right"):
            st.markdown("<div class='ops-chart-title'>Theo Dõi Độ Trễ API Phản Hồi</div>", unsafe_allow_html=True)
            # Trục x = thứ tự lượt tương tác (cũ -> mới) để đường biểu diễn không bị kéo giãn khi dữ liệu cách nhau nhiều ngày
            lat_src = [
                (parse_ts(r_l.get("created_at")), i_l, r_l) for i_l, r_l in enumerate(recent_latency)
            ]
            lat_src.sort(key=lambda t: (t[0] is None, t[0] or datetime.min, t[1]))
            lat_series_name = "Độ trễ phản hồi"
            sla_series_name = f"Ngưỡng cho phép ({SLA_MS} ms)"
            lat_rows: List[Dict[str, Any]] = []
            for n_l, (t_l, _i, r_l) in enumerate(lat_src, start=1):
                lat_rows.append(
                    {
                        "n": n_l,
                        "lat": float(r_l.get("latency_ms", 0) or 0),
                        "time": format_ts_vi(r_l.get("created_at", "")),
                        "series": lat_series_name,
                    }
                )
            if len(lat_rows) >= 2:
                df_lat = pd.DataFrame(lat_rows)
                n_max = float(df_lat["n"].max())
                y_max = max(float(SLA_MS) * 1.25, float(df_lat["lat"].max()) * 1.15)
                series_scale = alt.Scale(
                    domain=[lat_series_name, sla_series_name], range=["#1f7a6a", "#dc2626"]
                )
                series_legend = alt.Legend(orient="top", title=None)
                line_lat = (
                    alt.Chart(df_lat)
                    .mark_line(strokeWidth=2.5, point=alt.OverlayMarkDef(filled=True, size=55))
                    .encode(
                        x=alt.X(
                            "n:Q",
                            title="Thứ tự lượt tương tác (cũ → mới)",
                            scale=alt.Scale(domain=[1, n_max], nice=False),
                            axis=alt.Axis(tickMinStep=1, format="d"),
                        ),
                        y=alt.Y("lat:Q", scale=alt.Scale(domain=[0, y_max]), title="Độ trễ (ms)"),
                        color=alt.Color("series:N", scale=series_scale, legend=series_legend),
                        tooltip=[
                            alt.Tooltip("n:Q", title="Lượt thứ", format="d"),
                            alt.Tooltip("time:N", title="Thời gian"),
                            alt.Tooltip("lat:Q", title="Độ trễ (ms)", format=".1f"),
                        ],
                    )
                )
                sla_rule = (
                    alt.Chart(pd.DataFrame({"series": [sla_series_name], "y": [SLA_MS]}))
                    .mark_rule(strokeWidth=2, strokeDash=[6, 4])
                    .encode(y="y:Q", color=alt.Color("series:N", scale=series_scale, legend=series_legend))
                )
                sla_text = (
                    alt.Chart(pd.DataFrame({"x": [n_max], "y": [SLA_MS], "label": [f"{SLA_MS} ms"]}))
                    .mark_text(align="right", dy=-8, color="#dc2626", fontWeight="bold", fontSize=12)
                    .encode(x="x:Q", y="y:Q", text="label:N")
                )
                st.altair_chart(
                    style_chart(alt.layer(line_lat, sla_rule, sla_text).properties(height=260)),
                    width="stretch",
                    theme=None,
                )
            else:
                st.info("Chưa đủ dữ liệu độ trễ (cần ít nhất 2 lượt tương tác).")

        # 3. BẢNG NHẬT KÝ SỰ KIỆN (HEADER XANH LÁ ĐẬM, DÒNG XEN KẼ, NHÃN MÀU)
    if not ops_logs:
        st.info("Chưa có nhật ký tương tác nào trong 7 ngày qua. Hãy xem sản phẩm hoặc thêm vào giỏ ở tab Cửa hàng.")
    else:
        def _event_pill(ev_type: Any) -> str:
            raw_ev = str(ev_type or "")
            css_ev = re.sub(r"[^a-z_]", "", raw_ev.lower())
            return f"<span class='ev-pill ev-{css_ev}'>{html.escape(EVENT_LABELS.get(raw_ev, raw_ev))}</span>"

        rows_html = "".join(
            "<tr>"
            f"<td>{html.escape(format_ts_vi(r.get('created_at', '')))}</td>"
            f"<td><strong>{html.escape(str(r.get('session_id', '')))}</strong></td>"
            f"<td>{html.escape(str(r.get('customer_name', '')))}</td>"
            f"<td>{_event_pill(r.get('event_type', ''))}</td>"
            f"<td>{html.escape(str(r.get('brand', '')))}</td>"
            f"<td>{html.escape(str(r.get('product_name', '')))}</td>"
            f"<td>{html.escape(model_name)}</td>"
            f"<td>{float(r.get('latency_ms', 0) or 0):.1f}</td>"
            "<td><span class='status-pill'>Thành công</span></td>"
            "</tr>"
            for r in ops_logs[:30]
        )

        log_df = pd.DataFrame([
            {
                "Thời gian": format_ts_vi(r.get("created_at", "")),
                "Phiên người dùng": r.get("session_id", ""),
                "Tên khách hàng": r.get("customer_name", ""),
                "Sự kiện": EVENT_LABELS.get(str(r.get("event_type", "")), r.get("event_type", "")),
                "Thương hiệu": r.get("brand", ""),
                "Sản phẩm tương tác": r.get("product_name", ""),
                "Mô hình xử lý": model_name,
                "Độ trễ (ms)": round(float(r.get("latency_ms", 0) or 0), 1),
                "Tình trạng": "Thành công",
            }
            for r in ops_logs
        ])
        st.download_button(
            f"⬇ Tải nhật ký tương tác ({len(log_df)} dòng, CSV)",
            data=df_to_csv_bytes(log_df),
            file_name=f"nhat_ky_tuong_tac_{datetime.now(VN_TZ):%Y%m%d_%H%M}.csv",
            mime="text/csv",
            key="dl_logs",
        )

        st.markdown(
            "<div class='ops-table-wrap'><table class='ops-table'><thead><tr>"
            "<th>Thời gian</th><th>Phiên người dùng</th><th>Tên khách hàng</th><th>Sự kiện</th>"
            "<th>Thương hiệu</th><th>Sản phẩm tương tác</th><th>Mô hình xử lý</th>"
            "<th>Độ trễ (ms)</th><th>Tình trạng</th>"
            f"</tr></thead><tbody>{rows_html}</tbody></table></div>",
            unsafe_allow_html=True,
        )