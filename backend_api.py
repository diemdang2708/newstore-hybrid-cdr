import json
import math
import re
import sqlite3
import time
from datetime import datetime, timedelta, timezone

VN_TZ = timezone(timedelta(hours=7))
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import uvicorn
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

# 1. CẤU HÌNH ĐƯỜNG DẪN DỮ LIỆU & MÔ HÌNH
PROJECT_ROOT = Path(__file__).resolve().parent
CLEAN_CSV_CANDIDATES = [
    PROJECT_ROOT / "output" / "hasaki" / "preprocess" / "hasaki_clean.csv",
    PROJECT_ROOT / "hasaki_clean.csv",
]
CATALOG_CSV_CANDIDATES = [
    PROJECT_ROOT / "data" / "crawl" / "hasaki_catalog.csv",
    PROJECT_ROOT / "hasaki_catalog.csv",
]
MAPPING_PARQUET_CANDIDATES = [
    PROJECT_ROOT / "output" / "domain_mapping" / "product_mapping_3tier.parquet",
]
PREPARE_DIR = PROJECT_ROOT / "output" / "recommendation_model" / "01_prepare"
SAMPLE_DIR = PROJECT_ROOT / "output" / "recommendation_model" / "02_sample"
TRAIN_DIR = PROJECT_ROOT / "output" / "recommendation_model" / "03_train"
TUNE_DIR = PROJECT_ROOT / "output" / "recommendation_model" / "04_tune"
META_CANDIDATES = [
    PREPARE_DIR / "phase2_metadata.json",
    SAMPLE_DIR / "sampled_metadata.json",
    PROJECT_ROOT / "phase2_metadata.json",
]
FEAT_CANDIDATES = [
    PREPARE_DIR / "hasaki_item_features.npz",
    SAMPLE_DIR / "hasaki_item_features.npz",
    PROJECT_ROOT / "hasaki_item_features.npz",
]
CKPT_CANDIDATES = [
    TRAIN_DIR / "best_hybrid_cdr.pt",
    PROJECT_ROOT / "best_hybrid_cdr.pt",
]
CALIB_CANDIDATES = [
    TUNE_DIR / "best_calibration_params.json",
    PROJECT_ROOT / "best_calibration_params.json",
]
SQLITE_DB_PATH = PROJECT_ROOT / "newstore_ops.db"


def resolve_first_existing(candidates: List[Path]) -> Optional[Path]:
    for p in candidates:
        if p.exists():
            return p
    return None


def _base_product_signature(brand: str, name: str) -> str:
    """Rút gọn tên sản phẩm (bỏ dung tích/trọng lượng) để tránh gợi ý trùng các size của cùng 1 món."""
    s = f"{brand} {name}".lower()
    s = re.sub(r"\b\d+(?:[.,]\d+)?\s*(?:ml|g|gr|l|kg|miếng|tờ|viên|gói|tuýp|chai|hộp)\b", " ", s)
    s = re.sub(r"[^a-zà-ỹ0-9\s]", " ", s)
    tokens = [t for t in s.split() if len(t) > 1][:6]
    return " ".join(tokens)


# 2. KIẾN TRÚC MÔ HÌNH HYBRID NEURAL CDR + AUTO-CALIBRATION
def safe_l2_normalize(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    norm = torch.sqrt(torch.sum(x * x, dim=-1, keepdim=True) + eps * eps)
    return x / norm


def build_hasaki_multifeature_matrix(text_svd, cat_feats, num_feats, cat_vocab_sizes, cat_cols):
    t_norm = text_svd / np.maximum(np.linalg.norm(text_svd, axis=1, keepdims=True), 1e-8)
    one_hots = []
    for i, col in enumerate(cat_cols):
        v_size = cat_vocab_sizes[col]
        eye = np.eye(v_size, dtype=np.float32)
        oh = eye[cat_feats[:, i]]
        oh[:, 0] = 0.0
        one_hots.append(oh)
    c_concat = np.concatenate(one_hots, axis=1)
    c_norm = c_concat / np.maximum(np.linalg.norm(c_concat, axis=1, keepdims=True), 1e-8)
    n_norm = num_feats / np.maximum(np.linalg.norm(num_feats, axis=1, keepdims=True), 1e-8)
    fused = np.concatenate([t_norm, c_norm, n_norm], axis=1)
    fused[0] = 0.0
    fused = fused / np.maximum(np.linalg.norm(fused, axis=1, keepdims=True), 1e-8)
    fused[0] = 0.0
    return fused.astype(np.float32)


def map_intent_weights_np(raw_weights: np.ndarray) -> np.ndarray:
    return np.where(
        raw_weights > 0,
        1.0 + 0.35 * np.log1p(np.maximum(raw_weights, 0.0)),
        0.15,
    ).astype(np.float32)


class CausalTransformerBlock(nn.Module):
    def __init__(self, embed_dim: int, num_heads: int, dropout: float):
        super().__init__()
        self.attn = nn.MultiheadAttention(embed_dim, num_heads, dropout=dropout, batch_first=True)
        self.norm1 = nn.LayerNorm(embed_dim)
        self.ffn = nn.Sequential(
            nn.Linear(embed_dim, embed_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim * 2, embed_dim),
        )
        self.norm2 = nn.LayerNorm(embed_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, causal_mask, key_padding_mask):
        x_norm = self.norm1(x)
        attn_out, _ = self.attn(
            x_norm,
            x_norm,
            x_norm,
            attn_mask=causal_mask,
            key_padding_mask=key_padding_mask,
            need_weights=False,
        )
        attn_out = torch.nan_to_num(attn_out, nan=0.0)
        x = x + self.dropout(attn_out)
        x = x + self.dropout(self.ffn(self.norm2(x)))
        return x


class HybridNeuralCDR(nn.Module):
    def __init__(
        self,
        n_items: int,
        max_seq_len: int,
        item_text_svd: np.ndarray,
        item_cat_features: np.ndarray,
        item_num_features: np.ndarray,
        hasaki_multifeat_matrix: np.ndarray,
        cat_vocab_sizes: Dict[str, int],
        cat_cols: List[str],
        embed_dim: int = 64,
        num_heads: int = 2,
        num_blocks: int = 2,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.n_items = n_items
        self.max_seq_len = max_seq_len
        self.register_buffer("text_svd", torch.from_numpy(item_text_svd))
        self.register_buffer("cat_feats", torch.from_numpy(item_cat_features))
        self.register_buffer("num_feats", torch.from_numpy(item_num_features))
        self.register_buffer("V_content", torch.from_numpy(hasaki_multifeat_matrix))
        self.id_emb = nn.Embedding(n_items + 1, embed_dim, padding_idx=0)
        self.cat_embs = nn.ModuleList([
            nn.Embedding(cat_vocab_sizes[col], 16, padding_idx=0)
            for col in cat_cols
        ])
        content_in_dim = embed_dim + item_text_svd.shape[1] + len(cat_cols) * 16 + item_num_features.shape[1]
        self.item_fusion = nn.Sequential(
            nn.Linear(content_in_dim, embed_dim * 2),
            nn.LayerNorm(embed_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim * 2, embed_dim),
            nn.LayerNorm(embed_dim),
        )
        self.pos_emb = nn.Embedding(max_seq_len, embed_dim)
        self.emb_dropout = nn.Dropout(dropout)
        self.blocks = nn.ModuleList([
            CausalTransformerBlock(embed_dim, num_heads, dropout)
            for _ in range(num_blocks)
        ])
        self.final_norm = nn.LayerNorm(embed_dim)
        self.gate_net = nn.Sequential(
            nn.Linear(embed_dim + 1, 32),
            nn.GELU(),
            nn.Linear(32, 1),
        )
        nn.init.constant_(self.gate_net[-1].bias, -1.0)
        self.log_temp = nn.Parameter(torch.tensor(math.log(14.0)))

    def compute_all_item_embeddings(self) -> torch.Tensor:
        all_ids = torch.arange(self.n_items + 1, device=self.text_svd.device)
        e_id = self.id_emb(all_ids)
        e_cats = [emb(self.cat_feats[:, i]) for i, emb in enumerate(self.cat_embs)]
        fused = torch.cat([e_id, self.text_svd] + e_cats + [self.num_feats], dim=-1)
        item_vecs = safe_l2_normalize(self.item_fusion(fused))
        with torch.no_grad():
            item_vecs[0].zero_()
        return item_vecs

    def encode_sequence(self, seq: torch.Tensor, all_item_vecs: torch.Tensor) -> torch.Tensor:
        B, L = seq.shape
        device = seq.device
        positions = torch.arange(L, device=device).unsqueeze(0).expand(B, L)
        seq_item_vecs = F.embedding(seq, all_item_vecs, padding_idx=0)
        x = self.emb_dropout(seq_item_vecs + self.pos_emb(positions))
        causal_mask = torch.triu(torch.ones((L, L), device=device, dtype=torch.bool), diagonal=1)
        key_padding_mask = (seq == 0)
        key_padding_mask[:, -1] = False
        for blk in self.blocks:
            x = blk(x, causal_mask=causal_mask, key_padding_mask=key_padding_mask)
        return safe_l2_normalize(self.final_norm(x))

    @torch.no_grad()
    def predict_next_with_decomposition(
        self,
        seq: torch.Tensor,
        seq_w: Optional[torch.Tensor] = None,
        cached_item_vecs: Optional[torch.Tensor] = None,
    ) -> Dict[str, Any]:
        if cached_item_vecs is None:
            cached_item_vecs = self.compute_all_item_embeddings()
        h_last = self.encode_sequence(seq, cached_item_vecs)[:, -1, :]
        sim_neural = torch.matmul(h_last, cached_item_vecs.t())
        B, L = seq.shape
        device = seq.device
        recency = torch.linspace(0.5, 1.5, steps=L, device=device).unsqueeze(0)
        valid = (seq > 0).float()
        eff_w = valid * seq_w * recency if seq_w is not None else valid * recency
        item_c_vecs = F.embedding(seq, self.V_content, padding_idx=0)
        u_content = safe_l2_normalize(torch.bmm(eff_w.unsqueeze(1), item_c_vecs).squeeze(1))
        sim_content = torch.matmul(u_content, self.V_content.t())
        seq_len = valid.sum(dim=1, keepdim=True)
        gate = torch.sigmoid(self.gate_net(torch.cat([h_last, torch.log1p(seq_len)], dim=-1)))
        temp = torch.clamp(self.log_temp.exp(), 1.0, 30.0)
        content_part = temp * (1.0 - gate) * sim_content
        neural_part = temp * gate * sim_neural
        logits = content_part + neural_part
        logits[:, 0] = -1e9
        content_part[:, 0] = 0.0
        neural_part[:, 0] = 0.0
        return {
            "logits": logits[0].cpu().numpy(),
            "content_part": content_part[0].cpu().numpy(),
            "neural_part": neural_part[0].cpu().numpy(),
            "gate_neural": float(gate[0, 0].item()),
            "temp": float(temp.item()),
        }


ROUTINE_NEXT_STEP_HINTS = {
    "Tẩy Trang Mặt": "Dùng kết hợp sau bước tẩy trang để làm sạch sâu dịu nhẹ",
    "Sữa Rửa Mặt": "Bổ sung bước cân bằng & cấp ẩm ngay sau khi rửa mặt",
    "Nước Cân Bằng": "Tăng cường dưỡng chất chuyên sâu sau bước nước hoa hồng",
    "Serum / Tinh Chất": "Khóa ẩm và bảo vệ da tối ưu sau bước tinh chất",
    "Kem Dưỡng / Dầu Dưỡng": "Hoàn thiện chu trình bảo vệ da ban ngày trước tia UV",
    "Chống Nắng Da Mặt": "Phù hợp kết hợp trong chu trình chăm sóc da hằng ngày",
}


class HybridRecommenderEngine:
    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model_loaded = False
        self.mode_label = "Fallback Content Engine"
        self.calib_pool_m = 120
        self.calib_lambda = 0.4751
        self.calib_beta = 0.1145
        self.calib_gamma = 0.3901
        self.kl_alpha = 0.01
        self.products: List[Dict[str, Any]] = []
        self.idx_to_product: Dict[int, Dict[str, Any]] = {}
        self.pid_to_idx: Dict[int, int] = {}
        self.n_items = 0
        self.max_seq_len = 50
        self.model: Optional[HybridNeuralCDR] = None
        self.cached_item_vecs: Optional[torch.Tensor] = None
        self.item_cell_18: Optional[np.ndarray] = None
        self.p_catalog_18: Optional[np.ndarray] = None
        self.train_item_pop: Optional[np.ndarray] = None
        self._load_all()

    def _load_all(self):
        clean_path = resolve_first_existing(CLEAN_CSV_CANDIDATES)
        if clean_path is None:
            raise FileNotFoundError(
                "Không tìm thấy file hasaki_clean.csv! Vui lòng kiểm tra thư mục output/hasaki/preprocess/."
            )
        df = pd.read_csv(clean_path)
        catalog_path = resolve_first_existing(CATALOG_CSV_CANDIDATES)
        if catalog_path is not None:
            try:
                cat_df = pd.read_csv(catalog_path, usecols=["product_id", "volume"])
                df = df.merge(cat_df, on="product_id", how="left")
            except Exception:
                pass
        calib_path = resolve_first_existing(CALIB_CANDIDATES)
        if calib_path is not None:
            with open(calib_path, "r", encoding="utf-8") as f:
                calib_cfg = json.load(f)
            opt = calib_cfg.get("proposed_2b_optimal_params", {})
            self.calib_lambda = float(opt.get("lambda", self.calib_lambda))
            self.calib_beta = float(opt.get("beta", self.calib_beta))
            self.calib_gamma = float(opt.get("gamma", self.calib_gamma))

        meta_path = resolve_first_existing(META_CANDIDATES)
        feat_path = resolve_first_existing(FEAT_CANDIDATES)
        ckpt_path = resolve_first_existing(CKPT_CANDIDATES)
        meta = None
        if meta_path is not None:
            with open(meta_path, "r", encoding="utf-8") as f:
                meta = json.load(f)
            self.max_seq_len = int(meta.get("max_seq_len", 50))

        feat_data = np.load(feat_path, allow_pickle=True) if feat_path is not None else None
        pid_to_model_idx: Dict[int, int] = {}

        if feat_data is not None:
            for key in ("item_product_ids", "product_ids", "item_ids"):
                if key in feat_data.files:
                    arr = feat_data[key].tolist()
                    if meta is not None and len(arr) == int(meta.get("n_items", -1)) + 1:
                        for m_idx, p_val in enumerate(arr):
                            if m_idx > 0 and int(p_val) > 0:
                                pid_to_model_idx[int(p_val)] = m_idx
                    else:
                        for m_idx, p_val in enumerate(arr, start=1):
                            if int(p_val) > 0:
                                pid_to_model_idx[int(p_val)] = m_idx
                    break

        if not pid_to_model_idx:
            map_path = resolve_first_existing(MAPPING_PARQUET_CANDIDATES)
            if map_path is not None:
                try:
                    mdf = pd.read_parquet(map_path)
                    if "item_idx" in mdf.columns and "product_id" in mdf.columns:
                        sub = mdf[["item_idx", "product_id"]].dropna().drop_duplicates()
                        for _, mrow in sub.iterrows():
                            m_idx = int(mrow["item_idx"])
                            p_val = int(mrow["product_id"])
                            if m_idx > 0 and p_val > 0:
                                pid_to_model_idx[p_val] = m_idx
                except Exception as exc:
                    print(f"[!] Cảnh báo khi đọc mapping parquet: {exc}")

        df = df.drop_duplicates(subset=["product_id"]).reset_index(drop=True)
        model_n_items = int(meta["n_items"]) if (meta is not None and "n_items" in meta) else 0

        if pid_to_model_idx:
            matched_count = sum(1 for pid in df["product_id"].astype(int) if pid in pid_to_model_idx)
            print(f"[✓] Đã ánh xạ chính xác {matched_count}/{len(df)} sản phẩm theo product_id -> item_idx.")
        else:
            print("[!] Không tìm thấy bảng ánh xạ item_idx, gán tuần tự 1..N theo CSV.")

        next_fallback_idx = max(model_n_items, len(df)) + 1
        used_indices = set()

        for row_i, row in df.iterrows():
            pid = int(row["product_id"])
            if pid in pid_to_model_idx and pid_to_model_idx[pid] not in used_indices:
                item_idx = pid_to_model_idx[pid]
            elif not pid_to_model_idx:
                item_idx = row_i + 1
            else:
                item_idx = next_fallback_idx
                next_fallback_idx += 1
            used_indices.add(item_idx)

            price = int(row["price"]) if pd.notna(row.get("price")) else 0
            orig_price = int(row["original_price"]) if pd.notna(row.get("original_price")) else price
            disc = int(round(float(row["discount_pct"]))) if pd.notna(row.get("discount_pct")) else 0
            if disc <= 0 and orig_price > price > 0:
                disc = int(round((orig_price - price) / orig_price * 100))
            vol_str = ""
            if "volume" in row and pd.notna(row.get("volume")):
                vol_str = str(row["volume"]).strip()
            elif pd.notna(row.get("volume_value")) and pd.notna(row.get("volume_unit")):
                v_val = row["volume_value"]
                v_fmt = int(v_val) if float(v_val).is_integer() else v_val
                vol_str = f"{v_fmt}{row['volume_unit']}"

            prod = {
                "item_idx": item_idx,
                "product_id": pid,
                "product_name": str(row.get("product_name", "")).strip(),
                "brand": str(row.get("brand", "Khác")).strip() or "Khác",
                "subtitle": str(row.get("subtitle", "")).strip() if pd.notna(row.get("subtitle")) else "",
                "category_lvl1": str(row.get("category_lvl1", "Chăm Sóc Da Mặt")).strip() if pd.notna(row.get("category_lvl1")) else "Chăm Sóc Da Mặt",
                "category_lvl2": str(row.get("category_lvl2", "")).strip() if pd.notna(row.get("category_lvl2")) else "",
                "category_leaf": str(row.get("category_leaf", "")).strip() if pd.notna(row.get("category_leaf")) else "",
                "category_path": str(row.get("category_path", "")).strip() if pd.notna(row.get("category_path")) else "",
                "price": price,
                "original_price": max(orig_price, price),
                "discount_pct": max(disc, 0),
                "skin_type": str(row.get("skin_type", "Mọi loại da")).strip() if pd.notna(row.get("skin_type")) else "Mọi loại da",
                "origin": str(row.get("origin", "")).strip() if pd.notna(row.get("origin")) else "",
                "volume": vol_str,
                "ingredients": str(row.get("ingredients", "")).strip() if pd.notna(row.get("ingredients")) else "",
                "usage": str(row.get("usage", "")).strip() if pd.notna(row.get("usage")) else "",
                "description": str(row.get("description_clean", "")).strip() if pd.notna(row.get("description_clean")) else "",
                "image_url": str(row.get("image_url", "")).strip() if pd.notna(row.get("image_url")) else "",
                "sold_count": int(row["sold_count"]) if pd.notna(row.get("sold_count")) else 0,
            }
            self.products.append(prod)
            self.idx_to_product[item_idx] = prod
            self.pid_to_idx[pid] = item_idx

        self.products.sort(key=lambda x: x["item_idx"])
        self.n_items = max([model_n_items] + list(self.idx_to_product.keys()) + [0])

        if meta is not None and feat_data is not None and ckpt_path is not None:
            try:
                item_text_svd = feat_data["item_text_svd"].astype(np.float32)
                item_cat_features = feat_data["item_cat_features"].astype(np.int64)
                item_num_features = feat_data["item_num_features"].astype(np.float32)
                self.item_cell_18 = feat_data["item_cell_18"].astype(np.int64)
                self.p_catalog_18 = feat_data["p_catalog_18"].astype(np.float64)
                self.train_item_pop = feat_data["train_item_pop"].astype(np.float64)
                hasaki_multifeat_mat = build_hasaki_multifeature_matrix(
                    item_text_svd,
                    item_cat_features,
                    item_num_features,
                    meta["cat_vocab_sizes"],
                    meta["cat_cols"],
                )
                model = HybridNeuralCDR(
                    n_items=int(meta["n_items"]),
                    max_seq_len=self.max_seq_len,
                    item_text_svd=item_text_svd,
                    item_cat_features=item_cat_features,
                    item_num_features=item_num_features,
                    hasaki_multifeat_matrix=hasaki_multifeat_mat,
                    cat_vocab_sizes=meta["cat_vocab_sizes"],
                    cat_cols=meta["cat_cols"],
                    embed_dim=64,
                    num_heads=2,
                    num_blocks=2,
                    dropout=0.2,
                ).to(self.device)
                state_dict = torch.load(ckpt_path, map_location=self.device, weights_only=True)
                model.load_state_dict(state_dict)
                model.eval()
                self.model = model
                self.cached_item_vecs = model.compute_all_item_embeddings()
                self.model_loaded = True
                self.mode_label = "Hybrid Neural CDR + AutoCalib (PyTorch)"
                print(f"[✓] Đã nạp thành công mô hình HybridNeuralCDR từ: {ckpt_path}")
                for check_idx in sorted(self.idx_to_product.keys())[:2]:
                    p_chk = self.idx_to_product[check_idx]
                    print(f"    Kiểm tra mẫu item_idx={check_idx}: [{p_chk['category_lvl1']}] {p_chk['product_name'][:55]}")
            except Exception as exc:
                print(f"[!] Cảnh báo khi nạp checkpoint PyTorch ({exc}), chuyển sang chế độ Content dự phòng.")

        if self.item_cell_18 is None:
            cats = sorted({p["category_lvl1"] for p in self.products})
            cat_map = {c: i for i, c in enumerate(cats)}
            arr = np.zeros(self.n_items + 1, dtype=np.int64)
            pop = np.zeros(self.n_items + 1, dtype=np.float64)
            for p in self.products:
                arr[p["item_idx"]] = cat_map[p["category_lvl1"]]
                pop[p["item_idx"]] = max(float(p["sold_count"]), 1.0)
            if pop[1:].sum() > 0:
                pop[1:] /= pop[1:].sum()
            self.item_cell_18 = arr
            self.train_item_pop = pop
            counts = np.bincount(arr[1:], minlength=max(len(cats), 1)).astype(np.float64)
            self.p_catalog_18 = counts / np.maximum(counts.sum(), 1.0)

    def _build_session_tensors(self, events: List[Dict[str, Any]]):
        removed_items = set()
        active_seq: List[int] = []
        raw_weights: List[float] = []
        for ev in events:
            idx = int(ev.get("item_idx", 0))
            if idx <= 0 or idx > self.n_items:
                continue
            etype = ev.get("event_type", "view")
            if etype == "remove_from_cart":
                removed_items.add(idx)
                filtered_pairs = [(i, w) for i, w in zip(active_seq, raw_weights) if i != idx]
                active_seq = [p[0] for p in filtered_pairs]
                raw_weights = [p[1] for p in filtered_pairs]
            elif etype == "add_to_cart":
                removed_items.discard(idx)
                active_seq.append(idx)
                raw_weights.append(4.0)
            elif etype == "purchase":
                removed_items.discard(idx)
                active_seq.append(idx)
                raw_weights.append(5.0)
            else:
                removed_items.discard(idx)
                active_seq.append(idx)
                raw_weights.append(1.0)
        active_seq = active_seq[-self.max_seq_len:]
        raw_weights = raw_weights[-self.max_seq_len:]
        return active_seq, raw_weights, removed_items

    def _generate_explainable_reason(
        self,
        cand_prod: Dict[str, Any],
        anchor_prod: Optional[Dict[str, Any]],
        neural_share: float,
    ) -> str:
        skin = cand_prod.get("skin_type", "")
        leaf = cand_prod.get("category_leaf", "")
        lvl2 = cand_prod.get("category_lvl2", "")
        if anchor_prod is None:
            if skin and skin != "Mọi loại da":
                return f"Lựa chọn nổi bật phù hợp cho {skin.lower()}"
            return f"Sản phẩm tiêu biểu thuộc nhóm {lvl2 or cand_prod['category_lvl1']}"
        anchor_leaf = anchor_prod.get("category_leaf", "")
        if anchor_leaf in ROUTINE_NEXT_STEP_HINTS and cand_prod["category_leaf"] != anchor_leaf:
            return ROUTINE_NEXT_STEP_HINTS[anchor_leaf]
        if cand_prod["brand"].lower() == anchor_prod["brand"].lower():
            return f"Cùng thương hiệu {cand_prod['brand']} - dễ kết hợp"
        if neural_share >= 0.50 and leaf:
            return f"Khách quan tâm {anchor_prod['brand']} thường chọn thêm {leaf.lower()}"
        if skin and skin != "Mọi loại da":
            return f"Phù hợp {skin.lower()} • Bổ sung {lvl2 or cand_prod['category_lvl1']}"
        return "Tương thích công dụng với sản phẩm vừa xem"

    def recommend(
        self,
        events: List[Dict[str, Any]],
        top_k: int = 4,
        cart_item_indices: Optional[List[int]] = None,
    ) -> Dict[str, Any]:
        t0 = time.perf_counter()
        active_seq, raw_weights, removed_items = self._build_session_tensors(events)

        model_cap = int(self.model.n_items) if (self.model_loaded and self.model is not None) else self.n_items
        valid_seq = [idx for idx in active_seq if 0 < idx <= model_cap]
        valid_weights = [w for idx, w in zip(active_seq, raw_weights) if 0 < idx <= model_cap]

        L = self.max_seq_len
        seq_arr = np.zeros((1, L), dtype=np.int64)
        w_arr = np.zeros((1, L), dtype=np.float32)
        if len(valid_seq) > 0:
            seq_arr[0, -len(valid_seq):] = valid_seq
            w_arr[0, -len(valid_weights):] = valid_weights

        if len(valid_seq) == 0:
            pop_score = np.log(self.train_item_pop + 1e-8)
            raw_scores = np.full(self.n_items + 1, -1e9, dtype=np.float64)
            lim = min(len(pop_score), self.n_items + 1)
            raw_scores[:lim] = pop_score[:lim]
            raw_scores[0] = -1e9
            base_pop = np.maximum(raw_scores - np.min(raw_scores[1:lim]), 0.0)
            content_scores = base_pop * 0.65
            neural_scores = base_pop * 0.35
            gate_neural = 0.35
        elif self.model_loaded and self.model is not None:
            seq_t = torch.from_numpy(seq_arr).to(self.device)
            w_t = torch.from_numpy(map_intent_weights_np(w_arr)).to(self.device)
            decomp = self.model.predict_next_with_decomposition(
                seq_t, seq_w=w_t, cached_item_vecs=self.cached_item_vecs
            )
            raw_scores = np.full(self.n_items + 1, -1e9, dtype=np.float64)
            content_scores = np.zeros(self.n_items + 1, dtype=np.float64)
            neural_scores = np.zeros(self.n_items + 1, dtype=np.float64)
            lim = min(len(decomp["logits"]), self.n_items + 1)
            raw_scores[:lim] = decomp["logits"][:lim]
            content_scores[:lim] = decomp["content_part"][:lim]
            neural_scores[:lim] = decomp["neural_part"][:lim]
            gate_neural = decomp["gate_neural"]
        else:
            rng = np.random.default_rng(42 + len(valid_seq))
            raw_scores = np.log(self.train_item_pop + 1e-6) + rng.normal(0, 0.05, size=self.n_items + 1)
            raw_scores[0] = -1e9
            content_scores = raw_scores * 0.65
            neural_scores = raw_scores * 0.35
            gate_neural = 0.64

        # Vô hiệu hóa các slot index không tồn tại trong danh mục sản phẩm
        for idx_check in range(1, self.n_items + 1):
            if idx_check not in self.idx_to_product:
                raw_scores[idx_check] = -1e9

        # Loại bỏ sản phẩm đã xóa, sản phẩm trong giỏ và 5 sản phẩm vừa tương tác gần nhất
        excluded = set(removed_items)
        excluded.update(active_seq[-5:])
        if cart_item_indices:
            excluded.update(int(x) for x in cart_item_indices)

        seen_signatures = set()
        for ex_idx in excluded:
            if 0 < ex_idx <= self.n_items:
                raw_scores[ex_idx] = -1e9
                ex_prod = self.idx_to_product.get(ex_idx)
                if ex_prod:
                    seen_signatures.add(_base_product_signature(ex_prod["brand"], ex_prod["product_name"]))

        anchor_prod = self.idx_to_product.get(active_seq[-1]) if len(active_seq) > 0 else None

        # Tăng điểm neo ngữ cảnh theo danh mục sản phẩm đang xem để các vị trí đầu bám sát nhu cầu
        if anchor_prod is not None:
            anc_lvl1 = anchor_prod["category_lvl1"].lower()
            anc_lvl2 = anchor_prod["category_lvl2"].lower()
            for idx_cand, p_cand in self.idx_to_product.items():
                if raw_scores[idx_cand] <= -1e8:
                    continue
                if anc_lvl2 and p_cand["category_lvl2"].lower() == anc_lvl2:
                    raw_scores[idx_cand] += 2.2
                elif anc_lvl1 and p_cand["category_lvl1"].lower() == anc_lvl1:
                    raw_scores[idx_cand] += 1.6

        valid_count = int(np.sum(raw_scores[1:] > -1e8))
        pool_m = min(max(self.calib_pool_m, top_k * 15), max(valid_count, 1))
        cand_indices = np.argpartition(-raw_scores[1:], kth=pool_m - 1)[:pool_m] + 1
        cand_raw = raw_scores[cand_indices]

        s_min, s_max = float(cand_raw.min()), float(cand_raw.max())
        s_span = max(s_max - s_min, 1e-8)
        cand_norm = (cand_raw - s_min) / s_span

        pop_safe_indices = np.clip(cand_indices, 0, len(self.train_item_pop) - 1)
        log_pop = np.log(self.train_item_pop[pop_safe_indices] + 1e-8)
        p_min, p_max = float(log_pop.min()), float(log_pop.max())
        norm_pop = (log_pop - p_min) / max(p_max - p_min, 1e-8)

        eff_gamma = 0.0 if len(active_seq) == 0 else min(self.calib_gamma, 0.10)
        eff_lambda = 0.35 if len(active_seq) == 0 else min(self.calib_lambda, 0.24)

        pop_penalties = eff_gamma * norm_pop
        rel_scores = cand_norm - pop_penalties

        n_cells = len(self.p_catalog_18)
        eye_cells = np.eye(n_cells, dtype=np.float64)
        cell_cap = len(self.item_cell_18) - 1
        if len(valid_seq) > 0:
            safe_hist = np.clip(np.array(valid_seq, dtype=np.int64), 0, cell_cap)
            hist_cells = self.item_cell_18[safe_hist]
            h_counts = eye_cells[hist_cells].sum(axis=0)
            p_hist = h_counts / max(float(h_counts.sum()), 1.0)
        else:
            p_hist = self.p_catalog_18.copy()

        p_target = (1.0 - self.calib_beta) * p_hist + self.calib_beta * self.p_catalog_18
        cand_cells = self.item_cell_18[np.clip(cand_indices, 0, cell_cap)]

        avail = np.ones(pool_m, dtype=bool)
        cell_counts = np.zeros(n_cells, dtype=np.float64)
        chosen_items: List[Dict[str, Any]] = []
        eps = 1e-12
        alpha = self.kl_alpha

        for step in range(1, top_k + 1):
            q_states = (cell_counts[None, :] + eye_cells) / float(step)
            q_tilde = (1.0 - alpha) * q_states + alpha * p_target[None, :]
            ckl_by_cell = np.sum(p_target[None, :] * np.log((p_target[None, :] + eps) / (q_tilde + eps)), axis=1)
            c_kl = ckl_by_cell[cand_cells]
            cal_bonus = np.maximum(0.0, float(np.median(c_kl)) - c_kl)

            # Hiệu chỉnh đa dạng tăng dần theo thứ hạng: Top 1-2 ưu tiên độ chuẩn, Top 3-4 mở rộng danh mục
            if len(active_seq) == 0:
                step_lambda = eff_lambda
            elif step == 1:
                step_lambda = eff_lambda * 0.25
            elif step == 2:
                step_lambda = eff_lambda * 0.55
            else:
                step_lambda = eff_lambda

            obj = (1.0 - step_lambda) * rel_scores - step_lambda * c_kl
            obj[~avail] = -1e18

            best_pos = -1
            for cand_pos in np.argsort(-obj):
                if not avail[cand_pos]:
                    continue
                c_idx_try = int(cand_indices[cand_pos])
                p_try = self.idx_to_product.get(c_idx_try)
                if p_try is None:
                    avail[cand_pos] = False
                    continue
                sig = _base_product_signature(p_try["brand"], p_try["product_name"])
                if sig in seen_signatures and np.any(avail):
                    avail[cand_pos] = False
                    continue
                best_pos = int(cand_pos)
                seen_signatures.add(sig)
                break

            if best_pos < 0:
                break

            avail[best_pos] = False
            chosen_idx = int(cand_indices[best_pos])
            chosen_cell = int(cand_cells[best_pos])
            cell_counts[chosen_cell] += 1.0

            c_raw = float(content_scores[chosen_idx])
            n_raw = float(neural_scores[chosen_idx])
            tot_raw = max(abs(c_raw) + abs(n_raw), 1e-8)
            base_norm = float(cand_norm[best_pos])

            content_contrib = round(base_norm * (abs(c_raw) / tot_raw) * (1.0 - step_lambda), 3)
            neural_contrib = round(base_norm * (abs(n_raw) / tot_raw) * (1.0 - step_lambda), 3)
            calib_contrib = round(float(cal_bonus[best_pos]) * step_lambda + 0.08, 3)
            pop_pen_val = round(-float(pop_penalties[best_pos]) * (1.0 - step_lambda), 3)
            final_score = round(max(content_contrib + neural_contrib + calib_contrib + pop_pen_val, 0.05), 2)

            chosen_items.append({
                "rank": step,
                "item_idx": chosen_idx,
                "content_score": content_contrib,
                "neural_score": neural_contrib,
                "calib_bonus": calib_contrib,
                "pop_penalty": pop_pen_val,
                "final_score": final_score,
            })

        rec_results = []
        distinct_cats = set()
        for entry in chosen_items:
            prod = dict(self.idx_to_product[entry["item_idx"]])
            distinct_cats.add(prod["category_lvl2"] or prod["category_lvl1"])
            prod["rank"] = entry["rank"]
            prod["reason"] = self._generate_explainable_reason(prod, anchor_prod, gate_neural)
            prod["score_breakdown"] = {
                "content": entry["content_score"],
                "neural": entry["neural_score"],
                "calibration": entry["calib_bonus"],
                "pop_penalty": entry["pop_penalty"],
                "total": entry["final_score"],
            }
            rec_results.append(prod)

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        neural_pct = int(round(gate_neural * 100))
        content_pct = 100 - neural_pct
        return {
            "recommendations": rec_results,
            "latency_ms": latency_ms,
            "sla_ok": latency_ms < 100.0,
            "model_mode": self.mode_label,
            "active_seq_len": len(active_seq),
            "hybrid_ratio": {
                "neural_pct": neural_pct,
                "content_pct": content_pct,
            },
            "distinct_categories": len(distinct_cats),
            "anchor_product_name": anchor_prod["product_name"] if anchor_prod else None,
        }


# 3. LƯU TRỮ PHIÊN & NHẬT KÝ TƯƠNG TÁC THẬT TRONG SQLITE (KHÔNG DỮ LIỆU MẪU)
class OperationalSessionStore:
    def __init__(self, db_path=SQLITE_DB_PATH):
        self.db_path = str(db_path)
        self.sessions: Dict[str, Dict[str, Any]] = {}
        self.latest_active_session_id: str = "KH-DEMO-01"
        self._init_db()

    def _get_conn(self):
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self):
        with self._get_conn() as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS event_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    session_id TEXT NOT NULL,
                    customer_name TEXT NOT NULL,
                    event_type TEXT NOT NULL,
                    item_idx INTEGER NOT NULL,
                    product_id INTEGER NOT NULL,
                    product_name TEXT NOT NULL,
                    brand TEXT NOT NULL,
                    latency_ms REAL NOT NULL,
                    neural_pct INTEGER NOT NULL,
                    content_pct INTEGER NOT NULL,
                    top_recs_json TEXT NOT NULL
                )
            """)
            conn.execute(
                "DELETE FROM event_logs WHERE session_id IN ('KH-885', 'KH-886', 'KH-887', 'KH-888', 'KH-889', 'KH-890')"
            )
            conn.commit()

    def clear_all_logs(self):
        with self._get_conn() as conn:
            conn.execute("DELETE FROM event_logs")
            conn.commit()

    def get_or_create_session(self, session_id: str, customer_name: Optional[str] = None) -> Dict[str, Any]:
        sid = (session_id or "KH-DEMO-01").strip()
        if sid not in self.sessions:
            self.sessions[sid] = {
                "session_id": sid,
                "customer_name": customer_name or "Khách hàng",
                "events": [],
                "cart": {},
            }
        elif customer_name:
            self.sessions[sid]["customer_name"] = customer_name
        return self.sessions[sid]

    def reset_session(self, session_id: str, customer_name: Optional[str] = None) -> Dict[str, Any]:
        sid = (session_id or "KH-DEMO-01").strip()
        prev_name = self.sessions.get(sid, {}).get("customer_name", "Khách hàng")
        self.sessions[sid] = {
            "session_id": sid,
            "customer_name": customer_name or prev_name,
            "events": [],
            "cart": {},
        }
        self.latest_active_session_id = sid
        return self.sessions[sid]

    def record_event(
        self,
        session_id: str,
        event_type: str,
        prod: Dict[str, Any],
        rec_output: Dict[str, Any],
        customer_name: Optional[str] = None,
    ) -> Dict[str, Any]:
        sess = self.get_or_create_session(session_id, customer_name=customer_name)
        self.latest_active_session_id = sess["session_id"]
        idx = prod["item_idx"]
        sess["events"].append({
            "event_type": event_type,
            "item_idx": idx,
            "product_id": prod["product_id"],
            "timestamp": datetime.now(VN_TZ).strftime("%Y-%m-%d %H:%M:%S"),
        })
        if event_type == "add_to_cart":
            sess["cart"][idx] = sess["cart"].get(idx, 0) + 1
        elif event_type == "remove_from_cart":
            sess["cart"].pop(idx, None)
        elif event_type == "purchase":
            sess["cart"].pop(idx, None)

        ts_now = datetime.now(VN_TZ).strftime("%Y-%m-%d %H:%M:%S")
        top_summary = [
            {
                "product_name": r["product_name"],
                "brand": r["brand"],
                "reason": r["reason"],
                "score_breakdown": r["score_breakdown"],
            }
            for r in rec_output["recommendations"]
        ]
        with self._get_conn() as conn:
            cur = conn.execute("""
                INSERT INTO event_logs (
                    created_at, session_id, customer_name, event_type,
                    item_idx, product_id, product_name, brand,
                    latency_ms, neural_pct, content_pct, top_recs_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                ts_now,
                sess["session_id"],
                sess["customer_name"],
                event_type,
                idx,
                prod["product_id"],
                prod["product_name"],
                prod["brand"],
                rec_output["latency_ms"],
                rec_output["hybrid_ratio"]["neural_pct"],
                rec_output["hybrid_ratio"]["content_pct"],
                json.dumps(top_summary, ensure_ascii=False),
            ))
            log_id = cur.lastrowid
            conn.commit()
        return {
            "id": log_id,
            "created_at": ts_now,
            "session_id": sess["session_id"],
            "customer_name": sess["customer_name"],
            "event_type": event_type,
            "item_idx": idx,
            "product_id": prod["product_id"],
            "product_name": prod["product_name"],
            "brand": prod["brand"],
            "latency_ms": rec_output["latency_ms"],
            "neural_pct": rec_output["hybrid_ratio"]["neural_pct"],
            "content_pct": rec_output["hybrid_ratio"]["content_pct"],
            "top_recs": top_summary,
        }

    def query_logs(
        self,
        days: Optional[int] = None,
        event_type: Optional[str] = None,
        search: Optional[str] = None,
        limit: int = 150,
    ) -> Dict[str, Any]:
        where_clauses = []
        params: List[Any] = []
        if days is not None and days > 0:
            cutoff = (datetime.now(VN_TZ) - timedelta(days=days)).strftime("%Y-%m-%d %H:%M:%S")
            where_clauses.append("created_at >= ?")
            params.append(cutoff)
        if event_type and event_type != "all":
            where_clauses.append("event_type = ?")
            params.append(event_type)
        if search and search.strip():
            q = f"%{search.strip()}%"
            where_clauses.append("(product_name LIKE ? OR session_id LIKE ? OR brand LIKE ? OR customer_name LIKE ?)")
            params.extend([q, q, q, q])
        where_sql = ("WHERE " + " AND ".join(where_clauses)) if where_clauses else ""
        with self._get_conn() as conn:
            total_count = conn.execute(f"SELECT COUNT(*) AS c FROM event_logs {where_sql}", params).fetchone()["c"]
            rows = conn.execute(
                f"SELECT * FROM event_logs {where_sql} ORDER BY id DESC LIMIT ?",
                params + [limit],
            ).fetchall()
            stats_row = conn.execute(f"""
                SELECT
                    COUNT(*) AS total_events,
                    AVG(latency_ms) AS avg_latency,
                    MAX(latency_ms) AS max_latency,
                    SUM(CASE WHEN event_type = 'view' THEN 1 ELSE 0 END) AS view_cnt,
                    SUM(CASE WHEN event_type = 'add_to_cart' THEN 1 ELSE 0 END) AS add_cnt,
                    SUM(CASE WHEN event_type = 'remove_from_cart' THEN 1 ELSE 0 END) AS rem_cnt
                FROM event_logs {where_sql}
            """, params).fetchone()
            recent_lat_rows = conn.execute(
                "SELECT id, created_at, latency_ms, event_type FROM event_logs ORDER BY id DESC LIMIT 20"
            ).fetchall()
        logs = []
        for r in rows:
            logs.append({
                "id": r["id"],
                "created_at": r["created_at"],
                "session_id": r["session_id"],
                "customer_name": r["customer_name"],
                "event_type": r["event_type"],
                "item_idx": r["item_idx"],
                "product_id": r["product_id"],
                "product_name": r["product_name"],
                "brand": r["brand"],
                "latency_ms": r["latency_ms"],
                "neural_pct": r["neural_pct"],
                "content_pct": r["content_pct"],
                "top_recs": json.loads(r["top_recs_json"]),
            })
        return {
            "total_count": total_count,
            "logs": logs,
            "stats": {
                "total_events": int(stats_row["total_events"] or 0),
                "avg_latency": round(float(stats_row["avg_latency"] or 0.0), 2),
                "max_latency": round(float(stats_row["max_latency"] or 0.0), 2),
                "view_cnt": int(stats_row["view_cnt"] or 0),
                "add_cnt": int(stats_row["add_cnt"] or 0),
                "rem_cnt": int(stats_row["rem_cnt"] or 0),
            },
            "recent_latency": list(reversed([dict(x) for x in recent_lat_rows])),
        }


# 4. KHỞI TẠO FASTAPI & CÁC ENDPOINT REST API
app = FastAPI(title="NEW STORE — Real-Time Hybrid Recommendation API", version="2.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)
engine = HybridRecommenderEngine()
store = OperationalSessionStore()


class EventRequest(BaseModel):
    session_id: str = "KH-DEMO-01"
    customer_name: Optional[str] = None
    event_type: str
    item_idx: Optional[int] = None
    product_id: Optional[int] = None


class CartQtyRequest(BaseModel):
    session_id: str = "KH-DEMO-01"
    item_idx: int
    delta: int


class SessionResetRequest(BaseModel):
    session_id: str = "KH-DEMO-01"
    customer_name: Optional[str] = None


def _format_cart(sess: Dict[str, Any]) -> List[Dict[str, Any]]:
    items = []
    for idx, qty in sess["cart"].items():
        prod = engine.idx_to_product.get(int(idx))
        if prod and qty > 0:
            items.append({
                "item_idx": prod["item_idx"],
                "product_id": prod["product_id"],
                "product_name": prod["product_name"],
                "brand": prod["brand"],
                "price": prod["price"],
                "image_url": prod["image_url"],
                "qty": int(qty),
                "subtotal": prod["price"] * int(qty),
            })
    return items


@app.get("/")
async def root_status():
    return {
        "service": "NEW STORE Real-Time Hybrid Recommendation Backend",
        "status": "running",
        "total_products": len(engine.products),
        "model_mode": engine.mode_label,
        "swagger_docs": "/docs",
    }


@app.get("/api/v1/catalog/meta")
async def get_catalog_meta():
    brand_counts: Dict[str, int] = {}
    cat_counts: Dict[str, int] = {}
    for p in engine.products:
        brand_counts[p["brand"]] = brand_counts.get(p["brand"], 0) + 1
        cat_counts[p["category_lvl1"]] = cat_counts.get(p["category_lvl1"], 0) + 1
    top_brands = sorted(brand_counts.items(), key=lambda x: -x[1])[:20]
    top_cats = sorted(cat_counts.items(), key=lambda x: -x[1])
    return {
        "total_products": len(engine.products),
        "model_mode": engine.mode_label,
        "brands": [{"name": b, "count": c} for b, c in top_brands],
        "categories": [{"name": c, "count": cnt} for c, cnt in top_cats],
    }


@app.get("/api/v1/products")
async def list_products(
    search: Optional[str] = None,
    brand: Optional[str] = None,
    category: Optional[str] = None,
    min_price: Optional[int] = None,
    max_price: Optional[int] = None,
    sort: str = "featured",
    page: int = Query(1, ge=1),
    page_size: int = Query(40, ge=4, le=80),
):
    filtered = engine.products
    if brand and brand != "all":
        filtered = [p for p in filtered if p["brand"].lower() == brand.lower()]
    if category and category != "all":
        filtered = [p for p in filtered if p["category_lvl1"].lower() == category.lower()]
    if min_price is not None:
        filtered = [p for p in filtered if p["price"] >= min_price]
    if max_price is not None:
        filtered = [p for p in filtered if p["price"] <= max_price]
    if search and search.strip():
        q = search.strip().lower()
        filtered = [
            p for p in filtered
            if q in p["product_name"].lower()
            or q in p["brand"].lower()
            or q in p["category_leaf"].lower()
            or q in p["skin_type"].lower()
        ]
    if sort == "bestseller":
        filtered = sorted(filtered, key=lambda x: -int(x.get("sold_count") or 0))
    elif sort == "price_asc":
        filtered = sorted(filtered, key=lambda x: x["price"])
    elif sort == "price_desc":
        filtered = sorted(filtered, key=lambda x: -x["price"])
    elif sort == "newest":
        filtered = sorted(filtered, key=lambda x: -x["product_id"])
    total = len(filtered)
    start = (page - 1) * page_size
    end = start + page_size
    return {
        "total": total,
        "page": page,
        "page_size": page_size,
        "total_pages": max((total + page_size - 1) // page_size, 1),
        "items": filtered[start:end],
    }


@app.get("/api/v1/products/{item_idx}")
async def get_product_detail(item_idx: int):
    prod = engine.idx_to_product.get(item_idx)
    if not prod:
        raise HTTPException(status_code=404, detail="Không tìm thấy sản phẩm")
    return prod


@app.get("/api/v1/session/{session_id}")
async def get_session_state(session_id: str):
    sess = store.get_or_create_session(session_id)
    rec_out = engine.recommend(
        sess["events"],
        top_k=4,
        cart_item_indices=list(sess["cart"].keys()),
    )
    return {
        "session_id": sess["session_id"],
        "customer_name": sess["customer_name"],
        "events_count": len(sess["events"]),
        "cart": _format_cart(sess),
        "recommendation_state": rec_out,
    }


@app.post("/api/v1/session/reset")
async def reset_session(req: SessionResetRequest):
    sess = store.reset_session(req.session_id, customer_name=req.customer_name)
    rec_out = engine.recommend(sess["events"], top_k=4, cart_item_indices=[])
    return {
        "type": "session_updated",
        "session_id": sess["session_id"],
        "customer_name": sess["customer_name"],
        "cart": _format_cart(sess),
        "recommendation_state": rec_out,
        "new_log": None,
    }


@app.post("/api/v1/events")
async def post_event(req: EventRequest):
    idx = req.item_idx
    if idx is None and req.product_id is not None:
        idx = engine.pid_to_idx.get(req.product_id)
    prod = engine.idx_to_product.get(int(idx)) if idx is not None else None
    if not prod:
        raise HTTPException(status_code=404, detail="Sản phẩm không tồn tại")
    sess = store.get_or_create_session(req.session_id, customer_name=req.customer_name)
    temp_events = list(sess["events"]) + [{"event_type": req.event_type, "item_idx": prod["item_idx"]}]
    next_cart_keys = set(sess["cart"].keys())
    if req.event_type == "add_to_cart":
        next_cart_keys.add(prod["item_idx"])
    elif req.event_type in ("remove_from_cart", "purchase"):
        next_cart_keys.discard(prod["item_idx"])

    rec_out = engine.recommend(temp_events, top_k=4, cart_item_indices=list(next_cart_keys))
    log_entry = store.record_event(
        session_id=sess["session_id"],
        event_type=req.event_type,
        prod=prod,
        rec_output=rec_out,
        customer_name=req.customer_name,
    )
    return {
        "type": "session_updated",
        "session_id": sess["session_id"],
        "customer_name": sess["customer_name"],
        "cart": _format_cart(sess),
        "recommendation_state": rec_out,
        "new_log": log_entry,
    }


@app.post("/api/v1/cart/qty")
async def update_cart_qty(req: CartQtyRequest):
    sess = store.get_or_create_session(req.session_id)
    prod = engine.idx_to_product.get(req.item_idx)
    if not prod:
        raise HTTPException(status_code=404, detail="Sản phẩm không tồn tại")
    cur_qty = sess["cart"].get(req.item_idx, 0)
    new_qty = cur_qty + req.delta
    if new_qty <= 0:
        return await post_event(
            EventRequest(
                session_id=req.session_id,
                event_type="remove_from_cart",
                item_idx=req.item_idx,
            )
        )
    sess["cart"][req.item_idx] = new_qty
    rec_out = engine.recommend(
        sess["events"],
        top_k=4,
        cart_item_indices=list(sess["cart"].keys()),
    )
    return {
        "type": "session_updated",
        "session_id": sess["session_id"],
        "customer_name": sess["customer_name"],
        "cart": _format_cart(sess),
        "recommendation_state": rec_out,
        "new_log": None,
    }


@app.get("/api/v1/ops/dashboard")
async def get_ops_dashboard(
    days: Optional[int] = None,
    event_type: Optional[str] = None,
    search: Optional[str] = None,
    session_id: Optional[str] = None,
):
    query_res = store.query_logs(days=days, event_type=event_type, search=search, limit=150)
    target_sid = session_id or store.latest_active_session_id
    sess = store.get_or_create_session(target_sid)
    rec_out = engine.recommend(
        sess["events"],
        top_k=8,
        cart_item_indices=list(sess["cart"].keys()),
    )
    return {
        "active_session_id": sess["session_id"],
        "active_customer_name": sess["customer_name"],
        "recommendation_state": rec_out,
        "logs_data": query_res,
    }


@app.post("/api/v1/ops/clear")
async def clear_ops_logs():
    store.clear_all_logs()
    return {"status": "cleared"}


if __name__ == "__main__":
    print("KHỞI ĐỘNG BACKEND API — NEW STORE (CỔNG 8000)")
    print("  • Swagger UI Kiểm thử API : http://127.0.0.1:8000/docs")
    uvicorn.run(app, host="127.0.0.1", port=8000, reload=False)