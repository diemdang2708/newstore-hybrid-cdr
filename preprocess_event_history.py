import argparse
import collections
import glob
import os
import re
import warnings

import numpy as np
import pandas as pd

try:
    import pyarrow as pa
    import pyarrow.parquet as pq
except ImportError as exc:
    raise ImportError(
        "Thiếu thư viện 'pyarrow' để đọc/ghi định dạng .parquet. "
        "Vui lòng cài đặt bằng lệnh: pip install pyarrow"
    ) from exc

warnings.filterwarnings("ignore")


# CẤU HÌNH TRUNG TÂM & LƯỢC ĐỒ DỮ LIỆU (SHARED CONFIGURATION)

RAW_EVENT_DIR = os.path.join("data", "event_history")
PREPROCESS_DIR = os.path.join("output", "event_history", "preprocess")
os.makedirs(PREPROCESS_DIR, exist_ok=True)

# Tệp dữ liệu đầu ra chính định dạng Parquet (nén Snappy, đọc/ghi nhanh, tránh khóa tệp)
CLEAN_EVENTS_PARQUET = os.path.join(PREPROCESS_DIR, "event_clean_5core.parquet")
UI_MATRIX_PARQUET = os.path.join(PREPROCESS_DIR, "user_item_implicit_5core.parquet")

# Tệp báo cáo thống kê & 2 tệp mẫu 1.000 dòng dạng CSV phục vụ kiểm tra trực quan
SUMMARY_FILE = os.path.join(PREPROCESS_DIR, "preprocess_summary.txt")
PREVIEW_EVENTS_CSV = os.path.join(PREPROCESS_DIR, "preview_event_clean_1000.csv")
PREVIEW_UI_CSV = os.path.join(PREPROCESS_DIR, "preview_user_item_1000.csv")

# Siêu tham số tiền xử lý & trọng số tín hiệu tương tác ngầm (Implicit Feedback)
CHUNK_SIZE = 500_000
MIN_USER_EVENTS = 5
MIN_ITEM_EVENTS = 5
MAX_KCORE_ITERS = 10

EVENT_WEIGHTS = {
    "view": 1.0,
    "cart": 3.0,
    "remove_from_cart": -1.0,
    "purchase": 5.0,
}

RAW_COLS = [
    "event_time", "event_type", "product_id", "category_id",
    "category_code", "brand", "price", "user_id", "user_session",
]
KEEP_COLS = [
    "event_time", "event_type", "product_id", "category_id",
    "brand", "price", "user_id", "user_session",
]
RAW_DTYPES = {
    "event_type": "string",
    "product_id": "int64",
    "category_id": "string",
    "category_code": "string",
    "brand": "string",
    "price": "float64",
    "user_id": "int64",
    "user_session": "string",
}

CLEAN_EVENT_PA_SCHEMA = pa.schema([
    ("event_time", pa.string()),
    ("event_type", pa.string()),
    ("product_id", pa.int64()),
    ("category_id", pa.string()),
    ("brand", pa.string()),
    ("price", pa.float64()),
    ("user_id", pa.int64()),
    ("user_session", pa.string()),
    ("event_weight", pa.float64()),
])



# XỬ LÝ DỮ LIỆU TỪ NGUỒN THÔ & XUẤT ĐỊNH DẠNG PARQUET

def _list_ordered_raw_files(data_dir: str) -> list:
    """Liệt kê và sắp xếp các tệp dữ liệu thô theo đúng trình tự thời gian."""
    if os.path.isfile(data_dir):
        csv_files = [data_dir]
    else:
        csv_files = sorted(glob.glob(os.path.join(data_dir, "*.csv")))
    if not csv_files:
        raise FileNotFoundError(f"Không tìm thấy tệp .csv nào trong '{data_dir}'")

    month_order = {"2019-oct": 1, "2019-nov": 2, "2019-dec": 3, "2020-jan": 4, "2020-feb": 5}
    return sorted(
        csv_files,
        key=lambda p: (month_order.get(os.path.splitext(os.path.basename(p))[0].lower(), 99), os.path.basename(p)),
    )


def _iter_dedup_valid_chunks(csv_files: list, stats: dict = None):
    """
    Bộ đọc dùng chung (Single Source of Truth) cho cả 3 bước:
    Đọc từng lô -> loại bỏ đơn giá âm (price < 0) -> khử trùng lặp toàn dòng theo từng tệp.
    """
    for fpath in csv_files:
        seen_hashes = set()
        for chunk in pd.read_csv(fpath, usecols=RAW_COLS, dtype=RAW_DTYPES, chunksize=CHUNK_SIZE):
            if stats is not None:
                stats["raw_total"] += len(chunk)

            # 1. Loại bỏ giá bị thiếu hoặc giá âm (giữ lại price == 0 cho quà tặng/mẫu thử)
            valid_price_mask = chunk["price"].notna() & (chunk["price"] >= 0)
            if stats is not None:
                stats["dropped_neg_price"] += int((~valid_price_mask).sum())
            chunk = chunk.loc[valid_price_mask]
            if chunk.empty:
                continue

            # 2. Khử trùng lặp toàn dòng trong nội bộ lô và xuyên suốt tệp tháng
            row_h = pd.util.hash_pandas_object(chunk, index=False).to_numpy()
            dup_mask = np.fromiter((h in seen_hashes for h in row_h), dtype=bool, count=len(chunk))
            _, first_idx = np.unique(row_h, return_index=True)
            in_chunk_seen = np.ones(len(chunk), dtype=bool)
            in_chunk_seen[first_idx] = False
            dup_mask = dup_mask | in_chunk_seen
            seen_hashes.update(row_h.tolist())

            if stats is not None:
                stats["dropped_dups"] += int(dup_mask.sum())
            chunk = chunk.loc[~dup_mask]
            if not chunk.empty:
                yield chunk


def _accumulate_ui_chunk(chunk: pd.DataFrame, ui_agg: dict) -> None:
    """Cộng dồn thống kê hành vi theo từng cặp (user_id, product_id) từ lô dữ liệu sạch."""
    et_s = chunk["event_type"].astype(str)
    work = pd.DataFrame({
        "user_id": chunk["user_id"].astype("int64"),
        "product_id": chunk["product_id"].astype("int64"),
        "category_id": chunk["category_id"].astype(str),
        "brand": chunk["brand"].astype(str),
        "price": chunk["price"].astype("float64"),
        "is_view": (et_s == "view").astype(np.int32),
        "is_cart": (et_s == "cart").astype(np.int32),
        "is_remove": (et_s == "remove_from_cart").astype(np.int32),
        "is_purchase": (et_s == "purchase").astype(np.int32),
        "event_weight": chunk["event_weight"].astype("float64"),
        "event_time": chunk["event_time"].astype(str),
    })

    grp = work.groupby(["user_id", "product_id"], as_index=False).agg(
        category_id=("category_id", "last"),
        brand=("brand", "last"),
        price=("price", "max"),
        view_cnt=("is_view", "sum"),
        cart_cnt=("is_cart", "sum"),
        remove_cnt=("is_remove", "sum"),
        purchase_cnt=("is_purchase", "sum"),
        raw_score=("event_weight", "sum"),
        last_event_time=("event_time", "max"),
    )

    for row in grp.itertuples(index=False):
        key = (int(row.user_id), int(row.product_id))
        if key not in ui_agg:
            ui_agg[key] = [
                row.category_id, row.brand, float(row.price),
                int(row.view_cnt), int(row.cart_cnt), int(row.remove_cnt), int(row.purchase_cnt),
                float(row.raw_score), str(row.last_event_time),
            ]
        else:
            cur = ui_agg[key]
            cur[0] = row.category_id
            cur[1] = row.brand
            cur[2] = max(cur[2], float(row.price))
            cur[3] += int(row.view_cnt)
            cur[4] += int(row.cart_cnt)
            cur[5] += int(row.remove_cnt)
            cur[6] += int(row.purchase_cnt)
            cur[7] += float(row.raw_score)
            if str(row.last_event_time) > cur[8]:
                cur[8] = str(row.last_event_time)


def _save_ui_parquet(ui_agg: dict) -> int:
    """Chuyển đổi bảng cộng dồn User-Item sang DataFrame và ghi nguyên tử ra Parquet."""
    ui_records = [
        (
            uid, pid, v[0], v[1], v[2],
            v[3], v[4], v[5], v[6],
            max(0.5, round(v[7], 2)), v[8],
        )
        for (uid, pid), v in ui_agg.items()
    ]
    ui_df = pd.DataFrame(
        ui_records,
        columns=[
            "user_id", "product_id", "category_id", "brand", "price",
            "view_cnt", "cart_cnt", "remove_cnt", "purchase_cnt",
            "implicit_score", "last_event_time",
        ],
    )
    ui_df["user_id"] = ui_df["user_id"].astype("int64")
    ui_df["product_id"] = ui_df["product_id"].astype("int64")
    ui_df["category_id"] = ui_df["category_id"].astype(str)
    ui_df["brand"] = ui_df["brand"].astype(str)
    ui_df["price"] = ui_df["price"].astype("float64")
    for col in ("view_cnt", "cart_cnt", "remove_cnt", "purchase_cnt"):
        ui_df[col] = ui_df[col].astype("int32")
    ui_df["implicit_score"] = ui_df["implicit_score"].astype("float64")
    ui_df["last_event_time"] = ui_df["last_event_time"].astype(str)

    tmp_ui_path = UI_MATRIX_PARQUET + ".tmp"
    ui_df.to_parquet(tmp_ui_path, engine="pyarrow", compression="snappy", index=False)
    os.replace(tmp_ui_path, UI_MATRIX_PARQUET)
    return len(ui_df)


def run_preprocess(data_dir: str = RAW_EVENT_DIR) -> None:
    """Chạy toàn bộ quy trình tiền xử lý từ 5 tệp CSV thô và xuất thẳng ra Parquet."""
    csv_files = _list_ordered_raw_files(data_dir)
    log_lines = []

    def out(*args):
        msg = " ".join(str(x) for x in args)
        print(msg)
        log_lines.append(msg)

    out("=" * 80)
    out("TIỀN XỬ LÝ DỮ LIỆU HÀNH VI NGƯỜI DÙNG (EVENT HISTORY PREPROCESSING)")
    out("=" * 80)
    out(f"Số tệp đầu vào: {len(csv_files)} | Ngưỡng lọc k-core: user >= {MIN_USER_EVENTS}, item >= {MIN_ITEM_EVENTS}")

    # Bước 1: Quét lần 1 lập từ điển ánh xạ product_id -> brand & đếm tần suất hợp lệ
    out("\n[Bước 1/3] Quét lần 1: Lập bảng ánh xạ product_id -> brand & đếm tương tác hợp lệ...")
    product_brand_map = {}
    user_counts = collections.Counter()
    item_counts = collections.Counter()
    stats = {"raw_total": 0, "dropped_neg_price": 0, "dropped_dups": 0}

    for chunk in _iter_dedup_valid_chunks(csv_files, stats=stats):
        has_b = chunk["brand"].notna()
        if has_b.any():
            b_pairs = chunk.loc[has_b, ["product_id", "brand"]].drop_duplicates("product_id")
            for pid, bval in zip(
                b_pairs["product_id"].tolist(),
                b_pairs["brand"].astype(str).str.strip().str.lower().tolist(),
            ):
                if bval and bval != "nan" and pid not in product_brand_map:
                    product_brand_map[int(pid)] = bval

        for uid, cnt in chunk["user_id"].value_counts().items():
            user_counts[int(uid)] += int(cnt)
        for pid, cnt in chunk["product_id"].value_counts().items():
            item_counts[int(pid)] += int(cnt)

    clean_base_total = stats["raw_total"] - stats["dropped_neg_price"] - stats["dropped_dups"]
    out(f"  - Tổng dòng thô ban đầu           : {stats['raw_total']:,}")
    out(f"  - Loại bỏ giá âm (price < 0)      : {stats['dropped_neg_price']:,}")
    out(f"  - Loại bỏ trùng lặp toàn dòng     : {stats['dropped_dups']:,}")
    out(f"  - Số dòng sạch trước lọc k-core   : {clean_base_total:,}")
    out(f"  - Số sản phẩm ánh xạ được brand   : {len(product_brand_map):,}")

    # Bước 2: Lọc lặp 5-core đến khi hội tụ
    out(f"\n[Bước 2/3] Lọc lặp {MIN_USER_EVENTS}-core để loại bỏ nhiễu thưa cực đoan...")
    valid_users = {u for u, c in user_counts.items() if c >= MIN_USER_EVENTS}
    valid_items = {i for i, c in item_counts.items() if c >= MIN_ITEM_EVENTS}

    for it in range(1, MAX_KCORE_ITERS + 1):
        u_cnt_iter = collections.Counter()
        i_cnt_iter = collections.Counter()
        for chunk in _iter_dedup_valid_chunks(csv_files):
            sub = chunk[chunk["user_id"].isin(valid_users) & chunk["product_id"].isin(valid_items)]
            for uid, cnt in sub["user_id"].value_counts().items():
                u_cnt_iter[int(uid)] += int(cnt)
            for pid, cnt in sub["product_id"].value_counts().items():
                i_cnt_iter[int(pid)] += int(cnt)

        new_users = {u for u, c in u_cnt_iter.items() if c >= MIN_USER_EVENTS}
        new_items = {i for i, c in i_cnt_iter.items() if c >= MIN_ITEM_EVENTS}
        out(f"  - Vòng lặp k-core #{it}: {len(new_users):,} users | {len(new_items):,} items")
        if new_users == valid_users and new_items == valid_items:
            break
        valid_users, valid_items = new_users, new_items

    # Bước 3: Xuất Parquet sạch 5-core & ma trận tương tác ngầm
    out("\n[Bước 3/3] Ghi tệp dữ liệu hành vi sạch & tổng hợp ma trận tương tác ngầm (Parquet)...")
    tmp_events_path = CLEAN_EVENTS_PARQUET + ".tmp"
    writer = pq.ParquetWriter(tmp_events_path, CLEAN_EVENT_PA_SCHEMA, compression="snappy")

    final_rows = 0
    brand_filled_by_map = 0
    brand_unknown_cnt = 0
    imputed_session_cnt = 0
    ui_agg = {}

    try:
        for chunk in _iter_dedup_valid_chunks(csv_files):
            sub = chunk[chunk["user_id"].isin(valid_users) & chunk["product_id"].isin(valid_items)].copy()
            if sub.empty:
                continue

            sub = sub[KEEP_COLS]

            # Điền khuyết brand theo từ điển product_id -> brand
            b_clean = sub["brand"].astype("object")
            is_na_b = pd.isna(b_clean) | (b_clean.astype(str).str.strip() == "")
            if is_na_b.any():
                mapped = sub.loc[is_na_b, "product_id"].map(product_brand_map)
                brand_filled_by_map += int(mapped.notna().sum())
                b_clean.loc[is_na_b] = mapped.fillna("unknown")
            b_clean = b_clean.astype(str).str.strip().str.lower()
            brand_unknown_cnt += int((b_clean == "unknown").sum())
            sub["brand"] = b_clean

            # Điền khuyết user_session bằng mã phiên tổng hợp theo user + ngày
            na_sess = sub["user_session"].isna() | (sub["user_session"].astype(str).str.strip() == "")
            if na_sess.any():
                imputed_session_cnt += int(na_sess.sum())
                sub.loc[na_sess, "user_session"] = (
                    "synth_" + sub.loc[na_sess, "user_id"].astype(str) + "_"
                    + sub.loc[na_sess, "event_time"].astype(str).str.slice(0, 10)
                )

            # Gán trọng số phản hồi ngầm và chuẩn hóa kiểu dữ liệu Parquet
            sub["event_weight"] = sub["event_type"].astype(str).map(EVENT_WEIGHTS).fillna(1.0)
            for col in ("event_time", "event_type", "category_id", "brand", "user_session"):
                sub[col] = sub[col].astype(str)
            for col in ("product_id", "user_id"):
                sub[col] = sub[col].astype("int64")
            for col in ("price", "event_weight"):
                sub[col] = sub[col].astype("float64")

            table = pa.Table.from_pandas(sub, schema=CLEAN_EVENT_PA_SCHEMA, preserve_index=False)
            writer.write_table(table)
            final_rows += len(sub)
            _accumulate_ui_chunk(sub, ui_agg)
    finally:
        writer.close()

    os.replace(tmp_events_path, CLEAN_EVENTS_PARQUET)
    ui_pairs_cnt = _save_ui_parquet(ui_agg)
    new_sparsity = 1.0 - (ui_pairs_cnt / max(1, len(valid_users) * len(valid_items)))

    out(f"  - Tổng dòng hành vi sạch (5-core) : {final_rows:,} dòng -> '{CLEAN_EVENTS_PARQUET}'")
    out(f"  - Số cặp tương tác User-Item      : {ui_pairs_cnt:,} cặp -> '{UI_MATRIX_PARQUET}'")
    out(f"  - Số User / Product sau lọc       : {len(valid_users):,} users × {len(valid_items):,} items")
    out(f"  - Độ thưa ma trận mới (Sparsity)  : {new_sparsity:.4%}")
    out(f"  - Điền khuyết brand qua product_id: {brand_filled_by_map:,} dòng (còn lại 'unknown': {brand_unknown_cnt:,})")
    out(f"  - Điền khuyết user_session        : {imputed_session_cnt:,} dòng")

    with open(SUMMARY_FILE, "w", encoding="utf-8") as f:
        f.write("\n".join(log_lines))



# HẬU KIỂM ĐỘC LẬP TOÀN TỆP PARQUET (READ-ONLY) & XUẤT MẪU XEM TRƯỚC

def _parse_expected_counts():
    """Đọc số liệu kỳ vọng từ preprocess_summary.txt để đối chiếu chéo."""
    expected_events = None
    expected_pairs = None
    if os.path.exists(SUMMARY_FILE):
        with open(SUMMARY_FILE, "r", encoding="utf-8") as f:
            text = f.read()
        m_ev = re.search(r"Tổng dòng hành vi sạch \(5-core\)\s*:\s*([\d,]+)", text)
        m_ui = re.search(r"Số cặp tương tác User-Item\s*:\s*([\d,]+)", text)
        if m_ev:
            expected_events = int(m_ev.group(1).replace(",", ""))
        if m_ui:
            expected_pairs = int(m_ui.group(1).replace(",", ""))
    return expected_events, expected_pairs


def verify_parquet_outputs() -> None:
    """Hậu kiểm toàn bộ 2 tệp .parquet (chỉ đọc) và xuất 2 tệp mẫu 1.000 dòng .csv."""
    expected_ev, expected_ui = _parse_expected_counts()

    print("\n" + "=" * 80)
    print("HẬU KIỂM TOÀN TỆP DỮ LIỆU PARQUET SAU TIỀN XỬ LÝ (READ-ONLY)")
    print("=" * 80)

    # 1. Kiểm chứng event_clean_5core.parquet
    print("\n--- 1. Kiểm chứng tệp sự kiện sạch 5-core (event_clean_5core.parquet) ---")
    if not os.path.exists(CLEAN_EVENTS_PARQUET):
        raise FileNotFoundError(f"Không tìm thấy tệp: {CLEAN_EVENTS_PARQUET}")

    ev_size_mb = os.path.getsize(CLEAN_EVENTS_PARQUET) / (1024 * 1024)
    pf_ev = pq.ParquetFile(CLEAN_EVENTS_PARQUET)
    total_rows = 0
    total_nulls = 0
    neg_prices = 0
    min_time = None
    max_time = None
    sample_ev_df = None

    for batch in pf_ev.iter_batches(batch_size=CHUNK_SIZE):
        df_b = batch.to_pandas()
        if sample_ev_df is None:
            sample_ev_df = df_b.head(1000).copy()
        total_rows += len(df_b)
        total_nulls += int(df_b.isna().sum().sum())
        neg_prices += int((df_b["price"] < 0).sum())
        c_min = str(df_b["event_time"].min())
        c_max = str(df_b["event_time"].max())
        if min_time is None or c_min < min_time:
            min_time = c_min
        if max_time is None or c_max > max_time:
            max_time = c_max

    assert total_nulls == 0, f"Phát hiện {total_nulls:,} ô NaN trong event_clean_5core.parquet!"
    assert neg_prices == 0, f"Phát hiện {neg_prices:,} dòng giá âm trong event_clean_5core.parquet!"
    if expected_ev is not None:
        assert total_rows == expected_ev, f"Lệch số dòng! Thực tế={total_rows:,}, Báo cáo={expected_ev:,}"

    if sample_ev_df is not None:
        sample_ev_df.to_csv(PREVIEW_EVENTS_CSV, index=False, encoding="utf-8")

    print(f"[ĐẠT] Dung lượng Parquet : {ev_size_mb:.2f} MB | Tổng số dòng: {total_rows:,} (Khớp báo cáo)")
    print(f"[ĐẠT] Toàn vẹn dữ liệu   : 0 giá trị NaN | 0 giá âm")
    print(f"[ĐẠT] Dải thời gian      : {min_time}  -->  {max_time}")
    print(f"[ĐẠT] Xuất mẫu 1.000 dòng -> '{PREVIEW_EVENTS_CSV}'")
    if sample_ev_df is not None:
        print(sample_ev_df.head(5).to_string(index=False))

    # 2. Kiểm chứng user_item_implicit_5core.parquet
    print("\n--- 2. Kiểm chứng bảng tương tác User-Item (user_item_implicit_5core.parquet) ---")
    if not os.path.exists(UI_MATRIX_PARQUET):
        raise FileNotFoundError(f"Không tìm thấy tệp: {UI_MATRIX_PARQUET}")

    ui_size_mb = os.path.getsize(UI_MATRIX_PARQUET) / (1024 * 1024)
    df_ui = pd.read_parquet(UI_MATRIX_PARQUET, engine="pyarrow")

    ui_rows = len(df_ui)
    ui_nulls = int(df_ui.isna().sum().sum())
    min_score = float(df_ui["implicit_score"].min())
    mean_score = float(df_ui["implicit_score"].mean())
    max_score = float(df_ui["implicit_score"].max())

    assert ui_nulls == 0, f"Phát hiện {ui_nulls:,} ô NaN trong user_item_implicit_5core.parquet!"
    assert min_score >= 0.5, f"Điểm implicit_score nhỏ nhất ({min_score}) thấp hơn ngưỡng sàn 0.5!"
    if expected_ui is not None:
        assert ui_rows == expected_ui, f"Lệch số cặp User-Item! Thực tế={ui_rows:,}, Báo cáo={expected_ui:,}"

    df_ui.head(1000).to_csv(PREVIEW_UI_CSV, index=False, encoding="utf-8")

    print(f"[ĐẠT] Dung lượng Parquet : {ui_size_mb:.2f} MB | Số cặp User-Item: {ui_rows:,} (Khớp báo cáo)")
    print(f"[ĐẠT] Toàn vẹn dữ liệu   : 0 giá trị NaN")
    print(f"[ĐẠT] Điểm implicit_score: min={min_score:.2f}, mean={mean_score:.2f}, max={max_score:.2f}")
    print(f"[ĐẠT] Xuất mẫu 1.000 dòng -> '{PREVIEW_UI_CSV}'")
    print(df_ui.head(5).to_string(index=False))
    print("\n[✓] HOÀN TẤT TOÀN BỘ TIỀN XỬ LÝ & HẬU KIỂM DỮ LIỆU HÀNH VI!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Pipeline tiền xử lý từ dữ liệu thô & hậu kiểm Parquet.")
    parser.add_argument("--data-dir", default=RAW_EVENT_DIR, help="Thư mục chứa 5 tệp CSV gốc.")
    parser.add_argument("--check-only", action="store_true", help="Chỉ chạy hậu kiểm trên các tệp Parquet.")
    args = parser.parse_args()

    if args.check_only:
        verify_parquet_outputs()
    else:
        run_preprocess(args.data_dir)
        verify_parquet_outputs()