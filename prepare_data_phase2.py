import os
import json
import time
import gc
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import StandardScaler, normalize

# CẤU HÌNH ĐƯỜNG DẪN & SIÊU THAM SỐ CHUẨN BỊ DỮ LIỆU GIAI ĐOẠN 2

MAPPING_DIR = os.path.join("output", "domain_mapping")
HASAKI_CSV = os.path.join("output", "hasaki", "preprocess", "hasaki_clean.csv")
OUT_DIR = os.path.join("output", "recommendation_model", "01_prepare")
os.makedirs(OUT_DIR, exist_ok=True)

EV_PATH = os.path.join(MAPPING_DIR, "event_mapped_hasaki_5core.parquet")
MAP_PATH = os.path.join(MAPPING_DIR, "product_mapping_3tier.parquet")

MAX_SEQ_LEN = 50       # Độ dài cửa sổ lịch sử tối đa đưa vào mô hình tuần tự
SVD_DIM = 64           # Số chiều nén đặc trưng văn bản song ngữ Việt - Anh
RANDOM_STATE = 42

# Từ dừng song ngữ Việt - Anh đặc thù cho mô tả mỹ phẩm
BILINGUAL_STOPWORDS = [
    # Tiếng Việt
    "và", "cho", "của", "với", "là", "các", "có", "được", "trong", "không",
    "một", "những", "này", "khi", "để", "từ", "trên", "giúp", "làm", "mang",
    "lại", "sản", "phẩm", "hướng", "dẫn", "sử", "dụng", "thành", "phần",
    "công", "thức", "bảo", "quản", "nơi", "khô", "ráo", "thoáng", "mát",
    "tránh", "ánh", "nắng", "trực", "tiếp", "thương", "hiệu", "xuất", "xứ",
    # Tiếng Anh
    "the", "and", "for", "with", "that", "this", "from", "are", "was", "were",
    "have", "has", "had", "not", "but", "what", "all", "can", "your", "more",
    "will", "use", "used", "using", "skin", "product", "ingredients"
]


def print_step(msg):
    print(f"\n[{time.strftime('%H:%M:%S')}] {msg}")


# BƯỚC 1: TRÍCH XUẤT HỒ SƠ ĐẶC TRƯNG SẢN PHẨM MIỀN ĐÍCH (TF-IDF + SVD)

def build_hasaki_item_features():
    print_step("1. Trích xuất đặc trưng nội dung sản phẩm miền đích (TF-IDF song ngữ + SVD)...")
    df_hasaki = pd.read_csv(HASAKI_CSV)
    df_map = pd.read_parquet(MAP_PATH)

    # Lấy danh sách sản phẩm đích duy nhất từ bảng ánh xạ để đồng bộ chỉ số ID
    ref_cols = [
        "hasaki_product_id", "hasaki_product_name", "hasaki_brand",
        "category_lvl1", "category_lvl2", "macro_group", "price_tier",
        "hasaki_price_vnd", "hasaki_sold_count", "hasaki_pop_score"
    ]
    ref_cols = [c for c in ref_cols if c in df_map.columns]
    df_items = df_map[ref_cols].drop_duplicates(subset=["hasaki_product_id"]).copy()

    # Hợp nhất thêm các trường mô tả chi tiết từ dữ liệu tiền xử lý Hasaki
    extra_cols = [
        c for c in [
            "product_id", "description_clean", "description", "ingredients",
            "skin_type", "discount_pct", "rating", "rating_count"
        ]
        if c in df_hasaki.columns
    ]
    if "product_id" in extra_cols:
        df_extra = df_hasaki[extra_cols].drop_duplicates(subset=["product_id"])
        df_items = df_items.merge(df_extra, left_on="hasaki_product_id", right_on="product_id", how="left")

    df_items = df_items.sort_values("hasaki_product_id").reset_index(drop=True)
    n_items = len(df_items)
    print(f"  -> Số lượng sản phẩm đích duy nhất: {n_items:,}")

    # Đánh chỉ số item_idx từ 1 .. N (0 dành riêng cho <PAD>)
    raw_item_ids = df_items["hasaki_product_id"].astype(np.int64).values
    item_id_to_idx = {int(pid): idx + 1 for idx, pid in enumerate(raw_item_ids)}
    idx_to_item_id = {idx + 1: int(pid) for idx, pid in enumerate(raw_item_ids)}

    # 1A. Đặc trưng phân loại (Categorical -> Integer Index, 0 = <PAD>)
    df_items["category_lvl2"] = df_items["category_lvl2"].fillna("Unknown").astype(str)
    cat_cols = ["hasaki_brand", "macro_group", "category_lvl1", "category_lvl2", "price_tier"]
    item_cat_features = np.zeros((n_items + 1, len(cat_cols)), dtype=np.int64)
    cat_vocabs = {}

    for col_i, col in enumerate(cat_cols):
        vals = df_items[col].fillna("Unknown").astype(str).tolist()
        uniq_vals = sorted(set(vals))
        vocab = {v: i + 1 for i, v in enumerate(uniq_vals)}  # 0 = PAD
        cat_vocabs[col] = vocab
        item_cat_features[1:, col_i] = [vocab[v] for v in vals]

    # Chỉ số nhóm ngành hàng vĩ mô và ô phân khúc phục vụ hiệu chỉnh phân phối C_KL
    macro_names = sorted(df_items["macro_group"].unique().tolist())
    macro_to_id = {m: i for i, m in enumerate(macro_names)}
    item_macro_group = np.full(n_items + 1, -1, dtype=np.int64)
    item_macro_group[1:] = [macro_to_id[m] for m in df_items["macro_group"]]

    tier_order = {"Bình dân": 0, "Trung cấp": 1, "Cao cấp": 2}
    item_tier_id = np.full(n_items + 1, -1, dtype=np.int64)
    item_tier_id[1:] = [tier_order.get(t, 0) for t in df_items["price_tier"]]
    item_cell_18 = np.full(n_items + 1, -1, dtype=np.int64)
    item_cell_18[1:] = item_macro_group[1:] * 3 + item_tier_id[1:]

    # Phân phối danh mục chuẩn p(c) của tập sản phẩm đích
    p_catalog_macro = np.bincount(item_macro_group[1:], minlength=len(macro_names)).astype(np.float64)
    p_catalog_macro /= p_catalog_macro.sum()

    p_catalog_18 = np.bincount(item_cell_18[1:], minlength=len(macro_names) * 3).astype(np.float64)
    p_catalog_18 /= p_catalog_18.sum()

    # 1B. Đặc trưng số (Numerical: Giá VND, Chiết khấu, Rating, Số đánh giá, Lượt bán)
    num_df = pd.DataFrame(index=df_items.index)
    num_df["log_price"] = np.log1p(df_items["hasaki_price_vnd"].fillna(0).clip(lower=0))
    num_df["discount_pct"] = df_items["discount_pct"].fillna(0) if "discount_pct" in df_items.columns else 0.0
    num_df["rating"] = df_items["rating"].fillna(df_items["rating"].median()) if "rating" in df_items.columns else 4.8
    num_df["log_rating_cnt"] = np.log1p(df_items["rating_count"].fillna(0).clip(lower=0)) if "rating_count" in df_items.columns else 0.0
    num_df["log_sold_cnt"] = np.log1p(df_items["hasaki_sold_count"].fillna(0).clip(lower=0))

    scaler = StandardScaler()
    item_num_features = np.zeros((n_items + 1, num_df.shape[1]), dtype=np.float32)
    item_num_features[1:] = scaler.fit_transform(num_df.values).astype(np.float32)

    # 1C. Đặc trưng văn bản song ngữ Việt - Anh (TF-IDF + TruncatedSVD)
    def compose_bilingual_text(row):
        name = str(row.get("hasaki_product_name", ""))
        brand = str(row.get("hasaki_brand", ""))
        cat1 = str(row.get("category_lvl1", ""))
        cat2 = str(row.get("category_lvl2", ""))
        skin = str(row.get("skin_type", "")) if pd.notna(row.get("skin_type", np.nan)) else ""
        ing = str(row.get("ingredients", "")) if pd.notna(row.get("ingredients", np.nan)) else ""
        desc = str(row.get("description_clean", row.get("description", "")))
        if desc == "nan":
            desc = ""
        # Gia trọng các trường định danh chức năng chính (Tên, Danh mục cấp 2, Loại da)
        return f"{name} {name} {brand} {cat1} {cat2} {cat2} {skin} {skin} {ing} {desc}".lower()

    corpus = [compose_bilingual_text(row) for _, row in df_items.iterrows()]
    tfidf = TfidfVectorizer(
        ngram_range=(1, 2),
        max_df=0.85,
        min_df=2,
        sublinear_tf=True,
        stop_words=BILINGUAL_STOPWORDS,
    )
    tfidf_mat = tfidf.fit_transform(corpus)
    tfidf_norm = normalize(tfidf_mat, norm="l2", axis=1)
    print(f"  -> Kích thước từ điển TF-IDF (1-2 n-grams): {tfidf_norm.shape[1]:,} đặc trưng")

    # Ma trận tương đồng Cosine phục vụ phương pháp đối chiếu Content-Based
    item_tfidf_sim = np.zeros((n_items + 1, n_items + 1), dtype=np.float32)
    item_tfidf_sim[1:, 1:] = (tfidf_norm @ tfidf_norm.T).toarray().astype(np.float32)
    np.fill_diagonal(item_tfidf_sim, 0.0)

    # Giảm chiều bằng TruncatedSVD và chuẩn hóa L2 cho nhánh nội dung mô hình lai
    actual_svd_dim = min(SVD_DIM, max(2, tfidf_norm.shape[1] - 1))
    svd = TruncatedSVD(n_components=actual_svd_dim, random_state=RANDOM_STATE)
    text_svd = svd.fit_transform(tfidf_norm)
    text_svd = normalize(text_svd, norm="l2", axis=1)
    explained_var = float(svd.explained_variance_ratio_.sum())
    print(f"  -> Nén đặc trưng văn bản xuống {actual_svd_dim} chiều SVD (tỷ lệ phương sai giữ lại: {explained_var:.2%})")

    item_text_svd = np.zeros((n_items + 1, actual_svd_dim), dtype=np.float32)
    item_text_svd[1:] = text_svd.astype(np.float32)

    return {
        "n_items": n_items,
        "item_id_to_idx": item_id_to_idx,
        "idx_to_item_id": idx_to_item_id,
        "cat_cols": cat_cols,
        "cat_vocabs": cat_vocabs,
        "macro_names": macro_names,
        "item_cat_features": item_cat_features,
        "item_num_features": item_num_features,
        "item_text_svd": item_text_svd,
        "item_tfidf_sim": item_tfidf_sim,
        "item_macro_group": item_macro_group,
        "item_cell_18": item_cell_18,
        "p_catalog_macro": p_catalog_macro.astype(np.float32),
        "p_catalog_18": p_catalog_18.astype(np.float32),
        "tfidf_vocab_size": int(tfidf_norm.shape[1]),
        "svd_explained_var": explained_var,
    }


# BƯỚC 2: XỬ LÝ CHUỖI SỰ KIỆN & CHIA TẬP THEO TRỤC THỜI GIAN

def process_events_and_split(item_info):
    print_step("2. Đọc chuỗi sự kiện, gộp thao tác lặp trong phiên & chia tập theo thời gian...")
    item_id_to_idx = item_info["item_id_to_idx"]
    n_items = item_info["n_items"]

    # Chỉ đọc các cột cần thiết để tối ưu bộ nhớ khi xử lý tập dữ liệu lớn
    cols_to_read = ["user_id", "user_session", "event_time", "event_type", "event_weight", "hasaki_product_id"]
    df_ev = pd.read_parquet(EV_PATH, columns=cols_to_read)
    raw_event_count = len(df_ev)
    print(f"  -> Số dòng sự kiện nạp vào: {raw_event_count:,}")

    # Chuyển đổi event_time sang số giây nguyên (Unix epoch seconds)
    dt_utc = pd.to_datetime(df_ev["event_time"], utc=True)
    df_ev["ts"] = ((dt_utc - pd.Timestamp("1970-01-01", tz="UTC")) // pd.Timedelta("1s")).astype("int64")
    df_ev["item_idx"] = df_ev["hasaki_product_id"].map(item_id_to_idx).astype(np.int32)
    df_ev = df_ev.drop(columns=["event_time", "hasaki_product_id"])

    # Sắp xếp chuỗi hành vi theo (user_id, ts)
    df_ev = df_ev.sort_values(["user_id", "ts"], kind="mergesort").reset_index(drop=True)

    # 2A. Gộp các thao tác lặp liền kề trên cùng sản phẩm trong cùng một phiên
    same_user = df_ev["user_id"] == df_ev["user_id"].shift(1)
    same_sess = df_ev["user_session"] == df_ev["user_session"].shift(1)
    same_item = df_ev["item_idx"] == df_ev["item_idx"].shift(1)
    is_new_step = ~(same_user & same_sess & same_item)
    step_group = is_new_step.cumsum()

    type_to_code = {"view": 1, "cart": 2, "remove_from_cart": 3, "purchase": 4}
    df_ev["type_code"] = df_ev["event_type"].map(type_to_code).fillna(1).astype(np.int8)

    df_dedup = (
        df_ev.groupby(step_group, sort=False)
        .agg(
            user_id=("user_id", "first"),
            item_idx=("item_idx", "first"),
            ts=("ts", "first"),
            event_weight=("event_weight", "max"),
            max_type=("type_code", "max"),
        )
        .reset_index(drop=True)
    )
    del df_ev
    gc.collect()

    dedup_event_count = len(df_dedup)
    removed_pct = (1.0 - dedup_event_count / raw_event_count) * 100
    print(f"  -> Số bước sau khi gộp thao tác lặp liền kề: {dedup_event_count:,} (giảm {removed_pct:.2f}% bản ghi lặp).")

    # Đánh chỉ số user_idx liên tục 0 .. N_users - 1
    unique_users = df_dedup["user_id"].unique()
    user_id_to_idx = {int(uid): i for i, uid in enumerate(unique_users)}
    df_dedup["user_idx"] = df_dedup["user_id"].map(user_id_to_idx).astype(np.int32)
    n_users = len(unique_users)
    print(f"  -> Tổng số người dùng duy nhất: {n_users:,}")

    # 2B. Chia tập Leave-One-Out theo trục thời gian cho từng người dùng
    # Tương tác cuối -> Test, tương tác kế cuối -> Validation, phần trước đó -> Train
    user_pos_from_end = df_dedup.groupby("user_idx", sort=False).cumcount(ascending=False)

    test_mask = user_pos_from_end == 0
    val_mask = user_pos_from_end == 1
    train_mask = user_pos_from_end >= 2

    # Giữ lại người dùng có tối thiểu 3 bước để bảo đảm đủ dữ liệu cho Train, Val và Test
    valid_users = set(df_dedup.loc[train_mask, "user_idx"].unique())
    print(f"  -> Số người dùng đủ điều kiện chia tập (>= 3 bước): {len(valid_users):,}/{n_users:,}")

    df_train_ev = df_dedup[train_mask & df_dedup["user_idx"].isin(valid_users)].copy()
    df_val_ev = df_dedup[val_mask & df_dedup["user_idx"].isin(valid_users)].copy()
    df_test_ev = df_dedup[test_mask & df_dedup["user_idx"].isin(valid_users)].copy()

    # Tái lập chỉ số người dùng liên tục 0 .. N_valid - 1
    valid_user_list = sorted(valid_users)
    remap_u = {old_u: new_u for new_u, old_u in enumerate(valid_user_list)}
    n_valid_users = len(valid_user_list)

    df_train_ev["u"] = df_train_ev["user_idx"].map(remap_u).astype(np.int32)
    df_val_ev["u"] = df_val_ev["user_idx"].map(remap_u).astype(np.int32)
    df_test_ev["u"] = df_test_ev["user_idx"].map(remap_u).astype(np.int32)

    # 2C. Đóng gói ma trận chuỗi độ dài cố định (Left-Padding với mã 0)
    train_seq = np.zeros((n_valid_users, MAX_SEQ_LEN), dtype=np.int32)
    train_seq_weights = np.zeros((n_valid_users, MAX_SEQ_LEN), dtype=np.float32)
    train_seq_len = np.zeros(n_valid_users, dtype=np.int32)
    val_seq = np.zeros((n_valid_users, MAX_SEQ_LEN), dtype=np.int32)
    val_target = np.zeros(n_valid_users, dtype=np.int32)
    test_target = np.zeros(n_valid_users, dtype=np.int32)

    val_target[df_val_ev["u"].values] = df_val_ev["item_idx"].values
    test_target[df_test_ev["u"].values] = df_test_ev["item_idx"].values

    for u, grp in df_train_ev.groupby("u", sort=False):
        items = grp["item_idx"].values
        weights = grp["event_weight"].values.astype(np.float32)
        if len(items) > MAX_SEQ_LEN:
            items = items[-MAX_SEQ_LEN:]
            weights = weights[-MAX_SEQ_LEN:]
        L = len(items)
        train_seq[u, -L:] = items
        train_seq_weights[u, -L:] = weights
        train_seq_len[u] = L

        # val_seq nối thêm val_target vào cuối chuỗi Train để làm ngữ cảnh dự đoán Test
        if L == MAX_SEQ_LEN:
            val_seq[u, :-1] = items[1:]
            val_seq[u, -1] = val_target[u]
        else:
            val_seq[u, -(L + 1):-1] = items
            val_seq[u, -1] = val_target[u]

    # 2D. Tính phân phối độ phổ biến sản phẩm trên tập Train (tránh rò rỉ dữ liệu từ Val/Test)
    train_item_counts = np.bincount(df_train_ev["item_idx"].values, minlength=n_items + 1).astype(np.float64)
    train_item_counts[0] = 0.0
    train_item_pop = (train_item_counts / max(train_item_counts.sum(), 1.0)).astype(np.float32)

    # 2E. Tổng hợp ma trận tương tác User-Item từ tập Train cho mô hình lọc cộng tác NeuMF
    print_step("3. Tổng hợp bảng tương tác User-Item trên tập Train cho NeuMF...")
    df_train_ev["is_view"] = (df_train_ev["max_type"] == 1).astype(np.int32)
    df_train_ev["is_cart"] = (df_train_ev["max_type"] == 2).astype(np.int32)
    df_train_ev["is_remove"] = (df_train_ev["max_type"] == 3).astype(np.int32)
    df_train_ev["is_purchase"] = (df_train_ev["max_type"] == 4).astype(np.int32)

    df_neumf_train = (
        df_train_ev.groupby(["u", "item_idx"], as_index=False, sort=False)
        .agg(
            view_cnt=("is_view", "sum"),
            cart_cnt=("is_cart", "sum"),
            remove_cnt=("is_remove", "sum"),
            purchase_cnt=("is_purchase", "sum"),
            raw_score=("event_weight", "sum"),
        )
    )
    df_neumf_train["implicit_score"] = df_neumf_train["raw_score"].clip(lower=0.5).astype(np.float32)
    df_neumf_train = df_neumf_train.drop(columns=["raw_score"]).rename(columns={"u": "user_idx"})
    print(f"  -> Số cặp tương tác Train cho NeuMF: {len(df_neumf_train):,}")

    # 2F. Trích xuất tập kiểm chứng phụ theo mốc thời gian toàn cục (15/02/2020)
    ts_feb01 = int(pd.Timestamp("2020-02-01 00:00:00", tz="UTC").timestamp())
    ts_feb15 = int(pd.Timestamp("2020-02-15 00:00:00", tz="UTC").timestamp())

    df_valid = df_dedup[df_dedup["user_idx"].isin(valid_users)].copy()
    df_valid["u"] = df_valid["user_idx"].map(remap_u).astype(np.int32)
    g_train = df_valid[df_valid["ts"] < ts_feb01]
    g_test = df_valid[df_valid["ts"] >= ts_feb15]

    returning_test_users = sorted(set(g_train["u"].unique()) & set(g_test["u"].unique()))
    g_test_first = g_test[g_test["u"].isin(returning_test_users)].groupby("u", sort=False).first()
    global_split_users = g_test_first.index.values.astype(np.int32)
    global_split_targets = g_test_first["item_idx"].values.astype(np.int32)
    print(f"  -> Tập kiểm chứng phụ mốc 15/02/2020: {len(global_split_users):,} người dùng quay lại ({len(global_split_users)/max(n_valid_users,1)*100:.2f}%).")

    return {
        "raw_event_count": raw_event_count,
        "dedup_event_count": dedup_event_count,
        "n_valid_users": n_valid_users,
        "train_seq": train_seq,
        "train_seq_weights": train_seq_weights,
        "train_seq_len": train_seq_len,
        "val_seq": val_seq,
        "val_target": val_target,
        "test_target": test_target,
        "train_item_pop": train_item_pop,
        "df_neumf_train": df_neumf_train,
        "global_split_users": global_split_users,
        "global_split_targets": global_split_targets,
    }


# BƯỚC 3: LƯU CÁC TỆP TENSOR ĐẦU VÀO CHO GIAI ĐOẠN HUẤN LUYỆN

def main():
    t0 = time.time()
    item_info = build_hasaki_item_features()
    seq_info = process_events_and_split(item_info)

    print_step("4. Lưu các tệp dữ liệu đã đóng gói vào output/recommendation_model/01_prepare/...")

    item_feat_path = os.path.join(OUT_DIR, "hasaki_item_features.npz")
    np.savez_compressed(
        item_feat_path,
        item_text_svd=item_info["item_text_svd"],
        item_cat_features=item_info["item_cat_features"],
        item_num_features=item_info["item_num_features"],
        item_tfidf_sim=item_info["item_tfidf_sim"],
        item_macro_group=item_info["item_macro_group"],
        item_cell_18=item_info["item_cell_18"],
        p_catalog_macro=item_info["p_catalog_macro"],
        p_catalog_18=item_info["p_catalog_18"],
        train_item_pop=seq_info["train_item_pop"],
    )

    seq_path = os.path.join(OUT_DIR, "phase2_sequences.npz")
    np.savez_compressed(
        seq_path,
        train_seq=seq_info["train_seq"],
        train_seq_weights=seq_info["train_seq_weights"],
        train_seq_len=seq_info["train_seq_len"],
        val_seq=seq_info["val_seq"],
        val_target=seq_info["val_target"],
        test_target=seq_info["test_target"],
        global_split_users=seq_info["global_split_users"],
        global_split_targets=seq_info["global_split_targets"],
    )

    neumf_path = os.path.join(OUT_DIR, "train_user_item_neumf.parquet")
    seq_info["df_neumf_train"].to_parquet(neumf_path, index=False)

    meta = {
        "n_users": int(seq_info["n_valid_users"]),
        "n_items": int(item_info["n_items"]),
        "max_seq_len": int(MAX_SEQ_LEN),
        "text_svd_dim": int(item_info["item_text_svd"].shape[1]),
        "num_feat_dim": int(item_info["item_num_features"].shape[1]),
        "cat_cols": item_info["cat_cols"],
        "cat_vocab_sizes": {k: len(v) + 1 for k, v in item_info["cat_vocabs"].items()},
        "macro_names": item_info["macro_names"],
        "tfidf_vocab_size": item_info["tfidf_vocab_size"],
        "svd_explained_var": round(item_info["svd_explained_var"], 4),
        "raw_event_count": int(seq_info["raw_event_count"]),
        "dedup_event_count": int(seq_info["dedup_event_count"]),
        "neumf_train_pairs": int(len(seq_info["df_neumf_train"])),
        "global_feb2020_returning_users": int(len(seq_info["global_split_users"])),
    }
    meta_path = os.path.join(OUT_DIR, "phase2_metadata.json")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    elapsed = time.time() - t0
    print("\n" + "=" * 85)
    print(f"[✓] HOÀN TẤT CHUẨN BỊ DỮ LIỆU TRONG {elapsed:.2f} GIÂY!")
    print("=" * 85)
    print(f"  1. {item_feat_path}")
    print(f"  2. {seq_path}")
    print(f"  3. {neumf_path}")
    print(f"  4. {meta_path}")


if __name__ == "__main__":
    main()