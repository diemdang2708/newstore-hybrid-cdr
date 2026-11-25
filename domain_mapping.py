import argparse
import os
import time
import warnings
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.stats import spearmanr, skew
from sklearn.cluster import AgglomerativeClustering
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")


# CẤU HÌNH TRUNG TÂM & ĐƯỜNG DẪN DỮ LIỆU

# Đường dẫn đầu vào Hasaki đã làm sạch
HASAKI_CLEAN_CSV = os.path.join("output", "hasaki", "preprocess", "hasaki_clean.csv")

# Đường dẫn đầu vào từ bước tiền xử lý hành vi
PREPROCESS_DIR = os.path.join("output", "event_history", "preprocess")
CLEAN_EVENTS_PARQUET = os.path.join(PREPROCESS_DIR, "event_clean_5core.parquet")
UI_MATRIX_PARQUET = os.path.join(PREPROCESS_DIR, "user_item_implicit_5core.parquet")

# Đường dẫn đầu ra của bước Ánh xạ không gian sản phẩm 3 tầng
DOMAIN_MAPPING_DIR = os.path.join("output", "domain_mapping")
os.makedirs(DOMAIN_MAPPING_DIR, exist_ok=True)

SENSITIVITY_CSV_PATH = os.path.join(DOMAIN_MAPPING_DIR, "sensitivity_check_thresholds.csv")
MAPPING_TABLE_PATH = os.path.join(DOMAIN_MAPPING_DIR, "product_mapping_3tier.parquet")
MAPPED_EVENT_PATH = os.path.join(DOMAIN_MAPPING_DIR, "event_mapped_hasaki_5core.parquet")
MAPPED_UI_PATH = os.path.join(DOMAIN_MAPPING_DIR, "user_item_mapped_hasaki_5core.parquet")
REPORT_PATH = os.path.join(DOMAIN_MAPPING_DIR, "mapping_validation_report.txt")

RANDOM_SEED = 42


def compute_kl_divergence(p: np.ndarray, q: np.ndarray, alpha: float = 0.01) -> float:
    """Tính độ lệch phân phối C_KL(p || q) có làm mượt theo Steck (ACM RecSys 2018)."""
    p = np.asarray(p, dtype=np.float64)
    q = np.asarray(q, dtype=np.float64)
    p = p / p.sum()
    q = q / q.sum()
    q_tilde = (1.0 - alpha) * q + alpha * p
    mask = p > 0
    return float(np.sum(p[mask] * np.log(p[mask] / q_tilde[mask])))


def prepare_hasaki_catalog(hasaki_path: str) -> pd.DataFrame:
    """Chuẩn hóa 6 siêu nhóm ngành hàng, 3 phân khúc giá và điểm phổ biến trên Hasaki."""
    df_h = pd.read_csv(hasaki_path)

    # Gộp 6 danh mục cấp 1 quy mô nhỏ (< 20 SP) để mọi ô ánh xạ đều có >= 17 sản phẩm đích
    tiny_cats = [
        "Thực Phẩm Chức Năng",
        "Nước Hoa",
        "Sản Phẩm Cho Bé",
        "Mini / Sample",
        "Chăm Sóc Cho Nam",
        "Điện Gia Dụng",
    ]
    df_h["macro_group"] = np.where(
        df_h["category_lvl1"].isin(tiny_cats),
        "Chăm Sóc Chuyên Biệt & Khác",
        df_h["category_lvl1"],
    )

    # Điểm phổ biến tổng hợp từ dữ liệu bán hàng & đánh giá thật trên Hasaki
    df_h["hasaki_pop_score"] = (
        0.70 * df_h["sold_count"].rank(pct=True, method="average")
        + 0.25 * df_h["rating_count"].rank(pct=True, method="average")
        + 0.05 * df_h["rating"].fillna(0).rank(pct=True, method="average")
    )

    # Phân vị giá nội nhóm ngành hàng (3 mức: Bình dân, Trung cấp, Cao cấp)
    df_h["price_pct"] = df_h.groupby("macro_group")["price"].rank(pct=True, method="first")
    df_h["price_tier"] = pd.cut(
        df_h["price_pct"],
        bins=[0.0, 1.0 / 3.0, 2.0 / 3.0, 1.000001],
        labels=["Bình dân", "Trung cấp", "Cao cấp"],
        include_lowest=True,
    ).astype(str)

    return df_h


def build_base_category_profiles(df_src_items: pd.DataFrame, cat_uniques: np.ndarray) -> tuple:
    """Tính hồ sơ hành vi & giá của từng category_id, xử lý lệch phải bằng log1p(price)."""
    cat_stats = (
        df_src_items.groupby("category_id")
        .agg(
            n_items=("product_id", "count"),
            total_events=("total_events", "sum"),
            total_pos_score=("pos_implicit_score", "sum"),
            median_price=("price", "median"),
            cart_sum=("cart_cnt", "sum"),
            purchase_sum=("purchase_cnt", "sum"),
            view_sum=("view_cnt", "sum"),
        )
        .reindex(cat_uniques)
        .fillna(0)
    )

    raw_prices = cat_stats["median_price"].values
    log_prices = np.log1p(raw_prices)
    skew_before = float(skew(raw_prices))
    skew_after = float(skew(log_prices))

    denom = np.maximum(cat_stats["view_sum"].values, 1.0)
    behav_feats = np.column_stack(
        [
            log_prices,
            cat_stats["cart_sum"].values / denom,
            cat_stats["purchase_sum"].values / denom,
        ]
    )
    behav_scaled = StandardScaler().fit_transform(behav_feats)
    return cat_stats, behav_scaled, skew_before, skew_after


def cluster_categories_for_cutoff(
    df_multi_sess: pd.DataFrame,
    sess_sizes: pd.Series,
    max_cat_cutoff: int,
    cat_uniques: np.ndarray,
    cat_to_idx: dict,
    behav_scaled: np.ndarray,
    n_clusters: int = 36,
) -> np.ndarray:
    """Dựng ma trận đồng xuất hiện Cosine, chiếu TruncatedSVD 16 chiều và gom cụm Ward."""
    valid_sessions = sess_sizes[sess_sizes <= max_cat_cutoff].index
    df_sub = df_multi_sess[df_multi_sess["user_session"].isin(valid_sessions)]

    sess_codes, _ = pd.factorize(df_sub["user_session"])
    cat_codes = df_sub["category_id"].map(cat_to_idx).values

    mat = csr_matrix(
        (np.ones(len(sess_codes), dtype=np.float32), (sess_codes, cat_codes)),
        shape=(sess_codes.max() + 1, len(cat_uniques)),
    )
    cooc = (mat.T @ mat).tocsr()
    diag = np.sqrt(np.maximum(cooc.diagonal(), 1.0))

    cooc_coo = cooc.tocoo()
    norm_vals = cooc_coo.data / (diag[cooc_coo.row] * diag[cooc_coo.col])
    cooc_norm = csr_matrix((norm_vals, (cooc_coo.row, cooc_coo.col)), shape=cooc.shape)

    n_svd = min(16, len(cat_uniques) - 1)
    svd = TruncatedSVD(n_components=n_svd, random_state=RANDOM_SEED)
    cooc_emb = svd.fit_transform(cooc_norm)
    cooc_scaled = StandardScaler().fit_transform(cooc_emb)

    joint_features = np.hstack([0.70 * cooc_scaled, 0.30 * behav_scaled])

    actual_clusters = min(n_clusters, len(cat_uniques))
    clustering = AgglomerativeClustering(n_clusters=actual_clusters, linkage="ward")
    return clustering.fit_predict(joint_features)


def allocate_clusters_calibrated(
    cat_stats_with_cluster: pd.DataFrame, df_hasaki: pd.DataFrame
) -> dict:
    """Phân bổ nguyên khối từng cụm category_id vào 6 siêu nhóm Hasaki (Calibrated Mapping)."""
    target_counts = df_hasaki["macro_group"].value_counts()
    target_props = (target_counts / target_counts.sum()).to_dict()
    ordered_groups = list(target_counts.index)

    cluster_summary = (
        cat_stats_with_cluster.groupby("cat_cluster")
        .agg(
            cluster_events=("total_events", "sum"),
            cluster_items=("n_items", "sum"),
            cluster_price=("median_price", "median"),
        )
        .reset_index()
        .sort_values("cluster_events", ascending=False)
    )

    total_src_events = cluster_summary["cluster_events"].sum()
    target_event_quota = {g: target_props[g] * total_src_events for g in ordered_groups}
    current_event_load = {g: 0.0 for g in ordered_groups}

    group_price_rank = (
        df_hasaki.groupby("macro_group")["price"].median().rank(pct=True).to_dict()
    )
    cluster_summary["price_rank"] = cluster_summary["cluster_price"].rank(pct=True)

    cluster_to_group = {}
    for _, row in cluster_summary.iterrows():
        c_id = int(row["cat_cluster"])
        c_ev = float(row["cluster_events"])
        c_pr = float(row["price_rank"])

        best_group = None
        best_score = -1e18
        for g in ordered_groups:
            remaining_ratio = (target_event_quota[g] - current_event_load[g]) / max(
                target_event_quota[g], 1.0
            )
            price_compat = 1.0 - abs(c_pr - group_price_rank[g])
            score = 0.85 * remaining_ratio + 0.15 * price_compat
            if score > best_score:
                best_score = score
                best_group = g

        cluster_to_group[c_id] = best_group
        current_event_load[best_group] += c_ev

    temp_df = cat_stats_with_cluster.copy()
    temp_df["macro_group"] = temp_df["cat_cluster"].map(cluster_to_group)
    return dict(zip(temp_df.index, temp_df["macro_group"]))


def run_sensitivity_and_select_threshold(
    event_path: str,
    df_src_items: pd.DataFrame,
    df_hasaki: pd.DataFrame,
    n_clusters: int = 36,
) -> tuple:
    """Thực nghiệm kiểm chứng độ nhạy (Sensitivity Check) trên [P90, P95, P97.5, P99, P100]."""
    print("[1/4] Đang phân tích phân phối phiên & chạy kiểm chứng độ nhạy (Sensitivity Check)...")
    df_sess_cat = pd.read_parquet(event_path, columns=["user_session", "category_id"]).drop_duplicates()
    df_sess_cat["category_id"] = df_sess_cat["category_id"].astype(str)

    cat_uniques = np.sort(df_src_items["category_id"].astype(str).unique())
    cat_to_idx = {c: i for i, c in enumerate(cat_uniques)}
    df_sess_cat = df_sess_cat[df_sess_cat["category_id"].isin(cat_to_idx)]

    all_sess_sizes = df_sess_cat["user_session"].value_counts()
    total_all_sessions = len(all_sess_sizes)
    single_cat_sessions = int((all_sess_sizes == 1).sum())

    multi_sess_sizes = all_sess_sizes[all_sess_sizes >= 2]
    df_multi_sess = df_sess_cat[df_sess_cat["user_session"].isin(multi_sess_sizes.index)]

    total_multi_sessions = len(multi_sess_sizes)
    sess_pair_counts = (multi_sess_sizes * (multi_sess_sizes - 1)) // 2
    total_all_pairs = int(sess_pair_counts.sum())

    dist_stats = {
        "total_all_sessions": total_all_sessions,
        "single_cat_sessions": single_cat_sessions,
        "total_multi_sessions": total_multi_sessions,
        "total_all_pairs": total_all_pairs,
        "min": int(multi_sess_sizes.min()),
        "p50": float(multi_sess_sizes.quantile(0.50)),
        "p75": float(multi_sess_sizes.quantile(0.75)),
        "p90": float(multi_sess_sizes.quantile(0.90)),
        "p95": float(multi_sess_sizes.quantile(0.95)),
        "p975": float(multi_sess_sizes.quantile(0.975)),
        "p99": float(multi_sess_sizes.quantile(0.99)),
        "max": int(multi_sess_sizes.max()),
    }

    cat_stats_base, behav_scaled, skew_before, skew_after = build_base_category_profiles(
        df_src_items, cat_uniques
    )
    dist_stats["price_skew_before_log1p"] = skew_before
    dist_stats["price_skew_after_log1p"] = skew_after

    groups_order = df_hasaki["macro_group"].value_counts().index.tolist()
    p_macro = df_hasaki["macro_group"].value_counts().reindex(groups_order).values

    candidates = [
        ("P90", 0.90),
        ("P95", 0.95),
        ("P97.5", 0.975),
        ("P99", 0.99),
        ("P100 (No-Cap)", 1.00),
    ]

    cluster_results = {}
    for label, q in candidates:
        cutoff = int(np.ceil(multi_sess_sizes.quantile(q)))
        labels_q = cluster_categories_for_cutoff(
            df_multi_sess=df_multi_sess,
            sess_sizes=multi_sess_sizes,
            max_cat_cutoff=cutoff,
            cat_uniques=cat_uniques,
            cat_to_idx=cat_to_idx,
            behav_scaled=behav_scaled,
            n_clusters=n_clusters,
        )
        cluster_results[label] = (q, cutoff, labels_q)

    baseline_labels = cluster_results["P95"][2]

    sensitivity_rows = []
    for label, (q, cutoff, labels_q) in cluster_results.items():
        kept_mask = multi_sess_sizes <= cutoff
        kept_sessions = int(kept_mask.sum())
        kept_pairs = int(sess_pair_counts[kept_mask].sum())

        sess_retention_pct = kept_sessions / total_multi_sessions * 100.0
        pair_retention_pct = kept_pairs / total_all_pairs * 100.0
        tail_noise_pairs_removed_pct = 100.0 - pair_retention_pct

        ari_vs_p95 = float(adjusted_rand_score(baseline_labels, labels_q))
        nmi_vs_p95 = float(normalized_mutual_info_score(baseline_labels, labels_q))

        temp_cat = cat_stats_base.copy()
        temp_cat["cat_cluster"] = labels_q
        cat_to_macro_q = allocate_clusters_calibrated(temp_cat, df_hasaki)
        mapped_groups = df_src_items["category_id"].map(cat_to_macro_q)
        q_macro = (
            df_src_items.groupby(mapped_groups)["total_events"]
            .sum()
            .reindex(groups_order)
            .fillna(0)
            .values
        )
        ckl_q = compute_kl_divergence(p_macro, q_macro, alpha=0.01)

        sensitivity_rows.append(
            {
                "threshold_name": label,
                "quantile": q,
                "max_categories_cutoff": cutoff,
                "kept_multi_sessions": kept_sessions,
                "session_retention_pct": round(sess_retention_pct, 2),
                "kept_cooc_pairs": kept_pairs,
                "pair_retention_pct": round(pair_retention_pct, 2),
                "noise_pairs_removed_pct": round(tail_noise_pairs_removed_pct, 2),
                "ari_vs_p95": round(ari_vs_p95, 4),
                "nmi_vs_p95": round(nmi_vs_p95, 4),
                "c_kl_divergence": round(ckl_q, 6),
            }
        )

    df_sens = pd.DataFrame(sensitivity_rows)
    df_sens.to_csv(SENSITIVITY_CSV_PATH, index=False, encoding="utf-8-sig")

    valid_candidates = df_sens[(df_sens["quantile"] < 1.0) & (df_sens["nmi_vs_p95"] >= 0.85)]
    if len(valid_candidates) > 0:
        best_row = valid_candidates.sort_values("session_retention_pct", ascending=False).iloc[0]
    else:
        best_row = df_sens[df_sens["threshold_name"] == "P99"].iloc[0]

    selected_label = best_row["threshold_name"]
    selected_labels_arr = cluster_results[selected_label][2]

    cat_stats_final = cat_stats_base.copy()
    cat_stats_final["cat_cluster"] = selected_labels_arr
    cat_to_macro_final = allocate_clusters_calibrated(cat_stats_final, df_hasaki)

    return cat_to_macro_final, df_sens, dist_stats, best_row.to_dict()


def run_3tier_domain_mapping(
    hasaki_path: str = HASAKI_CLEAN_CSV,
    event_path: str = CLEAN_EVENTS_PARQUET,
    ui_path: str = UI_MATRIX_PARQUET,
) -> None:
    t0 = time.time()
    if not os.path.isfile(hasaki_path):
        raise FileNotFoundError(f"Không tìm thấy tệp Hasaki sạch: '{hasaki_path}'")
    if not os.path.isfile(event_path):
        raise FileNotFoundError(f"Không tìm thấy tệp sự kiện sạch: '{event_path}'")
    if not os.path.isfile(ui_path):
        raise FileNotFoundError(f"Không tìm thấy tệp ma trận User-Item: '{ui_path}'")

    print("=" * 88)
    print("THỰC THI ÁNH XẠ KHÔNG GIAN SẢN PHẨM 3 TẦNG (COSMETICS SHOP -> HASAKI)")
    print("=" * 88)
    print(f"  - Tệp Hasaki đầu vào    : {hasaki_path}")
    print(f"  - Tệp Events đầu vào    : {event_path}")
    print(f"  - Tệp User-Item đầu vào : {ui_path}")
    print(f"  - Thư mục xuất kết quả  : {DOMAIN_MAPPING_DIR}")
    print("-" * 88)

    df_hasaki = prepare_hasaki_catalog(hasaki_path)

    print("[0/4] Đang đọc thống kê sản phẩm nguồn từ user_item_implicit_5core.parquet...")
    df_ui = pd.read_parquet(ui_path)
    df_ui["category_id"] = df_ui["category_id"].astype(str)

    df_src_items = (
        df_ui.groupby("product_id", as_index=False)
        .agg(
            category_id=("category_id", "first"),
            src_brand=("brand", "first"),
            price=("price", "median"),
            view_cnt=("view_cnt", "sum"),
            cart_cnt=("cart_cnt", "sum"),
            remove_cnt=("remove_cnt", "sum"),
            purchase_cnt=("purchase_cnt", "sum"),
            raw_implicit_score=("implicit_score", "sum"),
        )
    )
    df_src_items["total_events"] = (
        df_src_items["view_cnt"]
        + df_src_items["cart_cnt"]
        + df_src_items["remove_cnt"]
        + df_src_items["purchase_cnt"]
    )
    df_src_items["pos_implicit_score"] = np.maximum(df_src_items["raw_implicit_score"], 0.0)

    df_src_items["src_pop_score"] = (
        0.65 * df_src_items["pos_implicit_score"].rank(pct=True, method="average")
        + 0.25 * df_src_items["purchase_cnt"].rank(pct=True, method="average")
        + 0.10 * df_src_items["total_events"].rank(pct=True, method="average")
    )

    cat_to_macro, df_sens, dist_stats, best_thresh = run_sensitivity_and_select_threshold(
        event_path, df_src_items, df_hasaki, n_clusters=36
    )
    df_src_items["macro_group"] = df_src_items["category_id"].map(cat_to_macro)

    print(
        f"[2/4] Đã chốt ngưỡng tối ưu {best_thresh['threshold_name']} "
        f"(<= {int(best_thresh['max_categories_cutoff'])} danh mục/phiên). "
        "Đang chạy Tầng 2 & Tầng 3..."
    )
    df_src_items["price_pct"] = df_src_items.groupby("macro_group")["price"].rank(
        pct=True, method="first"
    )
    df_src_items["price_tier"] = pd.cut(
        df_src_items["price_pct"],
        bins=[0.0, 1.0 / 3.0, 2.0 / 3.0, 1.000001],
        labels=["Bình dân", "Trung cấp", "Cao cấp"],
        include_lowest=True,
    ).astype(str)

    mapping_records = []
    for (mg, pt), src_grp in df_src_items.groupby(["macro_group", "price_tier"]):
        dst_grp = df_hasaki[
            (df_hasaki["macro_group"] == mg) & (df_hasaki["price_tier"] == pt)
        ].sort_values(["hasaki_pop_score", "sold_count", "product_id"], ascending=[False, False, True])

        src_sorted = src_grp.sort_values(
            ["src_pop_score", "total_events", "product_id"], ascending=[False, False, True]
        ).reset_index(drop=True)

        n_src = len(src_sorted)
        n_dst = len(dst_grp)

        dst_indices = np.floor((np.arange(n_src) / float(n_src)) * n_dst).astype(int)
        dst_indices = np.clip(dst_indices, 0, n_dst - 1)

        matched_dst = dst_grp.iloc[dst_indices].reset_index(drop=True)

        chunk_map = pd.DataFrame(
            {
                "cosmetics_product_id": src_sorted["product_id"].values,
                "cosmetics_category_id": src_sorted["category_id"].values,
                "cosmetics_price_usd": src_sorted["price"].values,
                "src_total_events": src_sorted["total_events"].values,
                "src_pop_score": src_sorted["src_pop_score"].values,
                "hasaki_product_id": matched_dst["product_id"].values,
                "hasaki_product_name": matched_dst["product_name"].values,
                "hasaki_brand": matched_dst["brand"].values,
                "category_lvl1": matched_dst["category_lvl1"].values,
                "category_lvl2": matched_dst["category_lvl2"].values,
                "macro_group": mg,
                "price_tier": pt,
                "hasaki_price_vnd": matched_dst["price"].values,
                "hasaki_sold_count": matched_dst["sold_count"].values,
                "hasaki_pop_score": matched_dst["hasaki_pop_score"].values,
            }
        )
        mapping_records.append(chunk_map)

    df_map = pd.concat(mapping_records, ignore_index=True)
    df_map.to_parquet(MAPPING_TABLE_PATH, index=False)

    prod_id_dict = dict(zip(df_map["cosmetics_product_id"], df_map["hasaki_product_id"]))

    print("[3/4] Đang tái tổng hợp ma trận User-Item và chuyển đổi nhật ký sự kiện...")
    df_ui["hasaki_product_id"] = df_ui["product_id"].map(prod_id_dict)
    df_ui_mapped = (
        df_ui.groupby(["user_id", "hasaki_product_id"], as_index=False)
        .agg(
            view_cnt=("view_cnt", "sum"),
            cart_cnt=("cart_cnt", "sum"),
            remove_cnt=("remove_cnt", "sum"),
            purchase_cnt=("purchase_cnt", "sum"),
            implicit_score=("implicit_score", "sum"),
            last_event_time=("last_event_time", "max"),
        )
    )
    hasaki_meta = df_hasaki[
        ["product_id", "brand", "category_lvl1", "category_lvl2", "macro_group", "price_tier", "price"]
    ].rename(columns={"product_id": "hasaki_product_id", "price": "hasaki_price_vnd"})
    df_ui_mapped = df_ui_mapped.merge(hasaki_meta, on="hasaki_product_id", how="left")
    df_ui_mapped.to_parquet(MAPPED_UI_PATH, index=False)

    df_events = pd.read_parquet(event_path)
    df_events["hasaki_product_id"] = df_events["product_id"].map(prod_id_dict)
    df_events = df_events.merge(hasaki_meta, on="hasaki_product_id", how="left")
    df_events.to_parquet(MAPPED_EVENT_PATH, index=False)

    print("[4/4] Đang xuất báo cáo kiểm chứng độ nhạy & hậu kiểm chất lượng ánh xạ...")
    mapped_unique_items = df_ui_mapped["hasaki_product_id"].nunique()
    coverage_pct = mapped_unique_items / len(df_hasaki) * 100.0

    groups_order = df_hasaki["macro_group"].value_counts().index.tolist()
    p_macro = df_hasaki["macro_group"].value_counts().reindex(groups_order).values
    q_macro = df_events["macro_group"].value_counts().reindex(groups_order).fillna(0).values
    ckl_macro = compute_kl_divergence(p_macro, q_macro, alpha=0.01)

    mapped_item_stats = (
        df_ui_mapped.groupby("hasaki_product_id", as_index=False)
        .agg(
            mapped_users=("user_id", "count"),
            mapped_implicit_sum=("implicit_score", "sum"),
            mapped_purchases=("purchase_cnt", "sum"),
        )
    )
    eval_pop = df_hasaki.merge(
        mapped_item_stats, left_on="product_id", right_on="hasaki_product_id", how="left"
    ).fillna(0)
    rho_pop, pval_pop = spearmanr(eval_pop["hasaki_pop_score"], eval_pop["mapped_implicit_sum"])
    rho_sold, pval_sold = spearmanr(eval_pop["sold_count"], eval_pop["mapped_purchases"])

    n_users = df_ui_mapped["user_id"].nunique()
    n_items = mapped_unique_items
    n_pairs = len(df_ui_mapped)
    new_sparsity = (1.0 - n_pairs / (n_users * n_items)) * 100.0

    elapsed = time.time() - t0
    report_lines = [
        "=" * 88,
        "BÁO CÁO KIỂM CHỨNG ĐỘ NHẠY & HẬU KIỂM ÁNH XẠ SẢN PHẨM 3 TẦNG (COSMETICS -> HASAKI)",
        "=" * 88,
        f"Thời gian thực thi                         : {elapsed:.2f} giây",
        "",
        "[PHẦN 1] THỐNG KÊ TIỀN XỬ LÝ PHÂN PHỐI & KIỂM CHỨNG ĐỘ NHẠY (SENSITIVITY CHECK)",
        f"  - Tổng phiên duy nhất (5-core)           : {dist_stats['total_all_sessions']:,} phiên",
        f"    + Phiên 1 danh mục (loại vì 0 cặp)     : {dist_stats['single_cat_sessions']:,} phiên",
        f"    + Phiên đa danh mục (>= 2 danh mục)    : {dist_stats['total_multi_sessions']:,} phiên (tổng {dist_stats['total_all_pairs']:,} cặp đồng xuất hiện)",
        f"  - Phân vị số danh mục/phiên (>= 2)       : Min={dist_stats['min']}, P50={dist_stats['p50']:.0f}, P75={dist_stats['p75']:.0f}, P90={dist_stats['p90']:.0f}, P95={dist_stats['p95']:.0f}, P97.5={dist_stats['p975']:.0f}, P99={dist_stats['p99']:.0f}, Max={dist_stats['max']}",
        f"  - Độ lệch giá (Skewness) trước/sau log1p : {dist_stats['price_skew_before_log1p']:.4f} -> {dist_stats['price_skew_after_log1p']:.4f}",
        f"  - Ngưỡng cắt đuôi được chọn tự động      : {best_thresh['threshold_name']} (<= {int(best_thresh['max_categories_cutoff'])} danh mục/phiên)",
        "-" * 88,
        "BẢNG SO SÁNH ĐỘ NHẠY CÁC NGƯỠNG CẮT ĐUÔI TRÊN (LƯU TẠI sensitivity_check_thresholds.csv):",
        df_sens.to_string(index=False),
        "",
        "[PHẦN 2] KẾT QUẢ HẬU KIỂM ÁNH XẠ KHÔNG GIAN SẢN PHẨM 3 TẦNG",
        f"  - Số sản phẩm nguồn -> đích              : {len(df_src_items):,} -> {len(df_hasaki):,} sản phẩm",
        f"  - Độ phủ danh mục đích (Coverage)        : {mapped_unique_items:,}/{len(df_hasaki):,} ({coverage_pct:.2f}%)",
        f"  - Độ lệch phân phối C_KL (Steck '18)     : {ckl_macro:.6f} (Càng gần 0 càng bảo toàn phân phối)",
        f"  - Tương quan hạng Spearman (Pop)         : rho = {rho_pop:.4f} (p-value = {pval_pop:.2e})",
        f"  - Tương quan hạng Spearman (Sold)        : rho = {rho_sold:.4f} (p-value = {pval_sold:.2e})",
        f"  - Tổng dòng hành vi sau ánh xạ           : {len(df_events):,} dòng -> '{MAPPED_EVENT_PATH}'",
        f"  - Số cặp User-Item sau tái tổng hợp      : {n_pairs:,} cặp (gộp từ {len(df_ui):,} cặp gốc)",
        f"  - Kích thước ma trận mới                 : {n_users:,} users x {n_items:,} Hasaki items",
        f"  - Độ thưa ma trận sau ánh xạ             : {new_sparsity:.4f}% (Giảm mạnh từ 99.9544%)",
        "-" * 88,
        "SO SÁNH TỶ TRỌNG NGÀNH HÀNG GỐC (HASAKI) VS. SAU ÁNH XẠ (EVENTS):",
    ]
    p_norm = p_macro / p_macro.sum() * 100
    q_norm = q_macro / q_macro.sum() * 100
    for g_name, p_val, q_val in zip(groups_order, p_norm, q_norm):
        report_lines.append(
            f"  - {g_name:<30}: Hasaki = {p_val:5.2f}% | Sau ánh xạ = {q_val:5.2f}% (Chênh lệch: {q_val - p_val:+5.2f}%)"
        )
    report_lines.append("=" * 88)

    report_text = "\n".join(report_lines)
    print("\n" + report_text)
    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        f.write(report_text + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ánh xạ không gian sản phẩm 3 tầng (Cosmetics Shop -> Hasaki).")
    parser.add_argument("--hasaki-path", default=HASAKI_CLEAN_CSV, help="Đường dẫn tới tệp hasaki_clean.csv.")
    parser.add_argument("--event-path", default=CLEAN_EVENTS_PARQUET, help="Đường dẫn tới event_clean_5core.parquet.")
    parser.add_argument("--ui-path", default=UI_MATRIX_PARQUET, help="Đường dẫn tới user_item_implicit_5core.parquet.")
    args = parser.parse_args()

    run_3tier_domain_mapping(
        hasaki_path=args.hasaki_path,
        event_path=args.event_path,
        ui_path=args.ui_path,
    )