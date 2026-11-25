import json
import math
import time
from pathlib import Path
import numpy as np
import pandas as pd

# CẤU HÌNH KHẢO SÁT CỠ MẪU TỐI ƯU & TRÍCH XUẤT DỮ LIỆU PHÂN TẦNG (GIAI ĐOẠN 2)

try:
    BASE_DIR = Path(__file__).resolve().parent
except NameError:
    BASE_DIR = Path.cwd()

SRC_DIR = BASE_DIR / "output" / "recommendation_model" / "01_prepare"
DST_DIR = BASE_DIR / "output" / "recommendation_model" / "02_sample"
DST_DIR.mkdir(parents=True, exist_ok=True)

CANDIDATE_SIZES = [15000, 30000, 45000, 60000, 80000, 100000]
FALLBACK_SAMPLE_SIZE = 60000
SEED = 42

# 4 ngưỡng tiêu chuẩn để chọn cỡ mẫu phù hợp
MIN_ITEM_COV_PCT = 99.5       # Phủ tối thiểu 99.5% danh mục 1,600 sản phẩm
MIN_LEARNABLE_PCT = 95.0      # Tối thiểu 95.0% sản phẩm xuất hiện >= 5 lần để học Embedding
MAX_POP_KL_DIV = 0.005        # Độ lệch phân phối độ phổ biến (KL-Divergence) so với gốc < 0.005
MAX_GLOBAL_MOE_PCT = 1.0      # Sai số biên 95% (Cochran) trên tập kiểm chứng phụ 02/2020 < 1.0%


def stratified_sample_indices(train_seq_len, n_sample, rng):
    """Lấy mẫu phân tầng theo 6 nhóm độ dài chuỗi hành vi để giữ nguyên cấu trúc hành vi."""
    n_orig = len(train_seq_len)
    bins = np.digitize(train_seq_len, bins=[2, 4, 8, 15, 30])
    chosen_list = []
    for b in np.unique(bins):
        bin_idx = np.where(bins == b)[0]
        quota = max(1, int(round(len(bin_idx) * (n_sample / n_orig))))
        quota = min(quota, len(bin_idx))
        chosen_list.append(rng.choice(bin_idx, size=quota, replace=False))

    idx = np.sort(np.concatenate(chosen_list))
    if len(idx) > n_sample:
        drop = rng.choice(len(idx), size=len(idx) - n_sample, replace=False)
        mask = np.ones(len(idx), dtype=bool)
        mask[drop] = False
        idx = idx[mask]
    elif len(idx) < n_sample:
        rem = np.setdiff1d(np.arange(n_orig), idx, assume_unique=True)
        idx = np.sort(np.concatenate([idx, rng.choice(rem, size=n_sample - len(idx), replace=False)]))
    return idx


def main():
    t0 = time.time()
    print(f"[{time.strftime('%H:%M:%S')}] Đang nạp dữ liệu gốc từ {SRC_DIR}...")
    with open(SRC_DIR / "phase2_metadata.json", "r", encoding="utf-8") as f:
        meta = json.load(f)

    n_users_orig = meta["n_users"]
    n_items = meta["n_items"]

    seq = np.load(SRC_DIR / "phase2_sequences.npz")
    feat = np.load(SRC_DIR / "hasaki_item_features.npz")

    train_seq = seq["train_seq"]
    train_seq_weights = seq["train_seq_weights"]
    train_seq_len = seq["train_seq_len"]
    val_seq = seq["val_seq"]
    val_target = seq["val_target"]
    test_target = seq["test_target"]
    global_users_orig = seq["global_split_users"]
    global_targets_orig = seq["global_split_targets"]

    # Phân phối độ phổ biến chuẩn trên toàn bộ tập gốc (380,068 users)
    orig_items = train_seq[train_seq > 0]
    orig_counts = np.bincount(orig_items, minlength=n_items + 1)[1:].astype(np.float64)
    p_orig = (orig_counts + 1e-8) / (orig_counts.sum() + 1e-8 * n_items)

    is_global_user = np.zeros(n_users_orig, dtype=bool)
    is_global_user[global_users_orig] = True


    # BƯỚC 1: KHẢO SÁT ĐƯỜNG CONG BÃO HÒA ĐỂ CHỌN CỠ MẪU TỐI ƯU

    print("\n" + "=" * 114)
    print(f"BƯỚC 1: KHẢO SÁT ĐỊNH LƯỢNG CỠ MẪU TỐI ƯU (TẬP GỐC: {n_users_orig:,} USERS | DANH MỤC: {n_items:,} ITEMS)")
    print("=" * 114)
    header = (
        f"{'Cỡ mẫu (N)':>11} | {'Tỷ lệ':>6} | {'Phủ SP (%)':>10} | {'SP>=5 lần':>10} | "
        f"{'KL_Div gốc':>10} | {'Users 02/20':>11} | {'Sai số 95%':>10} | {'RAM Eval':>9}"
    )
    print(header)
    print("-" * 114)

    survey_records = []
    chosen_n = None
    chosen_idx = None
    chosen_stats = None

    for n_cand in CANDIDATE_SIZES:
        if n_cand >= n_users_orig:
            continue
        rng = np.random.default_rng(SEED)
        idx = stratified_sample_indices(train_seq_len, n_cand, rng)

        sub_seq = train_seq[idx]
        sub_items = sub_seq[sub_seq > 0]
        sub_counts = np.bincount(sub_items, minlength=n_items + 1)[1:].astype(np.float64)

        cov_pct = float((sub_counts > 0).mean() * 100.0)
        learnable_pct = float((sub_counts >= 5).mean() * 100.0)

        p_sub = (sub_counts + 1e-8) / (sub_counts.sum() + 1e-8 * n_items)
        kl_div = float(np.sum(p_orig * np.log(p_orig / p_sub)))

        n_glob_sub = int(is_global_user[idx].sum())
        moe_global_pct = float(1.96 * math.sqrt(0.15 * 0.85 / max(n_glob_sub, 1)) * 100.0)
        eval_ram_mb = float((n_cand * (n_items + 1) * 4) / (1024 ** 2))

        passed = (
            cov_pct >= MIN_ITEM_COV_PCT
            and learnable_pct >= MIN_LEARNABLE_PCT
            and kl_div <= MAX_POP_KL_DIV
            and moe_global_pct <= MAX_GLOBAL_MOE_PCT
        )
        is_selected = passed and (chosen_n is None)
        if is_selected:
            chosen_n = n_cand
            chosen_idx = idx
            chosen_stats = {
                "item_coverage_pct": round(cov_pct, 2),
                "learnable_items_ge5_pct": round(learnable_pct, 2),
                "kl_divergence_vs_full": round(kl_div, 6),
                "cochran_moe_95_global_pct": round(moe_global_pct, 3),
                "eval_matrix_ram_mb": round(eval_ram_mb, 1),
            }

        mark = " <-- TỰ ĐỘNG CHỌN" if is_selected else ""
        print(
            f"{n_cand:11,d} | {n_cand/n_users_orig*100:5.1f}% | {cov_pct:9.2f}% | {learnable_pct:9.2f}% | "
            f"{kl_div:10.5f} | {n_glob_sub:11,d} | ±{moe_global_pct:8.2f}% | {eval_ram_mb:6.0f} MB{mark}"
        )

        survey_records.append({
            "Sample_Users_N": n_cand,
            "Ratio_Pct": round(n_cand / n_users_orig * 100.0, 2),
            "Item_Coverage_Pct": round(cov_pct, 2),
            "Learnable_Items_GE5_Pct": round(learnable_pct, 2),
            "KL_Div_vs_Original": round(kl_div, 6),
            "Global_Split_Users": n_glob_sub,
            "Cochran_MoE_95_Pct": round(moe_global_pct, 3),
            "Eval_Matrix_RAM_MB": round(eval_ram_mb, 1),
            "Selected": is_selected,
        })

    if chosen_n is None:
        chosen_n = min(FALLBACK_SAMPLE_SIZE, n_users_orig)
        rng = np.random.default_rng(SEED)
        chosen_idx = stratified_sample_indices(train_seq_len, chosen_n, rng)
        chosen_stats = {"note": "Fallback sample size used"}

    # Lưu bảng khảo sát định lượng ra CSV để đưa trực tiếp vào báo cáo
    survey_csv = DST_DIR / "sampling_saturation_survey.csv"
    pd.DataFrame(survey_records).to_csv(survey_csv, index=False, encoding="utf-8-sig")


    # BƯỚC 2: TRÍCH XUẤT & XUẤT BỘ DỮ LIỆU RÚT GỌN THEO CỠ MẪU ĐÃ CHỌN

    print("\n" + "=" * 114)
    print(f"BƯỚC 2: TRÍCH XUẤT & XUẤT BỘ DỮ LIỆU RÚT GỌN (N = {chosen_n:,} USERS)")
    print("=" * 114)

    s_train_seq = train_seq[chosen_idx]
    s_train_weights = train_seq_weights[chosen_idx]
    s_train_len = train_seq_len[chosen_idx]
    s_val_seq = val_seq[chosen_idx]
    s_val_target = val_target[chosen_idx]
    s_test_target = test_target[chosen_idx]

    # Ánh xạ lại tập kiểm chứng phụ mốc 15/02/2020 sang chỉ số mới [0 .. chosen_n - 1]
    old_to_new = np.full(n_users_orig, -1, dtype=np.int32)
    old_to_new[chosen_idx] = np.arange(len(chosen_idx), dtype=np.int32)
    mapped_g_users = old_to_new[global_users_orig]
    valid_g_mask = mapped_g_users >= 0
    s_global_users = mapped_g_users[valid_g_mask]
    s_global_targets = global_targets_orig[valid_g_mask]

    # Tính lại phân phối độ phổ biến trên chính tập Train đã lấy mẫu (tránh rò rỉ dữ liệu)
    valid_train_items = s_train_seq[s_train_seq > 0]
    counts = np.bincount(valid_train_items, minlength=n_items + 1).astype(np.float64)
    counts[0] = 0.0
    smoothed = counts[1:] + 1e-3
    s_train_item_pop = np.zeros(n_items + 1, dtype=np.float32)
    s_train_item_pop[1:] = (smoothed / smoothed.sum()).astype(np.float32)

    np.savez_compressed(
        DST_DIR / "sampled_sequences.npz",
        sampled_orig_user_idx=chosen_idx.astype(np.int32),
        train_seq=s_train_seq,
        train_seq_weights=s_train_weights,
        train_seq_len=s_train_len,
        val_seq=s_val_seq,
        val_target=s_val_target,
        test_target=s_test_target,
        global_split_users=s_global_users,
        global_split_targets=s_global_targets,
    )

    feat_dict = {k: feat[k] for k in feat.files}
    feat_dict["train_item_pop"] = s_train_item_pop
    np.savez_compressed(DST_DIR / "hasaki_item_features.npz", **feat_dict)

    sampled_meta = dict(meta)
    sampled_meta["n_users_original"] = n_users_orig
    sampled_meta["n_users"] = int(len(chosen_idx))
    sampled_meta["sampling_seed"] = SEED
    sampled_meta["global_feb2020_returning_users"] = int(len(s_global_users))
    sampled_meta["sampling_justification"] = chosen_stats

    with open(DST_DIR / "sampled_metadata.json", "w", encoding="utf-8") as f:
        json.dump(sampled_meta, f, ensure_ascii=False, indent=2)

    print(f"[✓] HOÀN TẤT TRONG {time.time() - t0:.2f} GIÂY! Đã xuất đầy đủ các tệp vào: {DST_DIR}")
    print(f"  1. sampling_saturation_survey.csv : Bảng số liệu chứng minh chọn N = {chosen_n:,} users")
    print(f"  2. sampled_sequences.npz          : Dữ liệu chuỗi Train/Val/Test của {chosen_n:,} users")
    print(f"  3. hasaki_item_features.npz       : Đặc trưng 1,600 sản phẩm & độ phổ biến tập mẫu")
    print(f"  4. sampled_metadata.json          : Siêu dữ liệu kèm 4 chỉ số kiểm định thống kê")


if __name__ == "__main__":
    main()