import os
import gc
import json
import time
import math
import shutil
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

# CẤU HÌNH THƯ MỤC CHUẨN HÓA (output/recommendation_model/...) & SIÊU THAM SỐ

try:
    BASE_DIR = Path(__file__).resolve().parent
except NameError:
    BASE_DIR = Path.cwd()

PIPELINE_DIR = BASE_DIR / "output" / "recommendation_model"
PREPARE_DIR  = PIPELINE_DIR / "01_prepare"
SAMPLE_DIR   = PIPELINE_DIR / "02_sample"
TRAIN_DIR    = PIPELINE_DIR / "03_train"
TUNE_DIR     = PIPELINE_DIR / "04_tune"
VISUAL_DIR   = PIPELINE_DIR / "05_visual"

for d in (PREPARE_DIR, SAMPLE_DIR, TRAIN_DIR, TUNE_DIR, VISUAL_DIR):
    d.mkdir(parents=True, exist_ok=True)

FEAT_PATH = SAMPLE_DIR / "hasaki_item_features.npz"
SEQ_PATH  = SAMPLE_DIR / "sampled_sequences.npz"
META_PATH = SAMPLE_DIR / "sampled_metadata.json"

CKPT_LATEST  = TRAIN_DIR / "checkpoint_latest.pt"
CKPT_BEST    = TRAIN_DIR / "best_hybrid_cdr.pt"
PARTIAL_JSON = TRAIN_DIR / "partial_results.json"

# Siêu tham số kiến trúc & huấn luyện tối ưu cho máy cá nhân
SEED = 42
EMBED_DIM = 64
NUM_HEADS = 2
NUM_BLOCKS = 2
DROPOUT = 0.2

BATCH_SIZE_SEQ = 512
EVAL_BATCH_SIZE = 2048
VAL_SUBSET_SIZE = 10000  # Chấm nhanh trên 10,000 users mỗi epoch để giảm tải CPU/RAM

EPOCHS = 10
LR = 2e-3
WEIGHT_DECAY = 1e-5
PATIENCE = 3
RESUME_FROM_CHECKPOINT = False

# Siêu tham số tầng hậu kiểm Calibration (18 ô Ngành hàng x Giá) & Khử thiên lệch độ phổ biến
CALIB_POOL_M = 100
CALIB_LAMBDA = 0.35
CALIB_BETA = 0.25
POP_PENALTY_GAMMA = 0.08
KL_ALPHA = 0.01


def set_seed(seed=SEED):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def print_step(msg):
    print(f"\n[{time.strftime('%H:%M:%S')}] {msg}")


def migrate_legacy_artifacts_if_needed():
    """Tự động đồng bộ dữ liệu từ thư mục cũ sang output/recommendation_model/ nếu cần."""
    legacy_sample_dirs = (
        BASE_DIR / "output" / "phase2_sampled",
    )
    for legacy_sample in legacy_sample_dirs:
        if legacy_sample.exists():
            for fname in ("hasaki_item_features.npz", "sampled_sequences.npz", "sampled_metadata.json"):
                src = legacy_sample / fname
                dst = SAMPLE_DIR / fname
                if src.exists() and not dst.exists():
                    shutil.copy2(src, dst)
                    print(f"  -> Đã đồng bộ {fname} sang {SAMPLE_DIR}")

    legacy_prep_dirs = (
        BASE_DIR / "output" / "phase2_data",
    )
    for legacy_prep in legacy_prep_dirs:
        if legacy_prep.exists() and not any(PREPARE_DIR.iterdir()):
            for item in legacy_prep.iterdir():
                if item.is_file():
                    shutil.copy2(item, PREPARE_DIR / item.name)


def safe_l2_normalize(x, eps=1e-6):
    """Chuẩn hóa L2 an toàn với vector 0 (tránh NaN gradient ở các vị trí left-padding)."""
    norm = torch.sqrt(torch.sum(x * x, dim=-1, keepdim=True) + eps * eps)
    return x / norm


# PHƯƠNG PHÁP 1 (BASELINE GĐ 1): MULTI-FEATURE CROSS-DOMAIN PROFILE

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


def map_intent_weights_np(raw_weights):
    return np.where(
        raw_weights > 0,
        1.0 + 0.35 * np.log1p(np.maximum(raw_weights, 0.0)),
        0.15,
    ).astype(np.float32)


def score_phase1_multifeature_cdr(item_feature_matrix, b_seq, b_weights=None):
    B, L = b_seq.shape
    valid_mask = (b_seq > 0).astype(np.float32)
    recency_decay = np.geomspace(0.5, 1.5, num=L, dtype=np.float32)[None, :]

    if b_weights is not None:
        intent_w = map_intent_weights_np(b_weights)
        weights = valid_mask * intent_w * recency_decay
    else:
        weights = valid_mask * recency_decay

    user_profiles = np.einsum("bl,bld->bd", weights, item_feature_matrix[b_seq])
    user_profiles /= np.maximum(np.linalg.norm(user_profiles, axis=1, keepdims=True), 1e-8)

    scores = user_profiles @ item_feature_matrix.T
    scores[:, 0] = -1e9
    return scores


# BỘ DỮ LIỆU CHUỖI HÀNH VI CÓ TRỌNG SỐ Ý ĐỊNH

class IntentSequenceDataset(Dataset):
    def __init__(self, seq_matrix, weight_matrix):
        self.seq = torch.from_numpy(seq_matrix.astype(np.int64))
        self.weights = torch.from_numpy(map_intent_weights_np(weight_matrix))

    def __len__(self):
        return len(self.seq)

    def __getitem__(self, idx):
        s = self.seq[idx]
        w = self.weights[idx]
        return s[:-1], w[:-1], s[1:], w[1:]



# PHƯƠNG PHÁP 2A: ADAPTIVE GATED HYBRID NEURAL CDR

class CausalTransformerBlock(nn.Module):
    def __init__(self, embed_dim, num_heads, dropout):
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
            x_norm, x_norm, x_norm,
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
        n_items,
        max_seq_len,
        item_text_svd,
        item_cat_features,
        item_num_features,
        hasaki_multifeat_matrix,
        cat_vocab_sizes,
        cat_cols,
        embed_dim=64,
        num_heads=2,
        num_blocks=2,
        dropout=0.2,
    ):
        super().__init__()
        self.n_items = n_items
        self.max_seq_len = max_seq_len

        self.register_buffer("text_svd", torch.from_numpy(item_text_svd))
        self.register_buffer("cat_feats", torch.from_numpy(item_cat_features))
        self.register_buffer("num_feats", torch.from_numpy(item_num_features))
        self.register_buffer("V_content", torch.from_numpy(hasaki_multifeat_matrix))

        # 1. Tháp biểu diễn nội dung đa phương thức sản phẩm (Item Content Tower)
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

        # 2. Tháp mã hóa chuỗi hành vi tuần tự (Sequential Behavioral Tower)
        self.pos_emb = nn.Embedding(max_seq_len, embed_dim)
        self.emb_dropout = nn.Dropout(dropout)
        self.blocks = nn.ModuleList([
            CausalTransformerBlock(embed_dim, num_heads, dropout)
            for _ in range(num_blocks)
        ])
        self.final_norm = nn.LayerNorm(embed_dim)

        # 3. Cổng hợp nhất thích ứng theo ngữ cảnh (Context-Aware Adaptive Gate) & Hệ số nhiệt
        self.gate_net = nn.Sequential(
            nn.Linear(embed_dim + 1, 32),
            nn.GELU(),
            nn.Linear(32, 1),
        )
        nn.init.constant_(self.gate_net[-1].bias, -1.0)
        self.log_temp = nn.Parameter(torch.tensor(math.log(14.0)))

        self._init_weights()

    def _init_weights(self):
        nn.init.normal_(self.id_emb.weight, std=0.02)
        with torch.no_grad():
            self.id_emb.weight[0].zero_()
        nn.init.normal_(self.pos_emb.weight, std=0.02)
        for emb in self.cat_embs:
            nn.init.normal_(emb.weight, std=0.02)
            with torch.no_grad():
                emb.weight[0].zero_()

    def compute_all_item_embeddings(self):
        all_ids = torch.arange(self.n_items + 1, device=self.text_svd.device)
        e_id = self.id_emb(all_ids)
        e_cats = [emb(self.cat_feats[:, i]) for i, emb in enumerate(self.cat_embs)]
        fused = torch.cat([e_id, self.text_svd] + e_cats + [self.num_feats], dim=-1)
        item_vecs = safe_l2_normalize(self.item_fusion(fused))
        with torch.no_grad():
            item_vecs[0].zero_()
        return item_vecs

    def encode_sequence(self, seq, all_item_vecs):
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

    def compute_causal_content_sim(self, seq, seq_w=None):
        """Tính độ tương đồng Cosin 388 chiều theo tiền tố nhân quả (zero future leakage)."""
        B, L = seq.shape
        device = seq.device
        idx = torch.arange(L, device=device)
        diff = idx.unsqueeze(1) - idx.unsqueeze(0)
        causal_decay = torch.where(
            diff >= 0, 0.9778 ** diff.float(), torch.zeros_like(diff, dtype=torch.float32)
        )
        valid = (seq > 0).float()
        eff_w = valid * seq_w if seq_w is not None else valid
        step_weights = causal_decay.unsqueeze(0) * eff_w.unsqueeze(1)

        item_c_vecs = F.embedding(seq, self.V_content, padding_idx=0)
        prefix_profiles = safe_l2_normalize(torch.bmm(step_weights, item_c_vecs))
        return torch.matmul(prefix_profiles, self.V_content.t())

    def forward(self, seq, seq_w=None):
        all_item_vecs = self.compute_all_item_embeddings()
        h = self.encode_sequence(seq, all_item_vecs)

        sim_neural = torch.matmul(h, all_item_vecs.t())
        sim_content = self.compute_causal_content_sim(seq, seq_w)

        prefix_len = torch.cumsum((seq > 0).float(), dim=1).unsqueeze(-1)
        gate = torch.sigmoid(self.gate_net(torch.cat([h, torch.log1p(prefix_len)], dim=-1)))

        temp = torch.clamp(self.log_temp.exp(), 1.0, 30.0)
        logits = temp * ((1.0 - gate) * sim_content + gate * sim_neural)
        logits[:, :, 0] = -1e9
        return logits

    @torch.no_grad()
    def predict_next(self, seq, seq_w=None, cached_item_vecs=None):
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
        logits = temp * ((1.0 - gate) * sim_content + gate * sim_neural)
        logits[:, 0] = -1e9
        return logits



# PHƯƠNG PHÁP 2B: TẦNG HẬU KIỂM CALIBRATION (18 Ô) & KHỬ THIÊN LỆCH ĐỘ PHỔ BIẾN

def calibrated_rerank_batch(
    scores_batch,
    hist_seq_batch,
    item_cell_group,
    p_catalog_cell,
    train_item_pop,
    top_k=20,
    pool_m=CALIB_POOL_M,
    lam=CALIB_LAMBDA,
    beta=CALIB_BETA,
    gamma=POP_PENALTY_GAMMA,
    alpha=KL_ALPHA,
):
    B, n_items_plus1 = scores_batch.shape
    pool_m = min(pool_m, n_items_plus1 - 1)
    n_cells = len(p_catalog_cell)

    cand_indices = np.argpartition(-scores_batch[:, 1:], kth=pool_m - 1, axis=1)[:, :pool_m] + 1
    cand_raw_scores = np.take_along_axis(scores_batch, cand_indices, axis=1)

    s_min = cand_raw_scores.min(axis=1, keepdims=True)
    s_max = cand_raw_scores.max(axis=1, keepdims=True)
    cand_norm_scores = (cand_raw_scores - s_min) / np.maximum(s_max - s_min, 1e-8)

    log_pop = np.log(train_item_pop[cand_indices] + 1e-8)
    log_pop_min = log_pop.min(axis=1, keepdims=True)
    log_pop_max = log_pop.max(axis=1, keepdims=True)
    norm_pop = (log_pop - log_pop_min) / np.maximum(log_pop_max - log_pop_min, 1e-8)
    rel_scores = (cand_norm_scores - gamma * norm_pop).astype(np.float64)

    order = np.argsort(-rel_scores, axis=1)
    cand_indices = np.take_along_axis(cand_indices, order, axis=1)
    rel_scores = np.take_along_axis(rel_scores, order, axis=1)
    cand_cells = item_cell_group[cand_indices]

    eye_cells = np.eye(n_cells, dtype=np.float64)
    valid_hist_mask = (hist_seq_batch > 0).astype(np.float64)
    hist_cells_safe = np.where(hist_seq_batch > 0, item_cell_group[hist_seq_batch], 0)
    hist_counts = (eye_cells[hist_cells_safe] * valid_hist_mask[:, :, None]).sum(axis=1)
    hist_totals = hist_counts.sum(axis=1, keepdims=True)
    p_hist = np.where(hist_totals > 0, hist_counts / np.maximum(hist_totals, 1.0), p_catalog_cell[None, :])
    p_target = (1.0 - beta) * p_hist + beta * p_catalog_cell[None, :]

    avail = np.ones((B, pool_m), dtype=bool)
    cell_counts = np.zeros((B, n_cells), dtype=np.float64)
    selected_pos = np.empty((B, top_k), dtype=np.int64)
    batch_ar = np.arange(B)
    eps = 1e-12

    for step in range(1, top_k + 1):
        q_cell_states = (cell_counts[:, None, :] + eye_cells[None, :, :]) / float(step)
        q_tilde = (1.0 - alpha) * q_cell_states + alpha * p_target[:, None, :]
        ckl_by_cell = np.sum(p_target[:, None, :] * np.log((p_target[:, None, :] + eps) / (q_tilde + eps)), axis=2)
        c_kl = ckl_by_cell[batch_ar[:, None], cand_cells]

        obj = (1.0 - lam) * rel_scores - lam * c_kl
        obj[~avail] = -1e18
        best_pos = np.argmax(obj, axis=1)
        avail[batch_ar, best_pos] = False
        selected_pos[:, step - 1] = best_pos
        chosen_cell = cand_cells[batch_ar, best_pos]
        cell_counts[batch_ar, chosen_cell] += 1.0

    return np.take_along_axis(cand_indices, selected_pos, axis=1)


# BỘ CHẤM ĐIỂM TOÀN DANH MỤC (VECTORIZED FULL-CATALOG EVALUATION METRICS)

def compute_batch_ckl(top_k_items, hist_seq_batch, item_group_arr, p_catalog_arr):
    n_groups = len(p_catalog_arr)
    eye_g = np.eye(n_groups, dtype=np.float64)
    eps = 1e-12

    q = eye_g[item_group_arr[top_k_items]].mean(axis=1)
    valid_mask = (hist_seq_batch > 0).astype(np.float64)
    hist_safe = np.where(hist_seq_batch > 0, item_group_arr[hist_seq_batch], 0)
    h_counts = (eye_g[hist_safe] * valid_mask[:, :, None]).sum(axis=1)
    h_totals = h_counts.sum(axis=1, keepdims=True)
    p_hist = np.where(h_totals > 0, h_counts / np.maximum(h_totals, 1.0), p_catalog_arr[None, :])
    p_target = (1.0 - CALIB_BETA) * p_hist + CALIB_BETA * p_catalog_arr[None, :]

    q_tilde = (1.0 - KL_ALPHA) * q + KL_ALPHA * p_target
    ckl = np.sum(p_target * np.log((p_target + eps) / (q_tilde + eps)), axis=1)
    return float(ckl.sum())


def evaluate_predictions(
    model_name,
    score_fn,
    n_users,
    n_items,
    targets,
    hist_seq,
    item_macro_group,
    p_catalog_macro,
    item_cell_18,
    p_catalog_18,
    train_item_pop,
    use_calibration=False,
    batch_size=EVAL_BATCH_SIZE,
):
    t0 = time.time()
    rec10_hits = 0
    rec20_hits = 0
    ndcg10_sum = 0.0
    ndcg20_sum = 0.0
    arp20_sum = 0.0
    ckl_macro_sum = 0.0
    ckl_cell18_sum = 0.0
    recommended_items_set = set()

    for start in range(0, n_users, batch_size):
        end = min(start + batch_size, n_users)
        scores = score_fn(start, end)

        if use_calibration:
            top20 = calibrated_rerank_batch(
                scores_batch=scores,
                hist_seq_batch=hist_seq[start:end],
                item_cell_group=item_cell_18,
                p_catalog_cell=p_catalog_18,
                train_item_pop=train_item_pop,
                top_k=20,
            )
        else:
            part = np.argpartition(-scores[:, 1:], kth=19, axis=1)[:, :20] + 1
            part_scores = np.take_along_axis(scores, part, axis=1)
            order = np.argsort(-part_scores, axis=1)
            top20 = np.take_along_axis(part, order, axis=1)

        batch_targets = targets[start:end].reshape(-1, 1)
        matches = (top20 == batch_targets)

        hit20_mask = matches.any(axis=1)
        hit10_mask = matches[:, :10].any(axis=1)
        rec20_hits += int(hit20_mask.sum())
        rec10_hits += int(hit10_mask.sum())

        hit_ranks = np.argmax(matches, axis=1)
        for u_i in np.where(hit20_mask)[0]:
            r = int(hit_ranks[u_i])
            gain = 1.0 / math.log2(r + 2.0)
            ndcg20_sum += gain
            if r < 10:
                ndcg10_sum += gain

        recommended_items_set.update(top20.ravel().tolist())
        arp20_sum += float(train_item_pop[top20].mean(axis=1).sum())
        ckl_macro_sum += compute_batch_ckl(top20, hist_seq[start:end], item_macro_group, p_catalog_macro)
        ckl_cell18_sum += compute_batch_ckl(top20, hist_seq[start:end], item_cell_18, p_catalog_18)

    return {
        "Model": model_name,
        "Recall@10": round(rec10_hits / n_users, 5),
        "NDCG@10": round(ndcg10_sum / n_users, 5),
        "Recall@20": round(rec20_hits / n_users, 5),
        "NDCG@20": round(ndcg20_sum / n_users, 5),
        "Coverage@20 (%)": round(len(recommended_items_set) / n_items * 100.0, 2),
        "ARP@20 (x100)": round((arp20_sum / n_users) * 100.0, 4),
        "C_KL_Macro@20": round(ckl_macro_sum / n_users, 4),
        "C_KL_Cell18@20": round(ckl_cell18_sum / n_users, 4),
        "Eval_Time_s": round(time.time() - t0, 2),
    }

# QUY TRÌNH HUẤN LUYỆN & ĐỐI CHIẾU CHÍNH

def main():
    migrate_legacy_artifacts_if_needed()

    if not SEQ_PATH.exists():
        raise FileNotFoundError(
            f"Không tìm thấy dữ liệu đã lấy mẫu tại {SEQ_PATH}. "
            "Vui lòng chạy bước sample trước!"
        )

    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print_step(f"KHỞI ĐỘNG THỰC NGHIỆM (HƯỚNG A) TRÊN THIẾT BỊ: {device}")
    print(f"  -> Thư mục dữ liệu mẫu : {SAMPLE_DIR}")
    print(f"  -> Thư mục lưu kết quả : {TRAIN_DIR}")

    with open(META_PATH, "r", encoding="utf-8") as f:
        meta = json.load(f)
    n_users = meta["n_users"]
    n_items = meta["n_items"]
    max_seq_len = meta["max_seq_len"]

    feat = np.load(FEAT_PATH)
    seq = np.load(SEQ_PATH)

    item_text_svd = feat["item_text_svd"]
    item_cat_features = feat["item_cat_features"]
    item_num_features = feat["item_num_features"]
    item_macro_group = feat["item_macro_group"]
    p_catalog_macro = feat["p_catalog_macro"]
    item_cell_18 = feat["item_cell_18"]
    p_catalog_18 = feat["p_catalog_18"]
    train_item_pop = feat["train_item_pop"]

    train_seq = seq["train_seq"]
    train_seq_weights = seq["train_seq_weights"]
    val_seq = seq["val_seq"]
    val_target = seq["val_target"]
    test_target = seq["test_target"]
    global_users = seq["global_split_users"]
    global_targets = seq["global_split_targets"]

    results_main = []
    results_global = []

    def eval_both_splits(label, main_score_fn, global_score_fn, use_cal=False):
        res_m = evaluate_predictions(
            label, main_score_fn, n_users, n_items, test_target, val_seq,
            item_macro_group, p_catalog_macro, item_cell_18, p_catalog_18, train_item_pop,
            use_calibration=use_cal,
        )
        results_main.append(res_m)
        print("  [Test chính]  ->", res_m)

        res_g = evaluate_predictions(
            label, global_score_fn, len(global_users), n_items, global_targets, train_seq[global_users],
            item_macro_group, p_catalog_macro, item_cell_18, p_catalog_18, train_item_pop,
            use_calibration=use_cal,
        )
        results_global.append(res_g)

        with open(PARTIAL_JSON, "w", encoding="utf-8") as f:
            json.dump({"main": results_main, "global": results_global}, f, ensure_ascii=False, indent=2)

    
    # BƯỚC 1: ĐÁNH GIÁ PHƯƠNG PHÁP 1 (BASELINE GĐ 1: MULTI-FEATURE PROFILE)
    
    print_step("1. Đánh giá Phương pháp 1 (Baseline GĐ 1): Multi-Feature Cross-Domain Profile...")
    hasaki_multifeat_mat = build_hasaki_multifeature_matrix(
        item_text_svd, item_cat_features, item_num_features, meta["cat_vocab_sizes"], meta["cat_cols"]
    )
    print(f"  -> Ma trận đặc trưng đa phương thức Hasaki: shape={hasaki_multifeat_mat.shape} (Text + Cat + Num)")

    if np.array_equal(val_seq[:, :-1], train_seq[:, 1:]):
        val_seq_weights = np.concatenate(
            [train_seq_weights[:, 1:], np.ones((n_users, 1), dtype=np.float32)], axis=1
        )
    else:
        val_seq_weights = np.ones_like(val_seq, dtype=np.float32)

    eval_both_splits(
        "1. Baseline (Phase 1): Multi-Feature Cross-Domain Profile",
        lambda s, e: score_phase1_multifeature_cdr(
            hasaki_multifeat_mat, val_seq[s:e], val_seq_weights[s:e]
        ),
        lambda s, e: score_phase1_multifeature_cdr(
            hasaki_multifeat_mat, train_seq[global_users[s:e]], train_seq_weights[global_users[s:e]]
        ),
    )

    
    # BƯỚC 2: HUẤN LUYỆN PHƯƠNG PHÁP 2A (ADAPTIVE GATED HYBRID NEURAL CDR)
    
    print_step("2. Huấn luyện Phương pháp 2A (Hướng A): Adaptive Gated Hybrid Neural CDR...")
    model = HybridNeuralCDR(
        n_items=n_items,
        max_seq_len=max_seq_len,
        item_text_svd=item_text_svd,
        item_cat_features=item_cat_features,
        item_num_features=item_num_features,
        hasaki_multifeat_matrix=hasaki_multifeat_mat,
        cat_vocab_sizes=meta["cat_vocab_sizes"],
        cat_cols=meta["cat_cols"],
        embed_dim=EMBED_DIM,
        num_heads=NUM_HEADS,
        num_blocks=NUM_BLOCKS,
        dropout=DROPOUT,
    ).to(device)

    del hasaki_multifeat_mat
    gc.collect()

    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    ds = IntentSequenceDataset(train_seq, train_seq_weights)
    loader = DataLoader(ds, batch_size=BATCH_SIZE_SEQ, shuffle=True, drop_last=False)

    train_w_mapped = map_intent_weights_np(train_seq_weights)
    val_w_mapped = map_intent_weights_np(val_seq_weights)

    val_sub_n = min(VAL_SUBSET_SIZE, n_users)
    start_epoch = 1
    best_val_ndcg = -1.0
    no_improve = 0

    if RESUME_FROM_CHECKPOINT and CKPT_LATEST.exists():
        ckpt = torch.load(CKPT_LATEST, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state"])
        optimizer.load_state_dict(ckpt["optimizer_state"])
        start_epoch = ckpt["epoch"] + 1
        best_val_ndcg = ckpt["best_val_ndcg"]
        no_improve = ckpt["no_improve"]
        print(f"  -> Khôi phục checkpoint từ Epoch {ckpt['epoch']} (Best Val NDCG@20={best_val_ndcg:.5f})")

    for epoch in range(start_epoch, EPOCHS + 1):
        t0 = time.time()
        model.train()
        total_loss = 0.0
        n_batches = 0

        for b_in, b_w_in, b_tgt, b_w_tgt in loader:
            b_in = b_in.to(device)
            b_w_in = b_w_in.to(device)
            b_tgt = b_tgt.to(device)
            b_w_tgt = b_w_tgt.to(device)

            logits = model(b_in, b_w_in)
            per_token_loss = F.cross_entropy(
                logits.reshape(-1, n_items + 1), b_tgt.reshape(-1), ignore_index=0, reduction="none"
            ).view_as(b_tgt)
            valid_mask = (b_tgt > 0).float()
            loss = (per_token_loss * b_w_tgt * valid_mask).sum() / torch.clamp((b_w_tgt * valid_mask).sum(), min=1.0)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()

            total_loss += float(loss.item())
            n_batches += 1

        model.eval()
        cached_vecs = model.compute_all_item_embeddings()
        val_metrics = evaluate_predictions(
            "Hybrid (Val Subset)",
            lambda s, e: model.predict_next(
                torch.from_numpy(train_seq[s:e].astype(np.int64)).to(device),
                seq_w=torch.from_numpy(train_w_mapped[s:e]).to(device),
                cached_item_vecs=cached_vecs,
            ).cpu().numpy(),
            n_users=val_sub_n,
            n_items=n_items,
            targets=val_target[:val_sub_n],
            hist_seq=train_seq[:val_sub_n],
            item_macro_group=item_macro_group,
            p_catalog_macro=p_catalog_macro,
            item_cell_18=item_cell_18,
            p_catalog_18=p_catalog_18,
            train_item_pop=train_item_pop,
        )
        cur_temp = float(torch.clamp(model.log_temp.exp(), 1.0, 30.0).item())
        print(
            f"  Epoch {epoch:02d}/{EPOCHS:02d} | Loss={total_loss/max(n_batches,1):.4f} "
            f"| Val NDCG@20={val_metrics['NDCG@20']:.5f} | Val Recall@20={val_metrics['Recall@20']:.5f} "
            f"| Temp={cur_temp:.2f} ({time.time()-t0:.1f}s)"
        )

        if val_metrics["NDCG@20"] > best_val_ndcg:
            best_val_ndcg = val_metrics["NDCG@20"]
            torch.save(model.state_dict(), CKPT_BEST)
            no_improve = 0
        else:
            no_improve += 1

        torch.save(
            {
                "epoch": epoch,
                "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "best_val_ndcg": best_val_ndcg,
                "no_improve": no_improve,
            },
            CKPT_LATEST,
        )

        if no_improve >= PATIENCE:
            print(f"  -> Dừng sớm (Early Stopping) tại Epoch {epoch}.")
            break

    
    # BƯỚC 3: ĐÁNH GIÁ PHƯƠNG PHÁP 2A & 2B TRÊN TOÀN BỘ TẬP TEST
    
    print_step("3. Đánh giá Phương pháp 2A & 2B trên toàn bộ tập Test...")
    model.load_state_dict(torch.load(CKPT_BEST, map_location=device, weights_only=True))
    model.eval()
    cached_vecs = model.compute_all_item_embeddings()

    main_hybrid_fn = lambda s, e: model.predict_next(
        torch.from_numpy(val_seq[s:e].astype(np.int64)).to(device),
        seq_w=torch.from_numpy(val_w_mapped[s:e]).to(device),
        cached_item_vecs=cached_vecs,
    ).cpu().numpy()

    glob_hybrid_fn = lambda s, e: model.predict_next(
        torch.from_numpy(train_seq[global_users[s:e]].astype(np.int64)).to(device),
        seq_w=torch.from_numpy(train_w_mapped[global_users[s:e]]).to(device),
        cached_item_vecs=cached_vecs,
    ).cpu().numpy()

    eval_both_splits("2A. Proposed (Phase 2A): Hybrid Neural CDR", main_hybrid_fn, glob_hybrid_fn, use_cal=False)
    eval_both_splits("2B. Proposed (Phase 2B): Hybrid Neural CDR + Calibration", main_hybrid_fn, glob_hybrid_fn, use_cal=True)

    
    # BƯỚC 4: XUẤT BẢNG TỔNG HỢP KẾT QUẢ CUỐI CÙNG (KÈM ĐIỂM ĐÁNH GIÁ TỔNG HỢP)
    
    def append_overall_evaluation(df):
        max_rec = max(float(df["Recall@20"].max()), 1e-8)
        max_ndcg = max(float(df["NDCG@20"].max()), 1e-8)
        min_arp = max(float(df["ARP@20 (x100)"].min()), 1e-8)

        acc = 0.5 * (df["Recall@20"] / max_rec) + 0.5 * (df["NDCG@20"] / max_ndcg)
        div = df["Coverage@20 (%)"] / 100.0
        fair_kl = 1.0 / (1.0 + df["C_KL_Cell18@20"])
        fair_pop = min_arp / np.maximum(df["ARP@20 (x100)"], 1e-8)
        fair = 0.5 * fair_kl + 0.5 * fair_pop

        df["Accuracy_Idx"] = (acc * 100.0).round(2)
        df["Diversity_Idx"] = (div * 100.0).round(2)
        df["Fairness_Idx"] = (fair * 100.0).round(2)
        df["Overall_Score (100)"] = ((0.50 * acc + 0.25 * div + 0.25 * fair) * 100.0).round(2)
        return df

    df_main = append_overall_evaluation(pd.DataFrame(results_main))
    df_global = append_overall_evaluation(pd.DataFrame(results_global))

    csv_main = TRAIN_DIR / "model_comparison_results.csv"
    csv_glob = TRAIN_DIR / "global_split_comparison_results.csv"
    xlsx_out = TRAIN_DIR / "model_comparison_results.xlsx"

    df_main.to_csv(csv_main, index=False, encoding="utf-8-sig")
    df_global.to_csv(csv_glob, index=False, encoding="utf-8-sig")

    excel_saved = False
    try:
        with pd.ExcelWriter(xlsx_out) as writer:
            df_main.to_excel(writer, sheet_name="Main_Temporal_Test", index=False)
            df_global.to_excel(writer, sheet_name="Global_Split_Feb2020", index=False)
        excel_saved = True
    except ImportError:
        pass

    best_row = df_main.loc[df_main["Overall_Score (100)"].idxmax()]

    print("\n" + "=" * 135)
    print(f"BẢNG 1: TỔNG HỢP KẾT QUẢ ĐÁNH GIÁ TRÊN TẬP TEST CHÍNH ({n_users:,} USERS - FULL-CATALOG RANKING)")
    print("=" * 135)
    print(df_main.to_string(index=False))

    print("\n" + "=" * 135)
    print(f"BẢNG 2: TỔNG HỢP KẾT QUẢ TRÊN TẬP KIỂM CHỨNG PHỤ MỐC 15/02/2020 ({len(global_users):,} RETURNING USERS)")
    print("=" * 135)
    print(df_global.to_string(index=False))

    print("\n" + "-" * 135)
    print(
        f"[★] PHƯƠNG PHÁP TỐI ƯU TOÀN DIỆN NHẤT: {best_row['Model']} "
        f"(Overall_Score = {best_row['Overall_Score (100)']}/100)"
    )
    print("-" * 135)

    print(f"\n[✓] Đã lưu toàn bộ kết quả tại:\n  - {csv_main}\n  - {csv_glob}")
    if excel_saved:
        print(f"  - {xlsx_out}")


if __name__ == "__main__":
    main()