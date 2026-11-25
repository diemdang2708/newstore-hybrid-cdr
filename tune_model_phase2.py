import os
import json
import time
import math
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import norm, qmc
from scipy.spatial.distance import cdist


# CẤU HÌNH TỐI ƯU HÓA TỰ ĐỘNG HỢP NHẤT (PHƯƠNG PHÁP 1 VÀ 2B)

try:
    BASE_DIR = Path(__file__).resolve().parent
except NameError:
    BASE_DIR = Path.cwd()

PIPELINE_DIR = BASE_DIR / "output" / "recommendation_model"
SAMPLE_DIR   = PIPELINE_DIR / "02_sample"
TRAIN_DIR    = PIPELINE_DIR / "03_train"
TUNE_DIR     = PIPELINE_DIR / "04_tune"
TUNE_DIR.mkdir(parents=True, exist_ok=True)

FEAT_PATH = SAMPLE_DIR / "hasaki_item_features.npz"
SEQ_PATH  = SAMPLE_DIR / "sampled_sequences.npz"
META_PATH = SAMPLE_DIR / "sampled_metadata.json"
CKPT_BEST = TRAIN_DIR / "best_hybrid_cdr.pt"

# Siêu tham số kiến trúc (khớp với bước 03_train để nạp trọng số)
SEED = 42
EMBED_DIM = 64
NUM_HEADS = 2
NUM_BLOCKS = 2
DROPOUT = 0.2

EVAL_BATCH_SIZE = 2048
VAL_TUNE_USERS = 10000   # Số người dùng tập Validation dùng để tìm tham số (chống rò rỉ Test)
CALIB_POOL_M = 100
KL_ALPHA = 0.01

# Tìm kiếm tự động trên miền liên tục chuẩn hóa [0, 1]^3:
# - 16 điểm khởi tạo phủ đều không gian bằng chuỗi chuẩn ngẫu nhiên Sobol (2^4 = 16)
# - 24 vòng lặp tối ưu hóa Bayes chủ động (Gaussian Process + Expected Improvement)
SOBOL_INIT_POWER = 4     # 2^4 = 16 điểm Sobol Quasi-Monte Carlo
BAYES_OPT_ITERS  = 24    # 24 vòng lặp suy diễn chủ động bằng GP
ACQ_CANDIDATES   = 8192  # Số điểm ứng viên liên tục lấy mẫu mỗi vòng để cực đại hóa EI


def print_step(msg):
    print(f"\n[{time.strftime('%H:%M:%S')}] {msg}")


def safe_l2_normalize(x, eps=1e-6):
    norm_val = torch.sqrt(torch.sum(x * x, dim=-1, keepdim=True) + eps * eps)
    return x / norm_val


def map_intent_weights_np(raw_weights):
    return np.where(
        raw_weights > 0,
        1.0 + 0.35 * np.log1p(np.maximum(raw_weights, 0.0)),
        0.15,
    ).astype(np.float32)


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



# KIẾN TRÚC MÔ HÌNH HYBRID NEURAL CDR (ĐỒNG BỘ VỚI BƯỚC 03_TRAIN)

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
        self.log_temp = nn.Parameter(torch.tensor(math.log(14.0)))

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



# MÔ HÌNH THAY THẾ GAUSSIAN PROCESS & EXPECTED IMPROVEMENT (BAYESIAN OPTIMIZATION)

class GaussianProcessSurrogate:
    """Mô hình hồi quy xác suất Gaussian Process với hạt nhân Matérn-5/2."""
    def __init__(self, length_scale=0.25, noise=1e-4):
        self.length_scale = length_scale
        self.noise = noise
        self.X_train = None
        self.y_mean = 0.0
        self.y_std = 1.0
        self.L = None
        self.alpha = None

    def _matern52(self, X1, X2):
        r = cdist(X1, X2, metric="euclidean") / self.length_scale
        sqrt5_r = np.sqrt(5.0) * r
        return (1.0 + sqrt5_r + (5.0 / 3.0) * (r ** 2)) * np.exp(-sqrt5_r)

    def fit(self, X, y):
        self.X_train = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        self.y_mean = float(np.mean(y))
        self.y_std = float(max(np.std(y), 1e-8))
        y_norm = (y - self.y_mean) / self.y_std

        K = self._matern52(self.X_train, self.X_train) + (self.noise + 1e-6) * np.eye(len(self.X_train))
        self.L = np.linalg.cholesky(K)
        self.alpha = np.linalg.solve(self.L.T, np.linalg.solve(self.L, y_norm))

    def predict(self, X_cand):
        K_s = self._matern52(self.X_train, X_cand)
        mu_norm = K_s.T @ self.alpha
        v = np.linalg.solve(self.L, K_s)
        var_norm = np.maximum(1.0 - np.sum(v ** 2, axis=0), 1e-9)
        mu = mu_norm * self.y_std + self.y_mean
        sigma = np.sqrt(var_norm) * self.y_std
        return mu, sigma


def expected_improvement(X_cand, gp, best_y, xi=0.01):
    mu, sigma = gp.predict(X_cand)
    imp = mu - best_y - xi
    Z = imp / sigma
    ei = imp * norm.cdf(Z) + sigma * norm.pdf(Z)
    ei[sigma <= 1e-8] = 0.0
    return ei



# TÍNH TRƯỚC TẬP ỨNG VIÊN TOP-M CHO CẢ BASELINE 1 VÀ NEURAL MODEL 2A

def _pack_candidate_pool(scores, seq_batch, train_item_pop, item_cell_18, p_catalog_18, pool_m):
    eye_cells = np.eye(len(p_catalog_18), dtype=np.float64)

    c_idx = np.argpartition(-scores[:, 1:], kth=pool_m - 1, axis=1)[:, :pool_m] + 1
    c_raw = np.take_along_axis(scores, c_idx, axis=1)
    s_min = c_raw.min(axis=1, keepdims=True)
    s_max = c_raw.max(axis=1, keepdims=True)
    c_norm = (c_raw - s_min) / np.maximum(s_max - s_min, 1e-8)

    l_pop = np.log(train_item_pop[c_idx] + 1e-8)
    lp_min = l_pop.min(axis=1, keepdims=True)
    lp_max = l_pop.max(axis=1, keepdims=True)
    n_pop = (l_pop - lp_min) / np.maximum(lp_max - lp_min, 1e-8)

    v_mask = (seq_batch > 0).astype(np.float64)
    h_safe = np.where(seq_batch > 0, item_cell_18[seq_batch], 0)
    h_cnt = (eye_cells[h_safe] * v_mask[:, :, None]).sum(axis=1)
    h_tot = h_cnt.sum(axis=1, keepdims=True)
    ph = np.where(h_tot > 0, h_cnt / np.maximum(h_tot, 1.0), p_catalog_18[None, :])

    return c_idx, c_norm, n_pop, ph


def precompute_baseline1_pools(V_content, seq_arr, w_arr, train_item_pop, item_cell_18, p_catalog_18, pool_m=CALIB_POOL_M):
    n_users, seq_len = seq_arr.shape
    n_cells = len(p_catalog_18)
    recency = np.linspace(0.5, 1.5, num=seq_len, dtype=np.float32).reshape(1, seq_len)

    cand_indices = np.empty((n_users, pool_m), dtype=np.int64)
    cand_norm_scores = np.empty((n_users, pool_m), dtype=np.float64)
    norm_pop = np.empty((n_users, pool_m), dtype=np.float64)
    p_hist = np.empty((n_users, n_cells), dtype=np.float64)

    for s in range(0, n_users, EVAL_BATCH_SIZE):
        e = min(s + EVAL_BATCH_SIZE, n_users)
        b_seq = seq_arr[s:e]
        b_w = w_arr[s:e]

        valid = (b_seq > 0).astype(np.float32)
        eff_w = valid * b_w * recency
        item_vecs = V_content[b_seq]
        u_content = (eff_w[:, :, None] * item_vecs).sum(axis=1)
        u_content = u_content / np.maximum(np.linalg.norm(u_content, axis=1, keepdims=True), 1e-8)

        scores = u_content @ V_content.T
        scores[:, 0] = -1e9

        c_idx, c_norm, n_pop, ph = _pack_candidate_pool(
            scores, b_seq, train_item_pop, item_cell_18, p_catalog_18, pool_m
        )
        cand_indices[s:e] = c_idx
        cand_norm_scores[s:e] = c_norm
        norm_pop[s:e] = n_pop
        p_hist[s:e] = ph

    return {
        "cand_indices": cand_indices,
        "cand_norm_scores": cand_norm_scores,
        "norm_pop": norm_pop,
        "p_hist": p_hist,
    }


def precompute_neural_pools(model, seq_arr, w_arr, cached_vecs, train_item_pop, item_cell_18, p_catalog_18, device, pool_m=CALIB_POOL_M):
    n_users = len(seq_arr)
    n_cells = len(p_catalog_18)

    cand_indices = np.empty((n_users, pool_m), dtype=np.int64)
    cand_norm_scores = np.empty((n_users, pool_m), dtype=np.float64)
    norm_pop = np.empty((n_users, pool_m), dtype=np.float64)
    p_hist = np.empty((n_users, n_cells), dtype=np.float64)

    for s in range(0, n_users, EVAL_BATCH_SIZE):
        e = min(s + EVAL_BATCH_SIZE, n_users)
        b_seq = seq_arr[s:e]
        scores = model.predict_next(
            torch.from_numpy(b_seq.astype(np.int64)).to(device),
            seq_w=torch.from_numpy(w_arr[s:e]).to(device),
            cached_item_vecs=cached_vecs,
        ).cpu().numpy()

        c_idx, c_norm, n_pop, ph = _pack_candidate_pool(
            scores, b_seq, train_item_pop, item_cell_18, p_catalog_18, pool_m
        )
        cand_indices[s:e] = c_idx
        cand_norm_scores[s:e] = c_norm
        norm_pop[s:e] = n_pop
        p_hist[s:e] = ph

    return {
        "cand_indices": cand_indices,
        "cand_norm_scores": cand_norm_scores,
        "norm_pop": norm_pop,
        "p_hist": p_hist,
    }



# TÁI XẾP HẠNG CALIBRATION & ĐÁNH GIÁ ĐA MỤC TIÊU
def rerank_from_precomputed(precomp, item_cell_18, p_catalog_18, lam, beta, gamma, top_k=20, chunk_size=2500, alpha=KL_ALPHA):
    cand_indices = precomp["cand_indices"]
    cand_norm_scores = precomp["cand_norm_scores"]
    norm_pop = precomp["norm_pop"]
    p_hist = precomp["p_hist"]

    n_users, pool_m = cand_indices.shape
    n_cells = len(p_catalog_18)
    eye_cells = np.eye(n_cells, dtype=np.float64)
    out_top_k = np.empty((n_users, top_k), dtype=np.int64)
    eps = 1e-12

    for s in range(0, n_users, chunk_size):
        e = min(s + chunk_size, n_users)
        b_cur = e - s

        rel_scores = cand_norm_scores[s:e] - gamma * norm_pop[s:e]
        order = np.argsort(-rel_scores, axis=1)
        c_idx = np.take_along_axis(cand_indices[s:e], order, axis=1)
        r_sc = np.take_along_axis(rel_scores, order, axis=1)
        c_cells = item_cell_18[c_idx]

        p_target = (1.0 - beta) * p_hist[s:e] + beta * p_catalog_18[None, :]
        avail = np.ones((b_cur, pool_m), dtype=bool)
        cell_counts = np.zeros((b_cur, n_cells), dtype=np.float64)
        selected_pos = np.empty((b_cur, top_k), dtype=np.int64)
        batch_ar = np.arange(b_cur)

        for step in range(1, top_k + 1):
            q_cell_states = (cell_counts[:, None, :] + eye_cells[None, :, :]) / float(step)
            q_tilde = (1.0 - alpha) * q_cell_states + alpha * p_target[:, None, :]
            ckl_by_cell = np.sum(p_target[:, None, :] * np.log((p_target[:, None, :] + eps) / (q_tilde + eps)), axis=2)
            c_kl = ckl_by_cell[batch_ar[:, None], c_cells]

            obj = (1.0 - lam) * r_sc - lam * c_kl
            obj[~avail] = -1e18
            best_pos = np.argmax(obj, axis=1)
            avail[batch_ar, best_pos] = False
            selected_pos[:, step - 1] = best_pos
            chosen_cell = c_cells[batch_ar, best_pos]
            cell_counts[batch_ar, chosen_cell] += 1.0

        out_top_k[s:e] = np.take_along_axis(c_idx, selected_pos, axis=1)

    return out_top_k


def evaluate_topk_arrays(top20, targets, hist_seq, n_items, item_macro_group, p_catalog_macro, item_cell_18, p_catalog_18, train_item_pop, eval_beta=0.25):
    n_users = len(targets)
    batch_targets = targets.reshape(-1, 1)
    matches = (top20 == batch_targets)

    hit20_mask = matches.any(axis=1)
    hit10_mask = matches[:, :10].any(axis=1)
    rec20 = float(hit20_mask.mean())
    rec10 = float(hit10_mask.mean())

    hit_ranks = np.argmax(matches, axis=1)
    ndcg10_sum = 0.0
    ndcg20_sum = 0.0
    for u_i in np.where(hit20_mask)[0]:
        r = int(hit_ranks[u_i])
        gain = 1.0 / math.log2(r + 2.0)
        ndcg20_sum += gain
        if r < 10:
            ndcg10_sum += gain

    cov20 = len(set(top20.ravel().tolist())) / n_items * 100.0
    arp20 = float(train_item_pop[top20].mean()) * 100.0

    def calc_ckl(group_arr, p_cat):
        n_g = len(p_cat)
        eye_g = np.eye(n_g, dtype=np.float64)
        q = eye_g[group_arr[top20]].mean(axis=1)
        v_mask = (hist_seq > 0).astype(np.float64)
        h_safe = np.where(hist_seq > 0, group_arr[hist_seq], 0)
        h_cnt = (eye_g[h_safe] * v_mask[:, :, None]).sum(axis=1)
        h_tot = h_cnt.sum(axis=1, keepdims=True)
        p_h = np.where(h_tot > 0, h_cnt / np.maximum(h_tot, 1.0), p_cat[None, :])
        p_t = (1.0 - eval_beta) * p_h + eval_beta * p_cat[None, :]
        q_t = (1.0 - KL_ALPHA) * q + KL_ALPHA * p_t
        return float(np.sum(p_t * np.log((p_t + 1e-12) / (q_t + 1e-12)), axis=1).mean())

    return {
        "Recall@10": round(rec10, 5),
        "NDCG@10": round(ndcg10_sum / n_users, 5),
        "Recall@20": round(rec20, 5),
        "NDCG@20": round(ndcg20_sum / n_users, 5),
        "Coverage@20 (%)": round(cov20, 2),
        "ARP@20 (x100)": round(arp20, 4),
        "C_KL_Macro@20": round(calc_ckl(item_macro_group, p_catalog_macro), 4),
        "C_KL_Cell18@20": round(calc_ckl(item_cell_18, p_catalog_18), 4),
    }


def compute_relative_gain_score(metrics, ref_metrics):
    g_ndcg = (metrics["NDCG@20"] - ref_metrics["NDCG@20"]) / max(ref_metrics["NDCG@20"], 1e-8)
    g_cov  = (metrics["Coverage@20 (%)"] - ref_metrics["Coverage@20 (%)"]) / max(ref_metrics["Coverage@20 (%)"], 1e-8)
    g_ckl  = (ref_metrics["C_KL_Cell18@20"] - metrics["C_KL_Cell18@20"]) / max(ref_metrics["C_KL_Cell18@20"], 1e-8)
    g_arp  = (ref_metrics["ARP@20 (x100)"] - metrics["ARP@20 (x100)"]) / max(ref_metrics["ARP@20 (x100)"], 1e-8)
    return float(g_ndcg + g_cov + g_ckl + g_arp)


def extract_pareto_and_knee_point(df, ref_recall20):
    pts = np.column_stack([
        -df["NDCG@20"].values,
        -df["Coverage@20 (%)"].values,
        df["C_KL_Cell18@20"].values,
        df["ARP@20 (x100)"].values,
    ])
    n = len(pts)
    is_pareto = np.ones(n, dtype=bool)
    for i in range(n):
        if np.any(np.all(pts <= pts[i], axis=1) & np.any(pts < pts[i], axis=1)):
            is_pareto[i] = False

    df["Is_Pareto_Optimal"] = is_pareto

    pareto_idx = np.where(is_pareto & (df["Recall@20"].values >= ref_recall20))[0]
    if len(pareto_idx) == 0:
        pareto_idx = np.where(is_pareto)[0]

    p_pts = pts[pareto_idx]
    p_min = p_pts.min(axis=0)
    p_max = p_pts.max(axis=0)
    p_norm = (p_pts - p_min) / np.maximum(p_max - p_min, 1e-12)
    utopia_dists = np.linalg.norm(p_norm, axis=1)

    df["Utopia_Distance"] = np.nan
    df.loc[pareto_idx, "Utopia_Distance"] = np.round(utopia_dists, 5)

    best_global_idx = int(pareto_idx[int(np.argmin(utopia_dists))])
    return df, best_global_idx


def compute_composite_scores(df):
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



# HÀM CHẠY TỐI ƯU BAYES + PARETO DÙNG CHUNG CHO BẤT KỲ MÔ HÌNH NỀN NÀO

def run_auto_bayesian_calibration(
    model_tag,
    val_precomp,
    val_targets,
    val_hist_seq,
    n_items,
    item_macro_group,
    p_catalog_macro,
    item_cell_18,
    p_catalog_18,
    train_item_pop,
):
    """Chạy tự động 16 điểm Sobol QMC + 24 vòng Gaussian Process Bayesian Optimization
    và trích xuất Điểm khuỷu Utopia trên Biên Pareto 4D."""
    top20_ref = rerank_from_precomputed(val_precomp, item_cell_18, p_catalog_18, lam=0.0, beta=0.0, gamma=0.0)
    ref_metrics = evaluate_topk_arrays(
        top20_ref, val_targets, val_hist_seq, n_items,
        item_macro_group, p_catalog_macro, item_cell_18, p_catalog_18, train_item_pop
    )
    print(
        f"  -> [{model_tag}] Mốc Val gốc (0, 0, 0): Recall@20={ref_metrics['Recall@20']:.5f} | "
        f"NDCG@20={ref_metrics['NDCG@20']:.5f} | Cov={ref_metrics['Coverage@20 (%)']:.2f}% | "
        f"C_KL_18={ref_metrics['C_KL_Cell18@20']:.4f} | ARP={ref_metrics['ARP@20 (x100)']:.4f}"
    )

    sobol_sampler = qmc.Sobol(d=3, scramble=True, seed=SEED)
    X_init = np.round(sobol_sampler.random_base2(m=SOBOL_INIT_POWER), 4)

    records = []
    X_obs = []
    y_obs = []
    total_evals = len(X_init) + BAYES_OPT_ITERS

    def eval_point(x_vec, stage_name, step_num):
        t0 = time.time()
        lam, beta, gamma = float(x_vec[0]), float(x_vec[1]), float(x_vec[2])
        top20 = rerank_from_precomputed(val_precomp, item_cell_18, p_catalog_18, lam=lam, beta=beta, gamma=gamma)
        m = evaluate_topk_arrays(
            top20, val_targets, val_hist_seq, n_items,
            item_macro_group, p_catalog_macro, item_cell_18, p_catalog_18, train_item_pop
        )
        rel_gain = compute_relative_gain_score(m, ref_metrics)
        records.append({
            "Target_Model": model_tag,
            "Eval_ID": step_num,
            "Stage": stage_name,
            "lambda": round(lam, 4),
            "beta": round(beta, 4),
            "gamma": round(gamma, 4),
            **m,
            "Relative_Gain_Sum": round(rel_gain, 5),
        })
        X_obs.append([lam, beta, gamma])
        y_obs.append(rel_gain)

        if step_num % 8 == 0 or step_num == total_evals:
            print(
                f"  [{model_tag} | {step_num:02d}/{total_evals:02d} | {stage_name:<10}] "
                f"(lam={lam:.4f}, beta={beta:.4f}, gamma={gamma:.4f}) -> "
                f"Rec@20={m['Recall@20']:.5f} | C_KL_18={m['C_KL_Cell18@20']:.4f} | "
                f"ARP={m['ARP@20 (x100)']:.4f} | RelGain={rel_gain:+.4f} ({time.time()-t0:.2f}s)"
            )

    for i, x0 in enumerate(X_init, start=1):
        eval_point(x0, "Sobol_Init", i)

    gp = GaussianProcessSurrogate(length_scale=0.25, noise=1e-4)
    rng = np.random.default_rng(SEED)

    for it in range(1, BAYES_OPT_ITERS + 1):
        X_arr = np.asarray(X_obs, dtype=np.float64)
        y_arr = np.asarray(y_obs, dtype=np.float64)
        gp.fit(X_arr, y_arr)

        X_pool = np.round(rng.uniform(0.0, 1.0, size=(ACQ_CANDIDATES, 3)), 4)
        ei = expected_improvement(X_pool, gp, float(np.max(y_arr)), xi=0.01)
        dists = cdist(X_pool, X_arr).min(axis=1)
        ei[dists < 1e-3] = -1.0

        next_x = X_pool[int(np.argmax(ei))]
        eval_point(next_x, "Bayes_Opt", len(X_init) + it)

    df_search = pd.DataFrame(records)
    df_search, best_idx = extract_pareto_and_knee_point(df_search, ref_recall20=ref_metrics["Recall@20"])
    best_row = df_search.iloc[best_idx]
    df_pareto = df_search[df_search["Is_Pareto_Optimal"]].sort_values(by="Utopia_Distance", ascending=True).reset_index(drop=True)

    return df_search, df_pareto, best_row, ref_metrics



# QUY TRÌNH TỐI ƯU HỢP NHẤT CHO CẢ BASELINE 1 (1B) VÀ ĐỀ XUẤT 2B (2B-AUTOTUNED)

def main():
    if not CKPT_BEST.exists():
        raise FileNotFoundError(
            f"Không tìm thấy trọng số mô hình tại {CKPT_BEST}. "
            "Vui lòng chạy bước 03_train (train_model_phase2.py) trước!"
        )

    np.random.seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print_step(f"KHỞI ĐỘNG TỐI ƯU HÓA TỰ ĐỘNG HỢP NHẤT (BƯỚC 04_TUNE: BASELINE 1B & ĐỀ XUẤT 2B) TRÊN: {device}")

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

    V_content = build_hasaki_multifeature_matrix(
        item_text_svd, item_cat_features, item_num_features, meta["cat_vocab_sizes"], meta["cat_cols"]
    )

    model = HybridNeuralCDR(
        n_items=n_items,
        max_seq_len=max_seq_len,
        item_text_svd=item_text_svd,
        item_cat_features=item_cat_features,
        item_num_features=item_num_features,
        hasaki_multifeat_matrix=V_content,
        cat_vocab_sizes=meta["cat_vocab_sizes"],
        cat_cols=meta["cat_cols"],
        embed_dim=EMBED_DIM,
        num_heads=NUM_HEADS,
        num_blocks=NUM_BLOCKS,
        dropout=DROPOUT,
    ).to(device)
    model.load_state_dict(torch.load(CKPT_BEST, map_location=device, weights_only=True))
    model.eval()
    cached_vecs = model.compute_all_item_embeddings()

    train_w_mapped = map_intent_weights_np(train_seq_weights)
    if np.array_equal(val_seq[:, :-1], train_seq[:, 1:]):
        val_seq_weights = np.concatenate(
            [train_seq_weights[:, 1:], np.ones((n_users, 1), dtype=np.float32)], axis=1
        )
    else:
        val_seq_weights = np.ones_like(val_seq, dtype=np.float32)
    val_w_mapped = map_intent_weights_np(val_seq_weights)

    val_n = min(VAL_TUNE_USERS, n_users)


    # PHẦN A: TỐI ƯU TỰ ĐỘNG CHO BASELINE 1 -> 1B. BASELINE + AUTOCALIB
   
    print_step(f"1. Tối ưu tự động (Sobol QMC + GP Bayes + Pareto) cho BASELINE 1 trên {val_n:,} Validation Users...")
    val_b1_precomp = precompute_baseline1_pools(
        V_content, train_seq[:val_n], train_w_mapped[:val_n],
        train_item_pop, item_cell_18, p_catalog_18, pool_m=CALIB_POOL_M
    )
    df_b1_search, df_b1_pareto, best_b1_row, b1_ref_metrics = run_auto_bayesian_calibration(
        "Baseline_1B", val_b1_precomp, val_target[:val_n], train_seq[:val_n], n_items,
        item_macro_group, p_catalog_macro, item_cell_18, p_catalog_18, train_item_pop
    )
    b1_lam, b1_beta, b1_gamma = float(best_b1_row["lambda"]), float(best_b1_row["beta"]), float(best_b1_row["gamma"])
    print(f" Nghiệm tối ưu Baseline 1B: lam1*={b1_lam:.4f}, beta1*={b1_beta:.4f}, gamma1*={b1_gamma:.4f}")

 
    # PHẦN B: TỐI ƯU TỰ ĐỘNG CHO ĐỀ XUẤT 2B -> 2B-AUTOTUNED
    
    print_step(f"2. Tối ưu tự động (Sobol QMC + GP Bayes + Pareto) cho ĐỀ XUẤT 2B trên {val_n:,} Validation Users...")
    val_2b_precomp = precompute_neural_pools(
        model, train_seq[:val_n], train_w_mapped[:val_n], cached_vecs,
        train_item_pop, item_cell_18, p_catalog_18, device, pool_m=CALIB_POOL_M
    )
    df_2b_search, df_2b_pareto, best_2b_row, ref_2a_metrics = run_auto_bayesian_calibration(
        "Proposed_2B", val_2b_precomp, val_target[:val_n], train_seq[:val_n], n_items,
        item_macro_group, p_catalog_macro, item_cell_18, p_catalog_18, train_item_pop
    )
    opt_lam, opt_beta, opt_gamma = float(best_2b_row["lambda"]), float(best_2b_row["beta"]), float(best_2b_row["gamma"])
    print(f"  [★] Nghiệm tối ưu Đề xuất 2B: lam*={opt_lam:.4f}, beta*={opt_beta:.4f}, gamma*={opt_gamma:.4f}")

    # Gộp lịch sử tìm kiếm & Biên Pareto của cả 2 mô hình vào chung một bộ tệp gọn gàng
    df_all_search = pd.concat([df_b1_search, df_2b_search], ignore_index=True)
    df_all_pareto = pd.concat([df_b1_pareto, df_2b_pareto], ignore_index=True)
    df_all_search.to_csv(TUNE_DIR / "bayesian_search_history.csv", index=False, encoding="utf-8-sig")
    df_all_pareto.to_csv(TUNE_DIR / "pareto_frontier_configs.csv", index=False, encoding="utf-8-sig")

    
    # PHẦN C: ĐÁNH GIÁ CHỐT 5 MÔ HÌNH TRÊN TẬP TEST CHÍNH & MỐC 15/02/2020
    
    print_step("3. Đánh giá chốt 1B và 2B-AutoTuned trên Tập Test Chính (45,000) & Mốc 15/02/2020 (4,996)...")

    # 1B trên Main Test
    t0 = time.time()
    test_b1_precomp = precompute_baseline1_pools(
        V_content, val_seq, val_w_mapped, train_item_pop, item_cell_18, p_catalog_18, pool_m=CALIB_POOL_M
    )
    top20_test_1b = rerank_from_precomputed(test_b1_precomp, item_cell_18, p_catalog_18, b1_lam, b1_beta, b1_gamma)
    res_test_1b = evaluate_topk_arrays(
        top20_test_1b, test_target, val_seq, n_items,
        item_macro_group, p_catalog_macro, item_cell_18, p_catalog_18, train_item_pop
    )
    res_test_1b["Model"] = f"1B. Baseline + AutoCalib (lam={b1_lam:.4f}, beta={b1_beta:.4f}, gamma={b1_gamma:.4f})"
    res_test_1b["Eval_Time_s"] = round(time.time() - t0, 2)

    # 2B-AutoTuned trên Main Test
    t0 = time.time()
    test_2b_precomp = precompute_neural_pools(
        model, val_seq, val_w_mapped, cached_vecs, train_item_pop, item_cell_18, p_catalog_18, device, pool_m=CALIB_POOL_M
    )
    top20_test_2b = rerank_from_precomputed(test_2b_precomp, item_cell_18, p_catalog_18, opt_lam, opt_beta, opt_gamma)
    res_test_2b = evaluate_topk_arrays(
        top20_test_2b, test_target, val_seq, n_items,
        item_macro_group, p_catalog_macro, item_cell_18, p_catalog_18, train_item_pop
    )
    res_test_2b["Model"] = f"2B-AutoTuned: Hybrid + AutoCalib (lam={opt_lam:.4f}, beta={opt_beta:.4f}, gamma={opt_gamma:.4f})"
    res_test_2b["Eval_Time_s"] = round(time.time() - t0, 2)

    # 1B trên Global Split Feb 2020
    t0 = time.time()
    glob_b1_precomp = precompute_baseline1_pools(
        V_content, train_seq[global_users], train_w_mapped[global_users],
        train_item_pop, item_cell_18, p_catalog_18, pool_m=CALIB_POOL_M
    )
    top20_glob_1b = rerank_from_precomputed(glob_b1_precomp, item_cell_18, p_catalog_18, b1_lam, b1_beta, b1_gamma)
    res_glob_1b = evaluate_topk_arrays(
        top20_glob_1b, global_targets, train_seq[global_users], n_items,
        item_macro_group, p_catalog_macro, item_cell_18, p_catalog_18, train_item_pop
    )
    res_glob_1b["Model"] = f"1B. Baseline + AutoCalib (lam={b1_lam:.4f}, beta={b1_beta:.4f}, gamma={b1_gamma:.4f})"
    res_glob_1b["Eval_Time_s"] = round(time.time() - t0, 2)

    # 2B-AutoTuned trên Global Split Feb 2020
    t0 = time.time()
    glob_2b_precomp = precompute_neural_pools(
        model, train_seq[global_users], train_w_mapped[global_users], cached_vecs,
        train_item_pop, item_cell_18, p_catalog_18, device, pool_m=CALIB_POOL_M
    )
    top20_glob_2b = rerank_from_precomputed(glob_2b_precomp, item_cell_18, p_catalog_18, opt_lam, opt_beta, opt_gamma)
    res_glob_2b = evaluate_topk_arrays(
        top20_glob_2b, global_targets, train_seq[global_users], n_items,
        item_macro_group, p_catalog_macro, item_cell_18, p_catalog_18, train_item_pop
    )
    res_glob_2b["Model"] = f"2B-AutoTuned: Hybrid + AutoCalib (lam={opt_lam:.4f}, beta={opt_beta:.4f}, gamma={opt_gamma:.4f})"
    res_glob_2b["Eval_Time_s"] = round(time.time() - t0, 2)

    # Nạp 3 mốc gốc từ 03_train (1, 2A, 2B mặc định) và xếp thành bảng 5 mô hình hoàn chỉnh
    base_cols = [
        "Model", "Recall@10", "NDCG@10", "Recall@20", "NDCG@20",
        "Coverage@20 (%)", "ARP@20 (x100)", "C_KL_Macro@20", "C_KL_Cell18@20", "Eval_Time_s"
    ]
    df_train_main = pd.read_csv(TRAIN_DIR / "model_comparison_results.csv")[base_cols]
    df_train_glob = pd.read_csv(TRAIN_DIR / "global_split_comparison_results.csv")[base_cols]

    df_final_main = pd.concat(
        [
            df_train_main.iloc[[0]],
            pd.DataFrame([res_test_1b])[base_cols],
            df_train_main.iloc[1:],
            pd.DataFrame([res_test_2b])[base_cols],
        ],
        ignore_index=True,
    )
    df_final_glob = pd.concat(
        [
            df_train_glob.iloc[[0]],
            pd.DataFrame([res_glob_1b])[base_cols],
            df_train_glob.iloc[1:],
            pd.DataFrame([res_glob_2b])[base_cols],
        ],
        ignore_index=True,
    )

    df_final_main = compute_composite_scores(df_final_main)
    df_final_glob = compute_composite_scores(df_final_glob)

    df_final_main.to_csv(TUNE_DIR / "final_tuned_comparison.csv", index=False, encoding="utf-8-sig")
    df_final_glob.to_csv(TUNE_DIR / "final_tuned_global_comparison.csv", index=False, encoding="utf-8-sig")

    try:
        with pd.ExcelWriter(TUNE_DIR / "final_tuned_comparison.xlsx") as writer:
            df_final_main.to_excel(writer, sheet_name="Final_Main_Test", index=False)
            df_final_glob.to_excel(writer, sheet_name="Final_Global_Feb2020", index=False)
            df_all_search.to_excel(writer, sheet_name="Bayesian_Search_All", index=False)
            df_all_pareto.to_excel(writer, sheet_name="Pareto_Frontier_All", index=False)
    except ImportError:
        pass

    summary_payload = {
        "optimization_method": "Sobol Quasi-Monte Carlo (16) + Gaussian Process Bayesian Optimization (24) + 4D Pareto Utopia Knee Point",
        "search_domain": "[0, 1]^3 continuous",
        "baseline_1b_optimal_params": {"lambda1": b1_lam, "beta1": b1_beta, "gamma1": b1_gamma},
        "proposed_2b_optimal_params": {"lambda": opt_lam, "beta": opt_beta, "gamma": opt_gamma},
        "main_test_5_models": df_final_main.to_dict(orient="records"),
        "global_feb2020_5_models": df_final_glob.to_dict(orient="records"),
    }
    with open(TUNE_DIR / "best_calibration_params.json", "w", encoding="utf-8") as f:
        json.dump(summary_payload, f, ensure_ascii=False, indent=2)

    print("\n" + "=" * 145)
    print("BẢNG ĐỐI CHIẾU TOÀN DIỆN 5 MÔ HÌNH — TẬP TEST CHÍNH (45,000 USERS)")
    print("=" * 145)
    print(df_final_main.to_string(index=False))

    print("\n" + "=" * 145)
    print("BẢNG ĐỐI CHIẾU TOÀN DIỆN 5 MÔ HÌNH — TẬP KIỂM CHỨNG MỐC 15/02/2020 (4,996 USERS)")
    print("=" * 145)
    print(df_final_glob.to_string(index=False))

    print(f"\n[✓] Hoàn tất tối ưu hợp nhất cho cả 1B và 2B! Toàn bộ tệp đã lưu tại: {TUNE_DIR}")


if __name__ == "__main__":
    main()