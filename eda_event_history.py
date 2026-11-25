import collections
import glob
import os
import sys
import warnings

import matplotlib
if os.environ.get("EDA_SHOW", "1") == "0":
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid")
plt.rcParams["font.sans-serif"] = "DejaVu Sans"

# Đường dẫn thư mục chứa 5 file CSV
DATA_DIR = sys.argv[1] if len(sys.argv) > 1 else os.path.join("data", "event_history")
OUT_DIR = os.path.join("output", "event_history", "eda")
os.makedirs(OUT_DIR, exist_ok=True)
SHOW = os.environ.get("EDA_SHOW", "1") != "0"

CHUNK_SIZE = 500_000
COLS = [
    "event_time", "event_type", "product_id", "category_id",
    "category_code", "brand", "price", "user_id", "user_session"
]
DTYPES = {
    "event_type": "string",
    "product_id": "int64",
    "category_id": "string",   # giữ chuỗi 19 chữ số để tránh sai số float
    "category_code": "string",
    "brand": "string",
    "price": "float64",
    "user_id": "int64",
    "user_session": "string",
}

LOG = []

def out(*a):
    s = " ".join(str(x) for x in a)
    print(s)
    LOG.append(s)

def section(title):
    out("\n" + "=" * 80 + "\n" + title + "\n" + "=" * 80)

def savefig(name):
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, name), dpi=150)
    if SHOW:
        plt.show()
    plt.close()

# Tìm tất cả file CSV trong thư mục dữ liệu hành vi
if os.path.isfile(DATA_DIR):
    csv_files = [DATA_DIR]
else:
    csv_files = sorted(glob.glob(os.path.join(DATA_DIR, "*.csv")))

if not csv_files:
    raise FileNotFoundError(f"Không tìm thấy tệp .csv nào trong '{DATA_DIR}'")

# Sắp xếp đúng thứ tự thời gian 2019-Oct -> 2020-Feb nếu đặt tên theo tháng
MONTH_ORDER = {"2019-oct": 1, "2019-nov": 2, "2019-dec": 3, "2020-jan": 4, "2020-feb": 5}
csv_files = sorted(
    csv_files,
    key=lambda p: (MONTH_ORDER.get(os.path.splitext(os.path.basename(p))[0].lower(), 99), os.path.basename(p))
)

print(f"Đang đọc {len(csv_files)} tệp dữ liệu hành vi theo lô (chunksize={CHUNK_SIZE:,})...")

# Các bộ tích lũy thống kê xuyên suốt 5 file (tiết kiệm RAM)
file_stats = []
total_rows = 0
missing_counts = collections.Counter()
exact_dup_total = 0
exact_dup_by_type = collections.Counter()

event_type_counts = collections.Counter()
monthly_event_counts = collections.defaultdict(collections.Counter)
daily_event_counts = collections.defaultdict(collections.Counter)
dow_hour_counts = np.zeros((7, 24), dtype=np.int64)

price_neg_count = 0
price_zero_count = 0
price_samples_by_type = collections.defaultdict(list)
price_stats_acc = collections.defaultdict(
    lambda: {"n": 0, "sum": 0.0, "sum_sq": 0.0, "min": np.inf, "max": -np.inf}
)

brand_view_counts = collections.Counter()
brand_cart_counts = collections.Counter()
brand_purchase_counts = collections.Counter()

cat_id_view_counts = collections.Counter()
cat_id_purchase_counts = collections.Counter()
cat_code_counts = collections.Counter()

user_event_counts = collections.Counter()
user_purchase_counts = collections.Counter()
item_event_counts = collections.Counter()
item_purchase_counts = collections.Counter()

session_event_counts = collections.Counter()
session_purchase_counts = collections.Counter()

# Lưu tập băm (hash) 64-bit cho cặp (user_id, product_id) và trùng lặp toàn dòng
unique_user_item_hashes = set()
unique_user_item_purchase_hashes = set()
purchase_pair_total = 0

rng = np.random.default_rng(42)

for fpath in csv_files:
    fname = os.path.basename(fpath)
    f_size_mb = os.path.getsize(fpath) / (1024 * 1024)
    f_rows = 0
    f_min_time = None
    f_max_time = None
    seen_row_hashes = set()
    f_dups = 0

    for chunk in pd.read_csv(fpath, usecols=COLS, dtype=DTYPES, chunksize=CHUNK_SIZE):
        n_c = len(chunk)
        f_rows += n_c
        total_rows += n_c

        # 1. Đếm giá trị thiếu
        na_s = chunk.isna().sum()
        for col, val in na_s.items():
            missing_counts[col] += int(val)

        # 2. Kiểm tra trùng lặp toàn dòng (dùng băm 64-bit trên từng file)
        row_h = pd.util.hash_pandas_object(chunk, index=False).to_numpy()
        dup_mask = np.fromiter((h in seen_row_hashes for h in row_h), dtype=bool, count=n_c)
        _, first_idx = np.unique(row_h, return_index=True)
        in_chunk_seen = np.ones(n_c, dtype=bool)
        in_chunk_seen[first_idx] = False
        dup_mask = dup_mask | in_chunk_seen
        seen_row_hashes.update(row_h.tolist())

        n_dup_c = int(dup_mask.sum())
        f_dups += n_dup_c
        exact_dup_total += n_dup_c
        if n_dup_c > 0:
            for et, cnt in chunk.loc[dup_mask, "event_type"].value_counts().items():
                exact_dup_by_type[str(et)] += int(cnt)

        # 3. Phân tích thời gian (cắt chuỗi nhanh YYYY-MM-DD HH:MM:SS UTC)
        et_str = chunk["event_time"].astype(str)
        c_min = et_str.min()
        c_max = et_str.max()
        if f_min_time is None or c_min < f_min_time:
            f_min_time = c_min
        if f_max_time is None or c_max > f_max_time:
            f_max_time = c_max

        ym = et_str.str.slice(0, 7)
        ymd = et_str.str.slice(0, 10)
        dt_parsed = pd.to_datetime(et_str.str.slice(0, 19), format="%Y-%m-%d %H:%M:%S", errors="coerce")
        dow = dt_parsed.dt.dayofweek.to_numpy()
        hour = dt_parsed.dt.hour.to_numpy()
        valid_t = ~np.isnan(dow)
        np.add.at(dow_hour_counts, (dow[valid_t].astype(int), hour[valid_t].astype(int)), 1)

        # 4. Thống kê loại sự kiện & giá bán
        et_clean = chunk["event_type"].fillna("unknown").astype(str)
        for et, cnt in et_clean.value_counts().items():
            event_type_counts[et] += int(cnt)

        for (m_val, et_val), cnt in pd.DataFrame({"m": ym, "e": et_clean}).groupby(["m", "e"]).size().items():
            monthly_event_counts[str(m_val)][str(et_val)] += int(cnt)

        for (d_val, et_val), cnt in pd.DataFrame({"d": ymd, "e": et_clean}).groupby(["d", "e"]).size().items():
            daily_event_counts[str(d_val)][str(et_val)] += int(cnt)

        p_arr = chunk["price"].to_numpy()
        price_neg_count += int((p_arr < 0).sum())
        price_zero_count += int((p_arr == 0).sum())

        for et_val, grp in chunk["price"].groupby(et_clean):
            et_k = str(et_val)
            vals = grp.dropna().to_numpy()
            if len(vals) > 0:
                acc = price_stats_acc[et_k]
                acc["n"] += len(vals)
                acc["sum"] += float(vals.sum())
                acc["sum_sq"] += float((vals ** 2).sum())
                acc["min"] = min(acc["min"], float(vals.min()))
                acc["max"] = max(acc["max"], float(vals.max()))
                if len(price_samples_by_type[et_k]) < 40_000:
                    take = min(len(vals), 40_000 - len(price_samples_by_type[et_k]))
                    idx_s = rng.choice(len(vals), size=take, replace=False) if len(vals) > take else np.arange(len(vals))
                    price_samples_by_type[et_k].extend(vals[idx_s].tolist())

        # 5. Top thương hiệu & danh mục
        is_view = (et_clean == "view").to_numpy(dtype=bool)
        is_cart = (et_clean == "cart").to_numpy(dtype=bool)
        is_purch = (et_clean == "purchase").to_numpy(dtype=bool)

        for b, cnt in chunk.loc[is_view, "brand"].dropna().value_counts().items():
            brand_view_counts[str(b)] += int(cnt)
        for b, cnt in chunk.loc[is_cart, "brand"].dropna().value_counts().items():
            brand_cart_counts[str(b)] += int(cnt)
        for b, cnt in chunk.loc[is_purch, "brand"].dropna().value_counts().items():
            brand_purchase_counts[str(b)] += int(cnt)

        for cid, cnt in chunk.loc[is_view, "category_id"].dropna().value_counts().items():
            cat_id_view_counts[str(cid)] += int(cnt)
        for cid, cnt in chunk.loc[is_purch, "category_id"].dropna().value_counts().items():
            cat_id_purchase_counts[str(cid)] += int(cnt)
        for cc, cnt in chunk["category_code"].dropna().value_counts().items():
            cat_code_counts[str(cc)] += int(cnt)

        # 6. Tương tác User – Item – Session
        for uid, cnt in chunk["user_id"].value_counts().items():
            user_event_counts[int(uid)] += int(cnt)
        for uid, cnt in chunk.loc[is_purch, "user_id"].value_counts().items():
            user_purchase_counts[int(uid)] += int(cnt)

        for pid, cnt in chunk["product_id"].value_counts().items():
            item_event_counts[int(pid)] += int(cnt)
        for pid, cnt in chunk.loc[is_purch, "product_id"].value_counts().items():
            item_purchase_counts[int(pid)] += int(cnt)

        for sid, cnt in chunk["user_session"].dropna().value_counts().items():
            session_event_counts[str(sid)] += int(cnt)
        for sid, cnt in chunk.loc[is_purch, "user_session"].dropna().value_counts().items():
            session_purchase_counts[str(sid)] += int(cnt)

        # Đếm cặp (user_id, product_id) duy nhất bằng hash 64-bit
        ui_h = pd.util.hash_pandas_object(chunk[["user_id", "product_id"]], index=False).to_numpy()
        unique_user_item_hashes.update(ui_h.tolist())
        if is_purch.any():
            purchase_pair_total += int(is_purch.sum())
            ui_p_h = ui_h[is_purch]
            unique_user_item_purchase_hashes.update(ui_p_h.tolist())

    file_stats.append({
        "tệp": fname,
        "dung_lượng_MB": round(f_size_mb, 1),
        "số_dòng": f_rows,
        "trùng_toàn_dòng": f_dups,
        "tỷ_lệ_trùng_%": round(f_dups / max(1, f_rows) * 100, 2),
        "bắt_đầu": f_min_time,
        "kết_thúc": f_max_time,
    })


# GHI BÁO CÁO TỔNG HỢP
section("1. TỔNG QUAN & CẤU TRÚC 5 TỆP DỮ LIỆU HÀNH VI")
out(f"Tổng số tệp: {len(csv_files)} | Tổng số sự kiện (dòng): {total_rows:,} | Số cột: {len(COLS)}")
out("Cấu trúc cột: " + ", ".join(COLS))
out("\nThống kê từng tệp theo tháng:")
out(pd.DataFrame(file_stats).to_string(index=False))

section("2. CHẤT LƯỢNG DỮ LIỆU (MISSING, DUPLICATES, PRICE ANOMALIES)")
miss_rows = []
for c in COLS:
    m = missing_counts[c]
    miss_rows.append({"cột": c, "số_dòng_thiếu": m, "tỷ_lệ_thiếu_%": round(m / max(1, total_rows) * 100, 2)})
miss_df = pd.DataFrame(miss_rows).sort_values("số_dòng_thiếu", ascending=False)
out("2.1 Tỷ lệ giá trị thiếu theo cột:")
out(miss_df.to_string(index=False))

out("\n2.2 Trùng lặp toàn dòng (Exact Duplicates):")
out(f"  Tổng số dòng trùng lặp hoàn toàn (cùng giây, user, session, item, event): {exact_dup_total:,} ({exact_dup_total / max(1, total_rows):.2%})")
out("  Phân bố dòng trùng theo event_type: " + str(dict(exact_dup_by_type)))

out("\n2.3 Kiểm tra tính nhất quán cột giá (price):")
out(f"  price < 0 (giá âm - lỗi dữ liệu/hoàn tiền): {price_neg_count:,} dòng ({price_neg_count / max(1, total_rows):.4%})")
out(f"  price == 0 (giá bằng 0 - quà tặng/lỗi niêm yết): {price_zero_count:,} dòng ({price_zero_count / max(1, total_rows):.4%})")

section("3. PHÂN TÍCH ĐƠN BIẾN & PHỄU CHUYỂN ĐỔI HÀNH VI")
ev_df = pd.DataFrame([
    {"event_type": k, "số_lượng": v, "tỷ_trọng_%": round(v / max(1, total_rows) * 100, 2)}
    for k, v in event_type_counts.most_common()
])
out("3.1 Phân phối loại sự kiện (event_type):")
out(ev_df.to_string(index=False))

n_view = event_type_counts.get("view", 0)
n_cart = event_type_counts.get("cart", 0)
n_rem = event_type_counts.get("remove_from_cart", 0)
n_pur = event_type_counts.get("purchase", 0)
out("\n3.2 Chỉ số phễu chuyển đổi toàn cục:")
out(f"  Tỷ lệ Thêm vào giỏ / Lượt xem (cart / view)       : {n_cart / max(1, n_view):.2%}")
out(f"  Tỷ lệ Mua hàng / Thêm vào giỏ (purchase / cart)   : {n_pur / max(1, n_cart):.2%}")
out(f"  Tỷ lệ Mua hàng / Lượt xem (purchase / view)       : {n_pur / max(1, n_view):.2%}")
out(f"  Tỷ lệ Bỏ khỏi giỏ / Thêm vào giỏ (remove / cart)  : {n_rem / max(1, n_cart):.2%}")

out("\n3.3 Phân phối giá sản phẩm (USD) theo từng loại sự kiện:")
p_rows = []
for et_k in ["view", "cart", "remove_from_cart", "purchase"]:
    arr = np.array(price_samples_by_type.get(et_k, []))
    acc = price_stats_acc[et_k]
    if len(arr) > 0:
        mean_v = acc["sum"] / acc["n"]
        std_v = np.sqrt(max(0.0, acc["sum_sq"] / acc["n"] - mean_v ** 2))
        q5, q25, q50, q75, q95 = np.percentile(arr, [5, 25, 50, 75, 95])
        p_rows.append({
            "event_type": et_k, "count": acc["n"], "mean": round(mean_v, 2), "std": round(std_v, 2),
            "min": round(acc["min"], 2), "p5": round(q5, 2), "p25": round(q25, 2),
            "median": round(q50, 2), "p75": round(q75, 2), "p95": round(q95, 2), "max": round(acc["max"], 2)
        })
out(pd.DataFrame(p_rows).to_string(index=False))

out("\n3.4 Top 15 thương hiệu (brand) phổ biến nhất:")
top_b = pd.DataFrame({
    "view": pd.Series(brand_view_counts),
    "cart": pd.Series(brand_cart_counts),
    "purchase": pd.Series(brand_purchase_counts),
}).fillna(0).astype(int)
top_b["total"] = top_b["view"] + top_b["cart"] + top_b["purchase"]
top_b["conv_pur_per_view_%"] = (top_b["purchase"] / top_b["view"].replace(0, np.nan) * 100).round(2)
top_b = top_b.sort_values("total", ascending=False)
out(f"Tổng số brand khác nhau: {len(top_b):,}")
out(top_b.head(15).to_string())

out(f"\n3.5 Danh mục sản phẩm: {len(cat_id_view_counts):,} category_id khác nhau | {len(cat_code_counts):,} category_code có nhãn chữ")
if len(cat_code_counts) > 0:
    out("Top 10 category_code có nhãn: " + ", ".join(f"{k}({v:,})" for k, v in cat_code_counts.most_common(10)))

section("4. PHÂN TÍCH USER – ITEM – SESSION & ĐỘ THƯA MA TRẬN")
n_users = len(user_event_counts)
n_items = len(item_event_counts)
n_sessions = len(session_event_counts)
n_ui_pairs = len(unique_user_item_hashes)
sparsity = 1.0 - (n_ui_pairs / max(1, n_users * n_items))

out(f"Số người dùng duy nhất (user_id)       : {n_users:,}")
out(f"Số sản phẩm duy nhất (product_id)      : {n_items:,}")
out(f"Số phiên giao dịch duy nhất (session)  : {n_sessions:,}")
out(f"Số cặp tương tác (user, item) duy nhất : {n_ui_pairs:,}")
out(f"Độ thưa ma trận User-Item (Sparsity)   : {sparsity:.6%}")

u_vals = np.fromiter(user_event_counts.values(), dtype=np.int64)
i_vals = np.fromiter(item_event_counts.values(), dtype=np.int64)
s_vals = np.fromiter(session_event_counts.values(), dtype=np.int64)

def dist_summary(arr, label):
    q25, q50, q75, q90, q99 = np.percentile(arr, [25, 50, 75, 90, 99])
    pct_1 = (arr == 1).mean() * 100
    pct_lt5 = (arr < 5).mean() * 100
    out(f"  {label}: mean={arr.mean():.2f}, median={q50:.0f}, p75={q75:.0f}, p90={q90:.0f}, p99={q99:.0f}, max={arr.max():,} | chỉ 1 lần={pct_1:.1f}%, <5 lần={pct_lt5:.1f}%")

out("\n4.1 Phân phối tần suất tương tác (đánh giá mức độ Cold-start & Long-tail):")
dist_summary(u_vals, "Số sự kiện / User   ")
dist_summary(i_vals, "Số sự kiện / Product")
dist_summary(s_vals, "Số sự kiện / Session")

i_sorted = np.sort(i_vals)[::-1]
for p in (0.1, 0.2):
    share = i_sorted[:max(1, int(len(i_sorted) * p))].sum() / max(1, i_sorted.sum())
    out(f"  Top {int(p*100)}% sản phẩm chiếm {share:.1%} tổng lượt tương tác")

n_buyers = len(user_purchase_counts)
n_sess_with_pur = len(session_purchase_counts)
n_ui_pur_uniq = len(unique_user_item_purchase_hashes)
repeat_pur_rate = 1.0 - (n_ui_pur_uniq / max(1, purchase_pair_total))
out("\n4.2 Phân tích chuyển đổi theo người dùng & phiên:")
out(f"  Số người dùng từng phát sinh mua hàng  : {n_buyers:,} / {n_users:,} ({n_buyers / max(1, n_users):.2%})")
out(f"  Số phiên có phát sinh mua hàng        : {n_sess_with_pur:,} / {n_sessions:,} ({n_sess_with_pur / max(1, n_sessions):.2%})")
out(f"  Tỷ lệ mua lặp lại cùng 1 sản phẩm     : {repeat_pur_rate:.2%} ({purchase_pair_total:,} lượt mua trên {n_ui_pur_uniq:,} cặp user-item)")

section("5. PHÂN TÍCH XU HƯỚNG THỜI GIAN (TEMPORAL PATTERNS)")
m_df = pd.DataFrame(monthly_event_counts).T.fillna(0).astype(int).sort_index()
m_df["total"] = m_df.sum(axis=1)
out("5.1 Số lượng sự kiện theo tháng:")
out(m_df.to_string())

peak_hour = int(dow_hour_counts.sum(axis=0).argmax())
low_hour = int(dow_hour_counts.sum(axis=0).argmin())
dow_names = ["Thứ 2", "Thứ 3", "Thứ 4", "Thứ 5", "Thứ 6", "Thứ 7", "Chủ nhật"]
peak_dow = dow_names[int(dow_hour_counts.sum(axis=1).argmax())]
out(f"\n5.2 Khung giờ hoạt động (UTC): cao điểm nhất lúc {peak_hour}:00 UTC, thấp điểm nhất lúc {low_hour}:00 UTC; ngày sôi động nhất: {peak_dow}.")


# VẼ BIỂU ĐỒ TRỰC QUAN
# Hình 1: Quy mô sự kiện theo tháng & Tỷ lệ giá trị thiếu
fig, ax = plt.subplots(1, 2, figsize=(15, 5.5))
plot_cols = [c for c in ["view", "cart", "remove_from_cart", "purchase"] if c in m_df.columns]
m_df[plot_cols].plot(kind="bar", stacked=True, ax=ax[0], colormap="Set2")
ax[0].set_title("Quy mô sự kiện theo tháng (2019-10 đến 2020-02)")
ax[0].set_xlabel("Tháng")
ax[0].set_ylabel("Số sự kiện")
ax[0].tick_params(axis="x", rotation=0)

miss_nonzero = miss_df[miss_df["số_dòng_thiếu"] > 0]
if len(miss_nonzero) > 0:
    sns.barplot(data=miss_nonzero, x="tỷ_lệ_thiếu_%", y="cột", color="#4c78a8", ax=ax[1])
    for i, v in enumerate(miss_nonzero["tỷ_lệ_thiếu_%"]):
        ax[1].text(v + 0.8, i, f"{v:.2f}%", va="center")
ax[1].set_xlim(0, 110)
ax[1].set_title("Tỷ lệ giá trị thiếu theo cột (%)")
ax[1].set_xlabel("% thiếu")
ax[1].set_ylabel("")
savefig("01_monthly_and_missing.png")

# Hình 2: Phễu chuyển đổi & Phân phối giá theo loại sự kiện
fig, ax = plt.subplots(1, 2, figsize=(15, 5.5))
funnel_order = ["view", "cart", "remove_from_cart", "purchase"]
funnel_vals = [event_type_counts.get(k, 0) for k in funnel_order]
sns.barplot(x=funnel_order, y=funnel_vals, palette=["#4c78a8", "#f28e2b", "#e15759", "#59a14f"], ax=ax[0])
ax[0].set_yscale("log")
if max(funnel_vals) > 0:
    ax[0].set_ylim(top=max(funnel_vals) * 2.5)
ax[0].set_title("Phân phối loại sự kiện (thang log)")
ax[0].set_ylabel("Số lượng sự kiện (log)")
for i, v in enumerate(funnel_vals):
    if v > 0:
        ax[0].text(i, v * 1.15, f"{v:,}", ha="center", fontsize=9)

box_data = []
for k in funnel_order:
    vals = [x for x in price_samples_by_type.get(k, []) if x > 0]
    for x in vals:
        box_data.append({"event_type": k, "price": x})
if box_data:
    bdf = pd.DataFrame(box_data)
    sns.boxplot(data=bdf, x="event_type", y="price", order=funnel_order, palette=["#4c78a8", "#f28e2b", "#e15759", "#59a14f"], ax=ax[1])
    ax[1].set_yscale("log")
ax[1].set_title("Phân phối giá (USD) theo loại sự kiện (thang log)")
ax[1].set_ylabel("Giá (USD - log)")
savefig("02_event_funnel_and_price.png")

# Hình 3: Top 15 thương hiệu theo lượt xem và lượt mua
fig, ax = plt.subplots(1, 2, figsize=(16, 6.5))
b15_view = top_b.sort_values("view", ascending=False).head(15)
sns.barplot(x=b15_view["view"], y=b15_view.index, color="#4c78a8", ax=ax[0])
ax[0].set_title("Top 15 thương hiệu theo lượt xem (view)")
ax[0].set_xlabel("Số lượt xem")
ax[0].set_ylabel("Thương hiệu")

b15_pur = top_b.sort_values("purchase", ascending=False).head(15)
sns.barplot(x=b15_pur["purchase"], y=b15_pur.index, color="#59a14f", ax=ax[1])
ax[1].set_title("Top 15 thương hiệu theo lượt mua (purchase)")
ax[1].set_xlabel("Số lượt mua")
ax[1].set_ylabel("Thương hiệu")
savefig("03_top_brands.png")

def plot_longtail_loglog(ax_obj, arr, color, title, xlabel, ylabel):
    vals, counts = np.unique(arr, return_counts=True)
    ax_obj.scatter(vals, counts, s=14, alpha=0.45, color=color, edgecolors="none", label="Tần suất thực tế")
    max_v = max(2, int(vals.max()))
    bins = np.unique(np.geomspace(1, max_v, num=35).astype(int))
    if len(bins) > 3:
        bin_idx = np.digitize(vals, bins) - 1
        bx, by = [], []
        for b in range(len(bins) - 1):
            mask = (bin_idx == b)
            if mask.any():
                bx.append(np.sqrt(bins[b] * max(bins[b], bins[b + 1] - 1)))
                by.append(counts[mask].mean())
        if len(bx) > 2:
            ax_obj.plot(bx, by, color="#222222", linewidth=1.8, linestyle="--", label="Xu hướng trung bình (log-bin)")
    ax_obj.set_xscale("log")
    ax_obj.set_yscale("log")
    ax_obj.set_title(title)
    ax_obj.set_xlabel(xlabel)
    ax_obj.set_ylabel(ylabel)
    ax_obj.legend(frameon=True, fontsize=9)

# Hình 4: Phân phối đuôi dài (Long-tail) của User & Product
fig, ax = plt.subplots(1, 2, figsize=(15, 5.5))
plot_longtail_loglog(ax[0], u_vals, "#4c78a8", "Phân phối số sự kiện mỗi User (log-log)", "Số sự kiện của 1 user", "Số lượng user")
plot_longtail_loglog(ax[1], i_vals, "#e15759", "Phân phối số sự kiện mỗi Product (log-log)", "Số sự kiện của 1 sản phẩm", "Số lượng sản phẩm")
savefig("04_user_item_longtail.png")

# Hình 5: Phân phối độ dài phiên (Session)
fig, ax = plt.subplots(1, 2, figsize=(15, 5.5))
plot_longtail_loglog(ax[0], s_vals, "#2b8cbe", "Phân phối số sự kiện mỗi Phiên (log-log)", "Số sự kiện trong 1 session", "Số lượng session")

sess_bins = pd.cut(s_vals, bins=[0, 1, 3, 10, 50, np.inf], labels=["1 sự kiện", "2-3", "4-10", "11-50", ">50"])
vc_sb = pd.Series(sess_bins).value_counts().reindex(["1 sự kiện", "2-3", "4-10", "11-50", ">50"])
sns.barplot(x=vc_sb.index, y=vc_sb.values, color="#b07aa1", ax=ax[1])
ax[1].set_title("Phân nhóm quy mô phiên giao dịch")
ax[1].set_xlabel("Số sự kiện trong phiên")
ax[1].set_ylabel("Số lượng session")
ax[1].set_ylim(top=vc_sb.values.max() * 1.12)
for i, v in enumerate(vc_sb.values):
    ax[1].text(i, v * 1.02, f"{v / max(1, len(s_vals)):.1%}", ha="center", fontsize=9)
savefig("05_session_dynamics.png")

# Hình 6: Chuỗi thời gian theo ngày & Heatmap Giờ x Thứ trong tuần
fig, ax = plt.subplots(1, 2, figsize=(16, 5.5))
d_df = pd.DataFrame(daily_event_counts).T.fillna(0).astype(int).sort_index()
d_df["total"] = d_df.sum(axis=1)
ax[0].plot(pd.to_datetime(d_df.index), d_df["total"], color="#4c78a8", linewidth=1.3, label="Tổng sự kiện/ngày")
if "purchase" in d_df.columns:
    ax0_twin = ax[0].twinx()
    ax0_twin.plot(pd.to_datetime(d_df.index), d_df["purchase"], color="#59a14f", alpha=0.75, linewidth=1.1, label="Lượt mua/ngày")
    ax0_twin.set_ylabel("Lượt mua/ngày", color="#59a14f")
ax[0].set_title("Diễn biến sự kiện & lượt mua theo ngày (5 tháng)")
ax[0].set_ylabel("Tổng sự kiện/ngày", color="#4c78a8")
ax[0].tick_params(axis="x", rotation=25)

sns.heatmap(dow_hour_counts, cmap="YlOrRd", yticklabels=dow_names, xticklabels=list(range(24)), ax=ax[1])
ax[1].set_title("Mật độ hành vi theo Thứ × Giờ trong ngày (UTC)")
ax[1].set_xlabel("Giờ trong ngày (UTC)")
savefig("06_temporal_patterns.png")

summary_path = os.path.join(OUT_DIR, "eda_summary.txt")
with open(summary_path, "w", encoding="utf-8") as f:
    f.write("\n".join(LOG))

print(f"\n[✓] Hoàn tất EDA dữ liệu hành vi. Đã lưu 6 biểu đồ và eda_summary.txt vào '{OUT_DIR}/'.")