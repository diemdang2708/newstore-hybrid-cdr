import collections
import os
import re
import sys
import unicodedata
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

CSV_PATH = sys.argv[1] if len(sys.argv) > 1 else os.path.join("data", "crawl", "hasaki_catalog.csv")
OUT_DIR = os.path.join("output", "hasaki", "eda")
os.makedirs(OUT_DIR, exist_ok=True)
SHOW = os.environ.get("EDA_SHOW", "1") != "0"

NUM = ["price", "original_price", "discount_pct", "sold_count", "rating", "rating_count", "qa_count"]
CAT = ["brand", "category_top", "category_leaf", "skin_type", "origin"]
LIMITS = {"description": 6000, "ingredients": 4000, "usage": 2000}  # giới hạn cắt của code crawl
BOILER = "Làm sao để phân biệt hàng có trộn hay không"  # đoạn quảng cáo cố định cuối mô tả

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


def iqr_out(s):
  s = s.dropna()
  q1, q3 = s.quantile([0.25, 0.75])
  hi = q3 + 1.5 * (q3 - q1)
  lo = q1 - 1.5 * (q3 - q1)
  return int(((s > hi) | (s < lo)).sum()), lo, hi


df = pd.read_csv(CSV_PATH, encoding="utf-8-sig")
# Mặt nạ tạm để GIẢI THÍCH dữ liệu (không lưu thành cột): sản phẩm combo / bộ / set
combo = df["product_name"].str.contains(r"\bcombo\b|\bbộ\b|\bset\b", case=False, regex=True)

section("1. TỔNG QUAN & CẤU TRÚC DỮ LIỆU")

out(f"Số dòng: {len(df)} | Số cột: {df.shape[1]}")
info = pd.DataFrame({"dtype": df.dtypes.astype(str), "không_thiếu": df.notna().sum(), "số_giá_trị_khác_nhau": df.nunique()})
out(info.to_string())
for c in NUM:
  if not pd.api.types.is_numeric_dtype(df[c]):
    out(f"[!] Cột {c} đang không phải kiểu số: {df[c].dtype}")
out("\nKiểm tra kiểu: các cột số đều đúng kiểu số, cột chữ là chuỗi (str/object) (không có cột ngày tháng).")
show = ["product_id", "product_name", "brand", "category_leaf", "price", "sold_count", "rating", "rating_count"]
out("\n5 dòng đầu:\n" + df[show].head().to_string(max_colwidth=38))
out("\n5 dòng cuối:\n" + df[show].tail().to_string(max_colwidth=38))

section("2. CHẤT LƯỢNG DỮ LIỆU")

miss = df.isna().sum()
miss_df = pd.DataFrame({"thiếu": miss, "%": (miss / len(df) * 100).round(1)})
miss_df = miss_df[miss_df["thiếu"] > 0].sort_values("thiếu", ascending=False)
out("2.1 Giá trị thiếu:\n" + miss_df.to_string())
out("  (rating/rating_count/qa_count thiếu = chưa có đánh giá/hỏi đáp; original_price/discount_pct thiếu = bán đúng giá niêm yết, không giảm giá)")

cols_chk = ["barcode", "ingredients", "skin_type", "rating", "volume", "origin"]
out("\nTỷ lệ thiếu theo combo (mặt nạ tạm) để giải thích nguyên nhân:")
out(pd.DataFrame({
    "combo": df.loc[combo, cols_chk].isna().mean().mul(100).round(0),
    "sản_phẩm_lẻ": df.loc[~combo, cols_chk].isna().mean().mul(100).round(0),
}).T.to_string())
out(f"(combo: {int(combo.sum())} sản phẩm = {combo.mean():.1%})")

out("\n2.2 Trùng lặp:")
out(f"  trùng toàn dòng      : {int(df.duplicated().sum())}")
out(f"  trùng product_id     : {int(df['product_id'].duplicated().sum())}")
out(f"  trùng product_url    : {int(df['product_url'].duplicated().sum())}")
out(f"  trùng product_name   : {int(df['product_name'].duplicated().sum())} (khác product_id -> sản phẩm khác nhau)")
out(f"  trùng barcode        : {int(df['barcode'].dropna().duplicated().sum())}")

out("\n2.3 Tính nhất quán / giá trị bất thường:")
out(f"  price <= 0                : {int((df['price'] <= 0).sum())}")
out(f"  price > original_price   : {int((df['price'] > df['original_price']).sum())}")
calc = ((1 - df["price"] / df["original_price"]) * 100).round()
out(f"  discount_pct lệch >2 điểm : {int(((calc - df['discount_pct']).abs() > 2).sum())}")
out(f"  rating ngoài [0,5]        : {int(((df['rating'] < 0) | (df['rating'] > 5)).sum())}")
out(f"  sold_count <= 0           : {int((df['sold_count'] <= 0).sum())}")

out("\n2.3b Đánh giá/hỏi đáp dùng chung giữa các sản phẩm (biến thể cùng một dòng sản phẩm):")
_r = df[df["rating_count"] >= 10]
_key = ["rating", "rating_count", "qa_count"]
_sz = _r.groupby(_key)["product_id"].transform("size")
_shared = _r[_sz > 1]
out(f"  {len(_shared)}/{int(df['rating'].notna().sum())} dòng có đánh giá ({len(_shared) / max(1, int(df['rating'].notna().sum())):.0%}) "
    f"trùng bộ (rating, rating_count, qa_count) với dòng khác")
out(f"  số nhóm dùng chung: {_shared.groupby(_key).ngroups}; nhóm lớn nhất: {int(_sz.max())} sản phẩm")
out("  -> rating_count/qa_count là đặc trưng của DÒNG sản phẩm, không riêng từng biến thể; sold_count thì riêng từng biến thể.")

out("\n2.4 Ngoại lai theo IQR (chỉ ghi nhận, không xóa):")
rows = []
for c in ["price", "original_price", "discount_pct", "sold_count", "rating_count", "qa_count"]:
  n_out, lo, hi = iqr_out(df[c])
  rows.append({"cột": c, "số_ngoại_lai": n_out, "ngưỡng_trên": round(hi)})
out(pd.DataFrame(rows).to_string(index=False))
out("Top 5 giá cao nhất:\n" + df.nlargest(5, "price")[["product_name", "price"]].to_string(index=False, max_colwidth=60))
out("Top 5 lượt bán cao nhất:\n" + df.nlargest(5, "sold_count")[["product_name", "sold_count"]].to_string(index=False, max_colwidth=60))

out("\n2.5 Vấn đề trong cột văn bản (chỉ phát hiện, chưa xử lý):")
rows = []
for c in ["product_name", "brand", "subtitle", "category_path", "origin", "skin_type", "volume", "description", "ingredients", "usage"]:
  s = df[c].dropna().astype(str)
  rows.append({
      "cột": c,
      "ký_tự_Ð/ð_(U+00D0)": int(s.str.contains("[Ðð]").sum()),
      "không_chuẩn_NFC": int((s != s.map(lambda x: unicodedata.normalize("NFC", x))).sum()),
      "thừa_khoảng_trắng_đầu/cuối": int((s != s.str.strip()).sum()),
  })
out(pd.DataFrame(rows).to_string(index=False))
d = df["description"].dropna()
pos = d.map(lambda s: s.find(BOILER))
out(f"  description chứa đoạn quảng cáo VAT cố định: {int((pos >= 0).sum())}/{len(d)} (vị trí trung vị: {int(pos[pos >= 0].median())} ký tự)")
for c, mx in LIMITS.items():
  L = df[c].dropna().str.len()
  out(f"  {c}: {int((L >= mx - 5).sum())} dòng chạm giới hạn cắt {mx} ký tự (văn bản có thể bị cụt)")
emoji = df["product_name"].str.contains("[\U0001F300-\U0001FAFF\u2600-\u27BF]", regex=True).sum()
out(f"  tên sản phẩm chứa emoji: {int(emoji)} | tên có dấu nháy ': {int(df['product_name'].str.contains(chr(39)).sum())}")

plt.figure(figsize=(8, 4.5))
if len(miss_df):
  sns.barplot(x=miss_df["%"], y=miss_df.index, color="#4c78a8")
plt.xlabel("% thiếu")
plt.ylabel("")
plt.title("Tỷ lệ giá trị thiếu theo cột")
savefig("01_missing.png")

section("3. PHÂN TÍCH ĐƠN BIẾN")

desc = df[NUM].describe(percentiles=[0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99]).T
desc["skew"] = df[NUM].skew()
desc["kurtosis"] = df[NUM].kurt()
out("3.1 Thống kê mô tả cột số:\n" + desc.round(2).to_string())
out("-> skew > 1 là lệch phải mạnh; xem biểu đồ thang log bên dưới.")

fig, ax = plt.subplots(len(NUM), 3, figsize=(16, 3.1 * len(NUM)))
for i, c in enumerate(NUM):
  s = df[c].dropna()
  if c == "rating":
    sns.countplot(x=s.round(1), color="teal", ax=ax[i, 0])
    ax[i, 0].set_title("rating (rời rạc)")
    ax[i, 1].axis("off")
    ax[i, 1].text(0.5, 0.5, "rating chỉ nhận vài giá trị rời rạc (4.0-5.0)\nnên không vẽ thang log", ha="center", va="center")
  elif c == "discount_pct":
    sns.histplot(s, bins=50, color="#e08e45", ax=ax[i, 0])
    ax[i, 0].set_title(f"{c} (thang thường)")
    ax[i, 1].axis("off")
    ax[i, 1].text(0.5, 0.5, "% giảm giá (1-76) không lệch phải\nnên không cần thang log", ha="center", va="center")
  else:
    sns.histplot(s, bins=50, color="#e08e45", ax=ax[i, 0])
    ax[i, 0].set_title(f"{c} (thang thường)")
    sp = s[s > 0]
    sns.histplot(sp, bins=50, log_scale=True, color="#4c78a8", ax=ax[i, 1])
    ax[i, 1].set_title(f"{c} (thang log)")
  sns.boxplot(x=s, color="#b6a2d4", ax=ax[i, 2])
  ax[i, 2].set_title(f"{c} (boxplot)")
savefig("02_numeric_distributions.png")

out("\n3.2 Biến phân loại - tần suất:")
for c in CAT:
  vc = df[c].value_counts(dropna=False)
  out(f"\n{c}: {df[c].nunique()} giá trị khác nhau, thiếu {int(df[c].isna().sum())}")
  out(vc.head(12).to_string())
leaf = df["category_leaf"].value_counts()
out(f"\ncategory_leaf: {int((leaf < 5).sum())}/{len(leaf)} nhóm có dưới 5 sản phẩm")
depth = df["category_path"].str.count(">") + 1
out("Độ sâu category_path (số cấp): " + str(depth.value_counts().sort_index().to_dict()))
vol_pat = df["volume"].dropna().map(lambda v: re.sub(r"\d+(?:[.,]\d+)?", "#", str(v)).lower())
out("\nvolume: các dạng định dạng (số được thay bằng #):\n" + vol_pat.value_counts().head(12).to_string())
out(f"-> volume có {vol_pat.nunique()} dạng khác nhau (chưa đồng nhất)")

fig, ax = plt.subplots(3, 2, figsize=(16, 14))
for a, (c, k) in zip(ax.ravel(), [("brand", 15), ("category_top", 12), ("category_leaf", 15), ("skin_type", 8), ("origin", 10)]):
  vc = df[c].value_counts().head(k)
  n_ok = int(df[c].notna().sum())
  sns.barplot(x=vc.values, y=vc.index, color="#59a14f", ax=a)
  a.set_title(f"{c} (top {min(k, df[c].nunique())}/{df[c].nunique()}, n={n_ok})")
  a.set_xlabel("số sản phẩm")
vc = vol_pat.value_counts().head(10)
sns.barplot(x=vc.values, y=vc.index, color="#b07aa1", ax=ax[2, 1])
ax[2, 1].set_title("volume: dạng định dạng (# = số)")
savefig("03_categorical_counts.png")

section("4. PHÂN TÍCH ĐA BIẾN & TƯƠNG QUAN")

cc = ["price", "original_price", "discount_pct", "sold_count", "rating", "rating_count", "qa_count"]
pear = df[cc].corr()
spear = df[cc].corr(method="spearman")
out("4.1 Tương quan Spearman (phù hợp dữ liệu lệch):\n" + spear.round(2).to_string())
pairs = [(a, b, spear.loc[a, b]) for i, a in enumerate(cc) for b in cc[i + 1:] if abs(spear.loc[a, b]) >= 0.5]
out("Cặp có |Spearman| >= 0.5: " + "; ".join(f"{a}~{b}: {r:.2f}" for a, b, r in pairs))
fig, ax = plt.subplots(1, 2, figsize=(16, 6))
sns.heatmap(pear, annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ax[0])
ax[0].set_title("Pearson")
sns.heatmap(spear, annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ax[1])
ax[1].set_title("Spearman")
savefig("04_correlation.png")

fig, ax = plt.subplots(2, 3, figsize=(18, 11))
sns.scatterplot(data=df, x="price", y="sold_count", alpha=0.35, ax=ax[0, 0])
ax[0, 0].set(xscale="log", yscale="log", title="Giá vs Lượt bán (log-log)")
sns.scatterplot(data=df, x="discount_pct", y="sold_count", alpha=0.35, color="crimson", ax=ax[0, 1])
ax[0, 1].set(yscale="log", title="% Giảm giá vs Lượt bán")
sns.scatterplot(data=df, x="rating_count", y="sold_count", alpha=0.35, color="teal", ax=ax[0, 2])
ax[0, 2].set(xscale="log", yscale="log", title="Số đánh giá vs Lượt bán (log-log)")
sns.scatterplot(data=df, x="rating_count", y="rating", alpha=0.35, color="purple", ax=ax[1, 0])
ax[1, 0].set(xscale="log", title="Số đánh giá vs Rating")
sns.scatterplot(data=df, x="rating_count", y="qa_count", alpha=0.35, color="darkorange", ax=ax[1, 1])
ax[1, 1].set(xscale="log", yscale="log", title="Số đánh giá vs Số hỏi đáp (log-log)")
sns.scatterplot(data=df, x="price", y="original_price", alpha=0.35, color="gray", ax=ax[1, 2])
ax[1, 2].set(xscale="log", yscale="log", title="Giá bán vs Giá gốc (log-log)")
savefig("05_scatter.png")

top_order = df["category_top"].value_counts().index.tolist()
fig, ax = plt.subplots(2, 2, figsize=(18, 12))
sns.boxplot(data=df, y="category_top", x="price", order=top_order, ax=ax[0, 0], color="#f1ce63")
ax[0, 0].set(xscale="log", title="Giá theo nhóm sản phẩm (log)")
sns.boxplot(data=df, y="category_top", x="sold_count", order=top_order, ax=ax[0, 1], color="#a0cbe8")
ax[0, 1].set(xscale="log", title="Lượt bán theo nhóm sản phẩm (log)")
sns.boxplot(data=df, y="skin_type", x="sold_count", ax=ax[1, 0], color="#ffbe7d")
ax[1, 0].set(xscale="log", title="Lượt bán theo loại da (log)")
top5 = df["brand"].value_counts().head(8).index
sns.boxplot(data=df[df["brand"].isin(top5)], y="brand", x="price", ax=ax[1, 1], color="#d4a6c8")
ax[1, 1].set(xscale="log", title="Giá theo top 8 thương hiệu (log)")
savefig("06_grouped_boxplots.png")

out("\n4.2 Trung vị theo nhóm sản phẩm (category_top):")
g = df.groupby("category_top").agg(
    n=("product_id", "size"), giá_trung_vị=("price", "median"), bán_trung_vị=("sold_count", "median"),
    rating_trung_bình=("rating", "mean"), tỷ_lệ_chưa_có_đánh_giá=("rating", lambda s: round(s.isna().mean(), 2)),
).sort_values("n", ascending=False)
out(g.round(2).to_string())
out("\n4.3 Loại da theo nhóm sản phẩm (% theo hàng; 'thiếu' = không có thông tin):")
ct = pd.crosstab(df["category_top"], df["skin_type"].fillna("thiếu"), normalize="index").mul(100).round(0)
out(ct.to_string())
plt.figure(figsize=(12, 6))
sns.heatmap(ct, annot=True, fmt=".0f", cmap="YlGnBu")
plt.title("Loại da theo nhóm sản phẩm (% theo hàng)")
savefig("07_skin_by_category.png")

out("\n4.4 Thiên lệch chọn mẫu (page = thứ hạng theo 'Bán chạy' trên website):")
gp = df.groupby(pd.cut(df["page"], [0, 5, 10, 20, 30, 40]))["sold_count"].median()
out("Lượt bán trung vị theo nhóm trang: " + str({str(k): int(v) for k, v in gp.items()}))
share10 = df[df["page"] <= 10]["sold_count"].sum() / df["sold_count"].sum()
out(f"10 trang đầu chiếm {share10:.0%} tổng lượt bán; Spearman(page, sold_count) = {df['page'].corr(df['sold_count'], method='spearman'):.2f}")
s = df["sold_count"].sort_values(ascending=False).reset_index(drop=True)
for p in (0.1, 0.2):
  out(f"Top {int(p * 100)}% sản phẩm chiếm {s.head(int(len(s) * p)).sum() / s.sum():.0%} tổng lượt bán")
fig, ax = plt.subplots(1, 2, figsize=(14, 5))
gm = df.groupby("page")["sold_count"].median()
ax[0].plot(gm.index, gm.values, marker="o")
ax[0].set(yscale="log", xlabel="page (1 = bán chạy nhất)", ylabel="lượt bán trung vị", title="Lượt bán theo trang danh sách")
cum = s.cumsum() / s.sum() * 100
ax[1].plot(np.arange(1, len(cum) + 1) / len(cum) * 100, cum.values, color="purple")
ax[1].axhline(80, ls="--", color="gray")
ax[1].set(xlabel="% sản phẩm (xếp theo lượt bán giảm dần)", ylabel="% lượt bán tích lũy", title="Đường Pareto lượt bán")
savefig("08_sampling_bias.png")

section("5. EDA VĂN BẢN (dữ liệu thô, chưa làm sạch)")

TXT = ["product_name", "description", "ingredients", "usage"]


def tokens(t):
  return re.findall(r"\w+", str(t).lower())


stats = {}
for c in TXT:
  s = df[c].dropna().astype(str)
  stats[c] = {"n_docs": len(s), "ký_tự_trung_vị": int(s.str.len().median()), "từ_trung_vị": int(s.map(lambda x: len(x.split())).median()),
              "từ_p90": int(s.map(lambda x: len(x.split())).quantile(0.9)), "từ_max": int(s.map(lambda x: len(x.split())).max())}
out("5.1 Độ dài văn bản (từ = tách theo khoảng trắng, tiếng Việt thực chất là âm tiết):\n" + pd.DataFrame(stats).T.to_string())
fig, ax = plt.subplots(2, 2, figsize=(14, 9))
for a, c in zip(ax.ravel(), TXT):
  w = df[c].dropna().astype(str).map(lambda x: len(x.split()))
  sns.histplot(w, bins=50, ax=a, color="#4c78a8")
  a.set_title(f"Số từ trong {c}")
  a.set_xlabel("số từ (tách theo khoảng trắng)")
savefig("09_text_length.png")

out("\n5.2 Tần suất từ (dữ liệu thô, chưa loại stopword):")
cnt = {}
for c in TXT:
  toks = [t for x in df[c].dropna() for t in tokens(x)]
  cnt[c] = collections.Counter(toks)
  top = cnt[c].most_common(20)
  out(f"\n{c} - top 20: " + ", ".join(f"{w}({n})" for w, n in top))
  out(f"  20 từ đầu chiếm {sum(n for _, n in top) / max(1, sum(cnt[c].values())):.0%} tổng số từ")
fig, ax = plt.subplots(2, 2, figsize=(15, 11))
for a, c in zip(ax.ravel(), TXT):
  top = cnt[c].most_common(20)
  sns.barplot(x=[n for _, n in top], y=[w for w, _ in top], color="#e15759", ax=a)
  a.set_title(f"Top 20 từ - {c}")
savefig("10_word_frequency.png")

out("\nBigram phổ biến nhất:")
for c in ["product_name", "description"]:
  bg = collections.Counter()
  for x in df[c].dropna():
    t = tokens(x)
    bg.update(zip(t, t[1:]))
  out(f"  {c}: " + ", ".join(f"{a} {b}({n})" for (a, b), n in bg.most_common(12)))

out("\n5.3 Độ đa dạng từ vựng (TTR = số từ khác nhau / tổng số từ; phụ thuộc độ dài văn bản):")
rows = []
for c in TXT:
  total = sum(cnt[c].values())
  uniq = len(cnt[c])
  hapax = sum(1 for v in cnt[c].values() if v == 1)
  ttr_doc = df[c].dropna().map(lambda x: len(set(tokens(x))) / max(1, len(tokens(x)))).median()
  rows.append({"cột": c, "tổng_từ": total, "từ_khác_nhau": uniq, "TTR_toàn_bộ": round(uniq / total, 3),
               "TTR_trung_vị_mỗi_dòng": round(ttr_doc, 3), "từ_chỉ_xuất_hiện_1_lần_%": round(hapax / uniq * 100, 1)})
out(pd.DataFrame(rows).to_string(index=False))

out("\n5.4 Thành phần (ingredients): tách theo dấu phẩy/chấm phẩy (giữ nguyên hợp chất chứa số như 1,2-hexanediol)")
ing = df["ingredients"].dropna().astype(str)
items = ing.map(lambda t: [
    x.strip(" .;").lower()
    for x in re.split(r",\s+|;\s*", t)
    if x.strip(" .;") and not x.strip(" .;").isdigit()
])
n_items = items.map(len)
out(f"Số thành phần mỗi sản phẩm: trung vị {int(n_items.median())}, p90 {int(n_items.quantile(0.9))}, max {int(n_items.max())}")
ic = collections.Counter(x for L in items for x in L)
out(f"Số thành phần khác nhau: {len(ic)}")
out("Top 20 thành phần: " + ", ".join(f"{w}({n})" for w, n in ic.most_common(20)))
fig, ax = plt.subplots(1, 2, figsize=(16, 6))
sns.histplot(n_items, bins=40, ax=ax[0], color="#76b7b2")
ax[0].set_title("Số thành phần mỗi sản phẩm (tách theo dấu phẩy)")
ax[0].set_xlabel("số thành phần")
top = ic.most_common(20)
sns.barplot(x=[n for _, n in top], y=[w for w, _ in top], color="#76b7b2", ax=ax[1])
ax[1].set_title("Top 20 thành phần")
savefig("11_ingredients.png")

with open(os.path.join(OUT_DIR, "eda_summary.txt"), "w", encoding="utf-8") as f:
  f.write("\n".join(LOG))
out(f"\n[✓] Xong. Biểu đồ và eda_summary.txt đã lưu trong '{OUT_DIR}/'. Dữ liệu gốc không bị thay đổi.")