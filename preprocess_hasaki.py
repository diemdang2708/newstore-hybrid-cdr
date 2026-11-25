import os
import re
import unicodedata
import numpy as np
import pandas as pd

IN_PATH = os.path.join("data", "crawl", "hasaki_catalog.csv")
OUT_DIR = os.path.join("output", "hasaki", "preprocess")
os.makedirs(OUT_DIR, exist_ok=True)

# Đọc giữ nguyên barcode dạng chuỗi để tránh mất số 0 đầu hoặc thêm đuôi .0
df = pd.read_csv(IN_PATH, encoding="utf-8-sig", dtype={"barcode": str})

# 1. Chuẩn hóa Unicode NFC & khoảng trắng thừa trên các cột chuỗi (trừ barcode)
str_cols = [c for c in df.select_dtypes(include=["object", "string"]).columns if c != "barcode"]
for c in str_cols:
    df[c] = df[c].map(
        lambda x: re.sub(r"\s+", " ", unicodedata.normalize("NFC", str(x))).strip()
        if pd.notna(x) else x
    )

# 2. Sửa lỗi ký tự Ð (U+00D0) -> Đ (U+0110) trong origin
df["origin"] = df["origin"].str.replace("Ð", "Đ", regex=False).str.replace("ð", "đ", regex=False)

# 3. Cờ nhận diện văn bản chạm ngưỡng cắt của trình thu thập dữ liệu
df["is_desc_truncated"] = (df["description"].fillna("").str.len() >= 5995).astype(int)
df["is_ing_truncated"] = (df["ingredients"].fillna("").str.len() >= 3995).astype(int)

# 4. Làm sạch description: loại bỏ đoạn quảng cáo VAT cố định cuối bài
BOILER = "Làm sao để phân biệt hàng có trộn hay không"
def clean_description(text):
    if pd.isna(text):
        return ""
    idx = text.find(BOILER)
    cleaned = text[:idx] if idx >= 0 else text
    return cleaned.strip()

df["description_clean"] = df["description"].map(clean_description)

# 5. Xử lý giá trị thiếu theo đúng bản chất nghiệp vụ
df["original_price"] = df["original_price"].fillna(df["price"])
df["discount_pct"] = df["discount_pct"].fillna(0.0)
df["is_discounted"] = (df["discount_pct"] > 0).astype(int)

df["has_rating"] = df["rating"].notna().astype(int)
df["rating_count"] = df["rating_count"].fillna(0).astype(int)
df["qa_count"] = df["qa_count"].fillna(0).astype(int)

df["skin_type"] = df["skin_type"].fillna("Không áp dụng")
df["origin"] = df["origin"].fillna("Không rõ")
df["has_ingredients"] = df["ingredients"].notna().astype(int)

for c in ["subtitle", "ingredients", "usage"]:
    df[c] = df[c].fillna("")

# 6. Tạo đặc trưng cấu trúc cơ bản (is_combo, tách category_path, chuẩn hóa volume)
df["is_combo"] = df["product_name"].str.contains(
    r"\bcombo\b|\bbộ\b|\bset\b", case=False, regex=True
).astype(int)

cats = df["category_path"].str.split(r"\s*>\s*", expand=True)
df["category_lvl1"] = cats[0].fillna("")
df["category_lvl2"] = cats[1].fillna("")
df["category_lvl3"] = cats[2].fillna("")

def parse_volume(v):
    if pd.isna(v) or str(v).strip() == "":
        return np.nan, "unknown"
    s = str(v).strip().lower()
    s = re.sub(r"\bgr\b", "g", s)
    m = re.match(r"^(?:combo\s*)?(\d+(?:[.,]\d+)?)\s*[x*]\s*(\d+(?:[.,]\d+)?)\s*([a-zA-ZÀ-ỹ]+)$", s)
    if m:
        val = float(m.group(1).replace(",", ".")) * float(m.group(2).replace(",", "."))
        return val, m.group(3)
    m = re.match(r"^(\d+(?:[.,]\d+)?)\s*([a-zA-ZÀ-ỹ]+)\s*\+\s*(\d+(?:[.,]\d+)?)\s*([a-zA-ZÀ-ỹ]+)$", s)
    if m and m.group(2) == m.group(4):
        val = float(m.group(1).replace(",", ".")) + float(m.group(3).replace(",", "."))
        return val, m.group(2)
    m = re.match(r"^(?:combo\s*)?(\d+(?:[.,]\d+)?)\s*([a-zA-ZÀ-ỹ]+)$", s)
    if m:
        return float(m.group(1).replace(",", ".")), m.group(2)
    return np.nan, "other"

vol_parsed = df["volume"].map(parse_volume)
df["volume_value"] = vol_parsed.map(lambda x: x[0])
df["volume_unit"] = vol_parsed.map(lambda x: x[1])
df["unit_price"] = np.where(
    df["volume_unit"].isin(["ml", "g"]) & (df["volume_value"] > 0),
    (df["price"] / df["volume_value"]).round(2),
    np.nan
)

# 7. Xóa 4 cột không cần thiết
cols_to_drop = ["detail_done", "specs_json", "description", "volume"]
df = df.drop(columns=cols_to_drop)

out_csv = os.path.join(OUT_DIR, "hasaki_clean.csv")
df.to_csv(out_csv, index=False, encoding="utf-8-sig")
print(f"[✓] Đã lưu {out_csv} ({df.shape[0]} dòng, {df.shape[1]} cột)")