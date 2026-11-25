import json
from pathlib import Path
import numpy as np
import pandas as pd

# 1. Xác định thư mục chạy an toàn (hỗ trợ cả .py và Jupyter Notebook)
try:
    BASE_DIR = Path(__file__).resolve().parent
except NameError:
    BASE_DIR = Path.cwd()

# 2. Trỏ trực tiếp tới thư mục chuẩn 01_prepare (có dự phòng tìm theo phase2_metadata.json)
DATA_DIR = BASE_DIR / "output" / "recommendation_model" / "01_prepare"

if not DATA_DIR.exists():
    for root in (BASE_DIR, BASE_DIR.parent, Path(r"D:\STUDY")):
        if root.exists():
            found = list(root.rglob("phase2_metadata.json"))
            if found:
                DATA_DIR = found[0].parent
                break

if not DATA_DIR.exists():
    raise FileNotFoundError(
        f"Không tìm thấy thư mục dữ liệu chuẩn bị tại: {DATA_DIR}. "
        "Hãy kiểm tra lại bước chạy prepare!"
    )

print(f"[✓] ĐÃ TÌM THẤY THƯ MỤC DỮ LIỆU TẠI:\n    {DATA_DIR}\n" + "=" * 80)

# 3. Kiểm tra đủ 4 tệp và dung lượng
expected_files = [
    "phase2_metadata.json",
    "hasaki_item_features.npz",
    "phase2_sequences.npz",
    "train_user_item_neumf.parquet",
]
for fname in expected_files:
    fpath = DATA_DIR / fname
    assert fpath.exists(), f"Thiếu tệp: {fpath}"
    print(f"  [✓] {fname:<32} ({fpath.stat().st_size / (1024**2):7.2f} MB)")

# 4. Kiểm tra chi tiết nội dung từng tệp
with open(DATA_DIR / "phase2_metadata.json", "r", encoding="utf-8") as f:
    meta = json.load(f)
print("\n[1] phase2_metadata.json:")
print(json.dumps(meta, indent=2, ensure_ascii=False))

feat = np.load(DATA_DIR / "hasaki_item_features.npz")
print("\n[2] hasaki_item_features.npz:")
for k in feat.files:
    arr = feat[k]
    has_nan = bool(np.isnan(arr).any()) if np.issubdtype(arr.dtype, np.floating) else False
    print(f"  - {k:<22}: shape={str(arr.shape):<16} dtype={str(arr.dtype):<10} NaN={has_nan}")

seq = np.load(DATA_DIR / "phase2_sequences.npz")
print("\n[3] phase2_sequences.npz:")
for k in seq.files:
    arr = seq[k]
    print(f"  - {k:<22}: shape={str(arr.shape):<16} dtype={str(arr.dtype):<10} min={arr.min()}, max={arr.max()}")

df_neumf = pd.read_parquet(DATA_DIR / "train_user_item_neumf.parquet")
print("\n[4] train_user_item_neumf.parquet:")
print(f"  - Shape: {df_neumf.shape} | Columns: {list(df_neumf.columns)}")
for col in df_neumf.columns:
    print(f"  - {col:<18}: min={df_neumf[col].min()}, max={df_neumf[col].max()}, null={df_neumf[col].isna().sum()}")

print("\n[✓] KIỂM TRA HOÀN TẤT!")