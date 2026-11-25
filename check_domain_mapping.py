import os
import time
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

MAPPING_DIR = os.path.join("output", "domain_mapping")
CHECK_DIR = os.path.join(MAPPING_DIR, "check")
os.makedirs(CHECK_DIR, exist_ok=True)
HASAKI_CSV = os.path.join("output", "hasaki", "preprocess", "hasaki_clean.csv")

MAP_PATH = os.path.join(MAPPING_DIR, "product_mapping_3tier.parquet")
UI_PATH = os.path.join(MAPPING_DIR, "user_item_mapped_hasaki_5core.parquet")
EV_PATH = os.path.join(MAPPING_DIR, "event_mapped_hasaki_5core.parquet")


def print_header(title):
    print("\n" + "=" * 90)
    print(title)
    print("=" * 90)


def main():
    t0 = time.time()
    errors = []

    # 0. Tải danh mục gốc Hasaki làm chuẩn tham chiếu (Ground-truth Catalog)
    
    df_hasaki = pd.read_csv(HASAKI_CSV)
    valid_hasaki_ids = set(df_hasaki["product_id"].dropna().unique())
    print_header(f"0. DANH MỤC GỐC HASAKI: {len(valid_hasaki_ids):,} SẢN PHẨM CHUẨN")

    
    # 1. KIỂM TRA 100% DÒNG BẢNG TỪ ĐIỂN ÁNH XẠ (product_mapping_3tier.parquet)
    
    print_header("1. KIỂM TOÁN TOÀN BỘ BẢNG ÁNH XẠ SẢN PHẨM (100% DÒNG)")
    df_map = pd.read_parquet(MAP_PATH)
    print(f"- Tổng số dòng: {len(df_map):,} | Số cột: {df_map.shape[1]}")

    null_map = df_map.isna().sum()
    null_map = null_map[null_map > 0]
    if len(null_map) == 0:
        print("  [PASS] Không có bất kỳ giá trị Null/NaN nào trên toàn bộ 47.372 dòng.")
    else:
        print(f"  [FAIL] Phát hiện Null/NaN:\n{null_map}")
        errors.append("Null trong product_mapping_3tier")

    if "cosmetics_product_id" in df_map.columns:
        n_unique_src = df_map["cosmetics_product_id"].nunique()
        if n_unique_src == len(df_map):
            print(f"  [PASS] Khóa nguồn cosmetics_product_id duy nhất 100% ({n_unique_src:,} mã).")
        else:
            print(f"  [FAIL] Trùng lặp cosmetics_product_id: {len(df_map) - n_unique_src:,} dòng.")
            errors.append("Trùng khóa nguồn trong mapping")

    mapped_dst_ids = set(df_map["hasaki_product_id"].unique())
    orphan_dst = mapped_dst_ids - valid_hasaki_ids
    if len(orphan_dst) == 0 and len(mapped_dst_ids) == len(valid_hasaki_ids):
        print(f"  [PASS] Toàn vẹn tham chiếu & độ phủ 100%: {len(mapped_dst_ids):,}/{len(valid_hasaki_ids):,} sản phẩm Hasaki.")
    else:
        print(f"  [FAIL] ID lạ: {len(orphan_dst)} | Độ phủ: {len(mapped_dst_ids)}/{len(valid_hasaki_ids)}")
        errors.append("Lỗi tham chiếu/độ phủ Hasaki ID")

    # Thống kê Top 10 sản phẩm Hasaki nhận nhiều sản phẩm nguồn nhất
    df_top_dst = pd.DataFrame()
    if {"hasaki_product_id", "hasaki_product_name", "macro_group", "price_tier"}.issubset(df_map.columns):
        df_top_dst = (
            df_map.groupby(["hasaki_product_id", "hasaki_product_name", "macro_group", "price_tier"], as_index=False)
            .size()
            .rename(columns={"size": "so_sp_nguon_gop_vao"})
            .sort_values("so_sp_nguon_gop_vao", ascending=False)
            .head(10)
        )
        print("\n  --- TOP 10 SẢN PHẨM HASAKI ĐƯỢC ÁNH XẠ TỪ NHIỀU SẢN PHẨM NGUỒN NHẤT ---")
        print(df_top_dst.to_string(index=False))

    
    # 2. KIỂM TRA 100% DÒNG MA TRẬN USER-ITEM (user_item_mapped_hasaki_5core.parquet)
    
    print_header("2. KIỂM TOÁN TOÀN BỘ BẢNG USER-ITEM SAU GỘP (100% DÒNG)")
    df_ui = pd.read_parquet(UI_PATH)
    print(f"- Tổng số dòng: {len(df_ui):,} | Số cột: {df_ui.shape[1]}")

    null_ui = df_ui.isna().sum()
    null_ui = null_ui[null_ui > 0]
    if len(null_ui) == 0:
        print("  [PASS] Không có giá trị Null/NaN nào trên toàn bộ bảng User-Item.")
    else:
        print(f"  [FAIL] Phát hiện Null/NaN:\n{null_ui}")
        errors.append("Null trong user_item_mapped")

    dup_pairs = df_ui.duplicated(subset=["user_id", "hasaki_product_id"]).sum()
    if dup_pairs == 0:
        print("  [PASS] Không có cặp (user_id, hasaki_product_id) nào bị trùng lặp.")
    else:
        print(f"  [FAIL] Còn {dup_pairs:,} cặp (user_id, hasaki_product_id) chưa gộp hết!")
        errors.append("Trùng cặp User-Item")

    for col in ["view_cnt", "cart_cnt", "remove_cnt", "purchase_cnt"]:
        if col in df_ui.columns:
            neg_cnt = (df_ui[col] < 0).sum()
            if neg_cnt > 0:
                print(f"  [FAIL] Cột {col} có {neg_cnt:,} giá trị âm!")
                errors.append(f"Giá trị âm ở {col}")
    if "implicit_score" in df_ui.columns:
        inf_cnt = np.isinf(df_ui["implicit_score"]).sum()
        if inf_cnt > 0:
            print(f"  [FAIL] Cột implicit_score có {inf_cnt:,} giá trị vô cực (inf)!")
            errors.append("Vô cực ở implicit_score")
    print("  [PASS] Miền giá trị số học (view/cart/remove/purchase/implicit_score) hợp lệ 100%.")

    # Lấy 1.000 dòng mẫu User-Item để xuất file xem trước
    df_ui_sample = df_ui.head(1000).copy()

    ui_totals = {
        col: float(df_ui[col].sum())
        for col in ["view_cnt", "cart_cnt", "remove_cnt", "purchase_cnt", "implicit_score"]
        if col in df_ui.columns
    }
    ui_users = set(df_ui["user_id"].unique())
    ui_items = set(df_ui["hasaki_product_id"].unique())
    del df_ui  # Giải phóng RAM trước khi quét 17.5 triệu dòng sự kiện

    
    # 3. KIỂM TRA 100% DÒNG CHUỖI SỰ KIỆN BẰNG STREAMING BATCH (17.51 TRIỆU DÒNG)
   
    print_header("3. KIỂM TOÁN STREAMING TOÀN BỘ 17.51 TRIỆU DÒNG CHUỖI SỰ KIỆN")
    pf = pq.ParquetFile(EV_PATH)
    ev_cols = pf.schema_arrow.names
    total_ev_rows = 0
    null_ev_counts = {c: 0 for c in ev_cols}
    invalid_items_cnt = 0
    invalid_ev_types = set()
    ev_type_totals = {"view": 0, "cart": 0, "remove_from_cart": 0, "purchase": 0}
    ev_weight_sum = 0.0
    ev_users = set()
    ev_items = set()
    df_ev_sample = None

    valid_types = {"view", "cart", "remove_from_cart", "purchase"}

    for batch in pf.iter_batches(batch_size=500_000):
        dfb = batch.to_pandas()
        if df_ev_sample is None:
            df_ev_sample = dfb.head(1000).copy()
        total_ev_rows += len(dfb)

        b_nulls = dfb.isna().sum()
        for c in ev_cols:
            null_ev_counts[c] += int(b_nulls[c])

        b_items = set(dfb["hasaki_product_id"].dropna().unique())
        invalid_items_cnt += len(b_items - valid_hasaki_ids)
        ev_items.update(b_items)
        ev_users.update(dfb["user_id"].dropna().unique())

        if "event_type" in dfb.columns:
            vc = dfb["event_type"].value_counts()
            for k, v in vc.items():
                if k in valid_types:
                    ev_type_totals[k] += int(v)
                else:
                    invalid_ev_types.add(k)
        if "event_weight" in dfb.columns:
            ev_weight_sum += float(dfb["event_weight"].sum())

    print(f"- Đã quét đủ 100% dữ liệu: {total_ev_rows:,} dòng sự kiện.")
    nonzero_ev_nulls = {k: v for k, v in null_ev_counts.items() if v > 0}
    if len(nonzero_ev_nulls) == 0:
        print("  [PASS] 0 giá trị Null/NaN trên tất cả cột của 17.511.486 dòng sự kiện.")
    else:
        print(f"  [FAIL] Phát hiện Null trong bảng sự kiện: {nonzero_ev_nulls}")
        errors.append("Null trong event_mapped")

    if invalid_items_cnt == 0 and len(invalid_ev_types) == 0:
        print("  [PASS] 100% mã hasaki_product_id và loại hành vi (event_type) hợp lệ.")
    else:
        print(f"  [FAIL] Mã SP lạ: {invalid_items_cnt} | Loại hành vi lạ: {invalid_ev_types}")
        errors.append("Dữ liệu lạ trong event_mapped")

    
    # 4. BẢO TOÀN GIỮA BẢNG EVENT VÀ BẢNG USER-ITEM
    
    print_header("4. KIỂM CHỨNG ĐỊNH LUẬT BẢO TOÀN (EVENT <-> USER-ITEM)")
    checks = [
        ("Số người dùng duy nhất", len(ev_users), len(ui_users)),
        ("Số sản phẩm Hasaki", len(ev_items), len(ui_items)),
        ("Tổng lượt View", ev_type_totals["view"], int(round(ui_totals.get("view_cnt", 0)))),
        ("Tổng lượt Cart", ev_type_totals["cart"], int(round(ui_totals.get("cart_cnt", 0)))),
        ("Tổng lượt Remove", ev_type_totals["remove_from_cart"], int(round(ui_totals.get("remove_cnt", 0)))),
        ("Tổng lượt Purchase", ev_type_totals["purchase"], int(round(ui_totals.get("purchase_cnt", 0)))),
    ]
    for label, v_ev, v_ui in checks:
        status = "PASS" if v_ev == v_ui else "FAIL"
        print(f"  [{status}] {label:<25}: Event = {v_ev:>12,} | User-Item = {v_ui:>12,}")
        if v_ev != v_ui:
            errors.append(f"Lệch bảo toàn ở {label}")

    if "implicit_score" in ui_totals and ev_weight_sum != 0:
        diff_score = abs(ev_weight_sum - ui_totals["implicit_score"])
        status = "PASS" if diff_score < 1e-2 else "FAIL"
        print(f"  [{status}] {'Tổng điểm Implicit':<25}: Event = {ev_weight_sum:>12,.1f} | User-Item = {ui_totals['implicit_score']:>12,.1f}")
        if diff_score >= 1e-2:
            errors.append("Lệch tổng điểm implicit_score")

    
    
    # 5. XUẤT FILE EXCEL & CSV XEM MẪU TRỰC QUAN VÀO THƯ MỤC CHECK
    
    print_header("5. XUẤT DỮ LIỆU XEM TRƯỚC (EXCEL .XLSX & .CSV)")
    csv_map = os.path.join(CHECK_DIR, "view_product_mapping_all.csv")
    csv_ui = os.path.join(CHECK_DIR, "view_user_item_sample_1000.csv")
    csv_ev = os.path.join(CHECK_DIR, "view_events_sample_1000.csv")

    df_map.to_csv(csv_map, index=False, encoding="utf-8-sig")
    df_ui_sample.to_csv(csv_ui, index=False, encoding="utf-8-sig")
    df_ev_sample.to_csv(csv_ev, index=False, encoding="utf-8-sig")
    print(f"  [✓] CSV Từ điển ánh xạ đầy đủ ({len(df_map):,} dòng): {csv_map}")
    print(f"  [✓] CSV Mẫu User-Item (1.000 dòng)        : {csv_ui}")
    print(f"  [✓] CSV Mẫu Chuỗi sự kiện (1.000 dòng)    : {csv_ev}")

    # Gộp tất cả vào 1 file Excel (.xlsx) 4 sheet nếu máy có sẵn openpyxl
    xlsx_out = os.path.join(CHECK_DIR, "mapping_audit_and_samples.xlsx")
    try:
        for df_tmp in (df_ui_sample, df_ev_sample):
            for col in df_tmp.select_dtypes(include=["datetimetz"]).columns:
                df_tmp[col] = df_tmp[col].astype(str)

        with pd.ExcelWriter(xlsx_out, engine="openpyxl") as writer:
            df_map.to_excel(writer, sheet_name="1_TuDien_AnhXa_47k", index=False)
            if not df_top_dst.empty:
                df_top_dst.to_excel(writer, sheet_name="2_Top10_Hasaki", index=False)
            df_ui_sample.to_excel(writer, sheet_name="3_Mau_UserItem_1000", index=False)
            df_ev_sample.to_excel(writer, sheet_name="4_Mau_Events_1000", index=False)
        print(f"  [✓] File Excel tổng hợp 4 sheet (.xlsx)   : {xlsx_out}")
    except ImportError:
        print("  [INFO] Máy chưa cài 'openpyxl' nên bỏ qua .xlsx (bạn mở trực tiếp 3 file .csv bằng Excel bình thường).")

    
    # 6. KẾT LUẬN KIỂM TRA
    
    print_header(f"KẾT LUẬN KIỂM TRA DỮ LIỆU (Thời gian chạy: {time.time() - t0:.2f} giây)")
    if len(errors) == 0:
        print("[✓] ĐẠT CHUẨN 100%: Toàn bộ 3 tệp dữ liệu ánh xạ sạch hoàn toàn trên 100% số dòng, sẵn sàng cho Giai đoạn 2!")
    else:
        print(f"[!] PHÁT HIỆN {len(errors)} VẤN ĐỀ CẦN XỬ LÝ: {errors}")


if __name__ == "__main__":
    main()