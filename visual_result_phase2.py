import time
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# CẤU HÌNH TRỰC QUAN HÓA KẾT QUẢ LUẬN VĂN (BƯỚC 05_VISUAL)

try:
    BASE_DIR = Path(__file__).resolve().parent
except NameError:
    BASE_DIR = Path.cwd()

PIPELINE_DIR = BASE_DIR / "output" / "recommendation_model"
TRAIN_DIR    = PIPELINE_DIR / "03_train"
TUNE_DIR     = PIPELINE_DIR / "04_tune"
VISUAL_DIR   = PIPELINE_DIR / "05_visual"
VISUAL_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial", "Helvetica"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["axes.edgecolor"] = "#333333"
plt.rcParams["axes.linewidth"] = 0.8

SHORT_LABELS = [
    "1. Baseline\n(Phase 1)",
    "1B. Baseline\n+ AutoCalib",
    "2A. Hybrid\nNeural CDR",
    "2B. Hybrid\n+ Calib (Mặc định)",
    "2B-AutoTuned\n(Đề xuất cuối)",
]


def print_step(msg):
    print(f"\n[{time.strftime('%H:%M:%S')}] {msg}")



# HÌNH 1: SO SÁNH ĐỘ CHÍNH XÁC XẾP HẠNG (RECALL@K & NDCG@K) TRÊN 2 TẬP KIỂM THỬ

def plot_fig1_accuracy(df_main, df_glob, out_path):
    fig, axes = plt.subplots(1, 2, figsize=(16, 6.4), dpi=300)
    fig.suptitle(
        "HÌNH 1. ĐỐI CHIẾU ĐỘ CHÍNH XÁC XẾP HẠNG CỦA 5 MÔ HÌNH TRÊN HAI KỊCH BẢN KIỂM THỬ",
        fontsize=13.5, fontweight="bold", y=0.98
    )

    datasets = [
        (df_main, "A. Tập Test Chính theo trình tự thời gian (45.000 users)", 0.63),
        (df_glob, "B. Tập Kiểm chứng mốc toàn cục 15/02/2020 (4.996 users)", 0.58),
    ]
    metrics_acc = ["Recall@10", "NDCG@10", "Recall@20", "NDCG@20"]
    bar_colors_acc = ["#5DADE2", "#85C1E9", "#1F618D", "#16A085"]

    x = np.arange(len(SHORT_LABELS))
    width = 0.19

    for ax, (df_cur, title, ylim_top) in zip(axes, datasets):
        for idx, (m_col, b_col) in enumerate(zip(metrics_acc, bar_colors_acc)):
            offset = (idx - 1.5) * width
            bars = ax.bar(
                x + offset, df_cur[m_col], width=width, label=m_col,
                color=b_col, edgecolor="black", linewidth=0.45, zorder=3
            )
            if m_col in ["Recall@20", "NDCG@20"]:
                for bar in bars:
                    h = bar.get_height()
                    ax.text(
                        bar.get_x() + bar.get_width() / 2.0, h + 0.006,
                        f"{h:.4f}", ha="center", va="bottom", fontsize=7.2,
                        fontweight="bold" if m_col == "Recall@20" else "normal"
                    )

        r20_base = df_cur.loc[0, "Recall@20"]
        r20_best = df_cur.loc[4, "Recall@20"]
        gain_pct = (r20_best - r20_base) / r20_base * 100.0
        ax.annotate(
            f"+{gain_pct:.2f}% Recall@20\nso với Baseline 1",
            xy=(4 + 0.5 * width, r20_best + 0.028),
            xytext=(2.15, ylim_top - 0.075),
            arrowprops=dict(arrowstyle="->", color="#C0392B", lw=1.4, connectionstyle="arc3,rad=-0.12"),
            fontsize=8.8, fontweight="bold", color="#C0392B",
            bbox=dict(boxstyle="round,pad=0.32", fc="#FDEDEC", ec="#C0392B", lw=0.8)
        )

        ax.set_title(title, fontsize=11, fontweight="bold", pad=10)
        ax.set_xticks(x)
        ax.set_xticklabels(SHORT_LABELS, fontsize=8.8)
        ax.set_ylabel("Giá trị chỉ số (0 - 1)", fontsize=9.5)
        ax.set_ylim(0, ylim_top)
        ax.grid(axis="y", linestyle="--", alpha=0.45, zorder=0)
        ax.legend(loc="upper left", ncol=2, fontsize=8.5, frameon=True)

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.savefig(out_path, dpi=300)
    plt.close(fig)



# HÌNH 2: CÂN BẰNG ĐA MỤC TIÊU — ĐỘ LỆCH CALIBRATION (C_KL), ĐỘ PHỦ & POP BIAS

def plot_fig2_fairness_diversity(df_main, out_path):
    fig, axes = plt.subplots(1, 2, figsize=(16, 6.4), dpi=300)
    fig.suptitle(
        "HÌNH 2. HIỆU QUẢ HIỆU CHỈNH PHÂN PHỐI (C_KL), ĐỘ PHỦ DANH MỤC & KHỬ THIÊN LỆCH ĐỘ PHỔ BIẾN",
        fontsize=13.5, fontweight="bold", y=0.98
    )

    x = np.arange(len(SHORT_LABELS))
    ax = axes[0]
    w2 = 0.34
    b_macro = ax.bar(
        x - w2 / 2, df_main["C_KL_Macro@20"], width=w2,
        label="C_KL_Macro@20 (6 nhóm lớn)", color="#F39C12", edgecolor="black", linewidth=0.5, zorder=3
    )
    b_cell = ax.bar(
        x + w2 / 2, df_main["C_KL_Cell18@20"], width=w2,
        label="C_KL_Cell18@20 (18 phân khúc chi tiết)", color="#E74C3C", edgecolor="black", linewidth=0.5, zorder=3
    )
    for bars in [b_macro, b_cell]:
        for bar in bars:
            h = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2.0, h + 0.022,
                f"{h:.4f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold"
            )

    ckl_base = df_main.loc[0, "C_KL_Cell18@20"]
    ckl_best = df_main.loc[4, "C_KL_Cell18@20"]
    drop_pct = (ckl_base - ckl_best) / ckl_base * 100.0
    ax.annotate(
        f"Giảm -{drop_pct:.2f}% độ lệch\nC_KL_Cell18@20",
        xy=(4 + w2 / 2, ckl_best + 0.075),
        xytext=(2.35, 1.25),
        arrowprops=dict(arrowstyle="->", color="#16A085", lw=1.4, connectionstyle="arc3,rad=-0.15"),
        fontsize=8.8, fontweight="bold", color="#117864",
        bbox=dict(boxstyle="round,pad=0.32", fc="#E8F8F5", ec="#16A085", lw=0.8)
    )

    ax.set_title("A. Độ lệch phân phối danh mục C_KL@20 (Càng thấp càng công bằng)", fontsize=11, fontweight="bold", pad=10)
    ax.set_xticks(x)
    ax.set_xticklabels(SHORT_LABELS, fontsize=8.8)
    ax.set_ylabel("Phân kỳ Kullback-Leibler hiệu chỉnh (C_KL)", fontsize=9.5)
    ax.set_ylim(0, 1.68)
    ax.grid(axis="y", linestyle="--", alpha=0.45, zorder=0)
    ax.legend(loc="upper right", fontsize=8.5, frameon=True)

    ax = axes[1]
    b_arp = ax.bar(
        x, df_main["ARP@20 (x100)"], width=0.46,
        label="ARP@20 (x100) — Thiên lệch độ phổ biến (Thấp = Ít thiên vị)",
        color="#9B59B6", alpha=0.85, edgecolor="black", linewidth=0.5, zorder=3
    )
    for bar in b_arp:
        h = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2.0, h + 0.012,
            f"{h:.4f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#6C3483"
        )

    ax_twin = ax.twinx()
    ax_twin.plot(
        x, df_main["Coverage@20 (%)"], color="#16A085", marker="o",
        linewidth=2.5, markersize=8, label="Coverage@20 (%) — Độ phủ danh mục (Cao = Đa dạng)", zorder=5
    )
    for xi, cov in zip(x, df_main["Coverage@20 (%)"]):
        ax_twin.text(
            xi, cov + 0.35, f"{cov:.2f}%", ha="center", va="bottom",
            fontsize=8.2, fontweight="bold", color="#0E6251"
        )

    ax.set_title("B. Độ phủ danh mục (Coverage@20) & Khử thiên lệch phổ biến (ARP@20)", fontsize=11, fontweight="bold", pad=10)
    ax.set_xticks(x)
    ax.set_xticklabels(SHORT_LABELS, fontsize=8.8)
    ax.set_ylabel("ARP@20 (x100)", fontsize=9.5, color="#6C3483")
    ax_twin.set_ylabel("Coverage@20 (%)", fontsize=9.5, color="#0E6251")
    ax.set_ylim(0, 0.68)
    ax_twin.set_ylim(92.0, 101.8)
    ax.grid(axis="y", linestyle="--", alpha=0.45, zorder=0)

    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax_twin.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, loc="upper left", fontsize=8.0, frameon=True)

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.savefig(out_path, dpi=300)
    plt.close(fig)



# HÌNH 3: BIỂU ĐỒ RADAR ĐA CHIỀU & ĐIỂM TỔNG HỢP COMPOSITE SCORE (THANG 100)

def plot_fig3_radar_composite(df_main, df_glob, out_path):
    fig = plt.figure(figsize=(16, 6.5), dpi=300)
    fig.suptitle(
        "HÌNH 3. ĐÁNH GIÁ TỔNG HỢP ĐA TIÊU CHÍ (RADAR 5 TRỤC & COMPOSITE SCORE THANG 100)",
        fontsize=13.5, fontweight="bold", y=0.98
    )

    ax_radar = fig.add_subplot(1, 2, 1, polar=True)
    radar_categories = [
        "Độ chính xác\n(Accuracy_Idx)",
        "Độ phủ danh mục\n(Diversity_Idx)",
        "Công bằng phân phối\n(Fairness_Idx)",
        "Hiệu quả Tổng hợp\n(Overall_Score)",
        "Khử lệch C_KL\n(100 / (1 + C_KL))",
    ]
    N_cat = len(radar_categories)
    angles = np.linspace(0, 2 * np.pi, N_cat, endpoint=False).tolist()
    angles += angles[:1]

    selected_indices = [0, 1, 2, 4]
    radar_names = [
        "1. Baseline (Gốc)",
        "1B. Baseline + AutoCalib",
        "2A. Hybrid Neural CDR",
        "2B-AutoTuned (Đề xuất cuối)",
    ]
    radar_colors = ["#7F8C8D", "#3498DB", "#8E44AD", "#16A085"]

    for row_idx, r_name, r_col in zip(selected_indices, radar_names, radar_colors):
        row = df_main.iloc[row_idx]
        kl_score = 100.0 / (1.0 + row["C_KL_Cell18@20"])
        vals = [
            row["Accuracy_Idx"],
            row["Diversity_Idx"],
            row["Fairness_Idx"],
            row["Overall_Score (100)"],
            kl_score,
        ]
        vals += vals[:1]
        ax_radar.plot(angles, vals, linewidth=2.2 if row_idx == 4 else 1.7, label=r_name, color=r_col)
        if row_idx in [0, 4]:
            ax_radar.fill(angles, vals, alpha=0.14 if row_idx == 4 else 0.08, color=r_col)

    ax_radar.set_theta_offset(np.pi / 2)
    ax_radar.set_theta_direction(-1)
    ax_radar.set_thetagrids(np.degrees(angles[:-1]), radar_categories, fontsize=8.8, fontweight="bold")
    ax_radar.set_ylim(30, 105)
    ax_radar.set_yticks([40, 60, 80, 100])
    ax_radar.set_yticklabels(["40", "60", "80", "100"], fontsize=7.5, color="#555555")
    ax_radar.grid(True, linestyle="--", alpha=0.5)
    ax_radar.set_title("A. Biểu đồ mạng nhện 5 trụ cột chất lượng (Main Test)", fontsize=11, fontweight="bold", pad=18)
    ax_radar.legend(loc="lower center", bbox_to_anchor=(0.5, -0.22), ncol=2, fontsize=8.3, frameon=True)

    ax_bar = fig.add_subplot(1, 2, 2)
    x = np.arange(len(SHORT_LABELS))
    w3 = 0.35
    b_main_sc = ax_bar.bar(
        x - w3 / 2, df_main["Overall_Score (100)"], width=w3,
        label="Tập Test Chính (45.000 users)", color="#16A085", edgecolor="black", linewidth=0.5, zorder=3
    )
    b_glob_sc = ax_bar.bar(
        x + w3 / 2, df_glob["Overall_Score (100)"], width=w3,
        label="Tập Kiểm chứng mốc 15/02/2020 (4.996 users)", color="#2980B9", edgecolor="black", linewidth=0.5, zorder=3
    )

    for bars, col_txt in [(b_main_sc, "#0E6251"), (b_glob_sc, "#1B4F72")]:
        for bar in bars:
            h = bar.get_height()
            ax_bar.text(
                bar.get_x() + bar.get_width() / 2.0, h + 0.35,
                f"{h:.2f}", ha="center", va="bottom", fontsize=8.2, fontweight="bold", color=col_txt
            )

    ax_bar.set_title("B. Điểm tổng hợp đa tiêu chí Overall_Score (Thang 100)", fontsize=11, fontweight="bold", pad=12)
    ax_bar.set_xticks(x)
    ax_bar.set_xticklabels(SHORT_LABELS, fontsize=8.8)
    ax_bar.set_ylabel("Điểm tổng hợp (0 - 100)", fontsize=9.5)
    ax_bar.set_ylim(68, 92)
    ax_bar.grid(axis="y", linestyle="--", alpha=0.45, zorder=0)
    ax_bar.legend(loc="upper left", fontsize=8.6, frameon=True)

    plt.tight_layout(rect=[0, 0.04, 1, 0.94])
    plt.savefig(out_path, dpi=300)
    plt.close(fig)



# HÌNH 4: QUỸ ĐẠO TỐI ƯU HÓA BAYES (SOBOL + GP) & BIÊN PARETO 4D

def plot_fig4_bayesian_pareto(df_search, df_pareto, out_path):
    fig, axes = plt.subplots(1, 2, figsize=(16, 6.2), dpi=300)
    fig.suptitle(
        "HÌNH 4. QUÁ TRÌNH HỘI TỤ TỐI ƯU HÓA BAYES & DỊCH CHUYỂN BIÊN PARETO 4 CHIỀU",
        fontsize=13.5, fontweight="bold", y=0.98
    )

    ax = axes[0]
    for tag, col_line, label_str in [
        ("Baseline_1B", "#2980B9", "Baseline 1 -> 1B"),
        ("Proposed_2B", "#16A085", "Hybrid Neural 2A -> 2B"),
    ]:
        sub = df_search[df_search["Target_Model"] == tag].sort_values("Eval_ID")
        eval_ids = sub["Eval_ID"].values
        gains = sub["Relative_Gain_Sum"].values
        cum_best = np.maximum.accumulate(gains)

        ax.scatter(eval_ids, gains, color=col_line, alpha=0.38, s=28)
        ax.plot(eval_ids, cum_best, color=col_line, linewidth=2.4, marker="o", markersize=4, label=f"{label_str} (Đỉnh tích lũy)")

    ax.axvline(16.5, color="#C0392B", linestyle="--", linewidth=1.4, label="Ranh giới Sobol Init (16) -> Bayes Opt (24)")
    ax.set_title("A. Quỹ đạo hội tụ hàm mục tiêu Relative Gain qua 40 vòng đánh giá", fontsize=11, fontweight="bold", pad=10)
    ax.set_xlabel("Lần đánh giá siêu tham số (Eval_ID: 1..16 Sobol, 17..40 GP Bayes)", fontsize=9.2)
    ax.set_ylabel("Tổng mức cải thiện tương đối (Relative Gain Sum)", fontsize=9.2)
    ax.set_xlim(0, 41)
    ax.grid(True, linestyle="--", alpha=0.45)
    ax.legend(loc="lower right", fontsize=8.3, frameon=True)

    ax = axes[1]
    p_b1 = df_pareto[df_pareto["Target_Model"] == "Baseline_1B"]
    p_2b = df_pareto[df_pareto["Target_Model"] == "Proposed_2B"]

    ax.scatter(
        p_b1["C_KL_Cell18@20"], p_b1["Recall@20"],
        s=(p_b1["Coverage@20 (%)"] - 80) * 6 + 30,
        c="#3498DB", alpha=0.72, edgecolors="black", linewidth=0.5,
        label=f"Biên Pareto Baseline_1B ({len(p_b1)} điểm)"
    )
    ax.scatter(
        p_2b["C_KL_Cell18@20"], p_2b["Recall@20"],
        s=(p_2b["Coverage@20 (%)"] - 80) * 6 + 30,
        c="#16A085", alpha=0.72, edgecolors="black", linewidth=0.5,
        label=f"Biên Pareto Proposed_2B ({len(p_2b)} điểm)"
    )

    knee_b1 = p_b1.dropna(subset=["Utopia_Distance"]).sort_values("Utopia_Distance").iloc[0]
    knee_2b = p_2b.dropna(subset=["Utopia_Distance"]).sort_values("Utopia_Distance").iloc[0]
    pareto_shift_pct = (knee_2b["Recall@20"] - knee_b1["Recall@20"]) / knee_b1["Recall@20"] * 100.0

    ax.scatter(
        [knee_b1["C_KL_Cell18@20"]], [knee_b1["Recall@20"]],
        c="#F1C40F", edgecolors="black", marker="*", s=300, zorder=6,
        label=f"Điểm khuỷu 1B* (Rec={knee_b1['Recall@20']:.4f}, C_KL={knee_b1['C_KL_Cell18@20']:.4f})"
    )
    ax.scatter(
        [knee_2b["C_KL_Cell18@20"]], [knee_2b["Recall@20"]],
        c="#E74C3C", edgecolors="black", marker="*", s=320, zorder=6,
        label=f"Điểm khuỷu 2B* (Rec={knee_2b['Recall@20']:.4f}, C_KL={knee_2b['C_KL_Cell18@20']:.4f})"
    )

    ax.annotate(
        f"Dịch chuyển toàn bộ Biên Pareto\nlên vùng chính xác cao hơn (+{pareto_shift_pct:.1f}%)",
        xy=(knee_2b["C_KL_Cell18@20"], knee_2b["Recall@20"] - 0.008),
        xytext=(knee_b1["C_KL_Cell18@20"] + 0.08, 0.375),
        arrowprops=dict(arrowstyle="->", color="#117864", lw=1.6, connectionstyle="arc3,rad=0.18"),
        fontsize=8.6, fontweight="bold", color="#117864",
        bbox=dict(boxstyle="round,pad=0.3", fc="#E8F8F5", ec="#16A085", lw=0.8)
    )

    ax.set_title("B. Chiếu Biên Pareto 4D trên mặt phẳng Công bằng (C_KL) - Chính xác (Recall@20)", fontsize=11, fontweight="bold", pad=10)
    ax.set_xlabel("C_KL_Cell18@20 trên Validation (Càng trái càng công bằng)", fontsize=9.2)
    ax.set_ylabel("Recall@20 trên Validation (Càng cao càng chính xác)", fontsize=9.2)
    ax.grid(True, linestyle="--", alpha=0.45)
    ax.legend(loc="lower right", fontsize=8.0, frameon=True)

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.savefig(out_path, dpi=300)
    plt.close(fig)



# HÌNH 5: ĐƯỜNG CONG HỘI TỤ HUẤN LUYỆN MẠNG HYBRID NEURAL CDR (TỪ BƯỚC 03_TRAIN)

def plot_fig5_training_history(hist_path, out_path):
    if not hist_path.exists():
        print(f"  [!] Bỏ qua Hình 5 vì không tìm thấy {hist_path}")
        return False

    df_hist = pd.read_csv(hist_path)
    epoch_col = "epoch" if "epoch" in df_hist.columns else df_hist.columns[0]
    epochs = df_hist[epoch_col].values

    fig, axes = plt.subplots(1, 2, figsize=(15, 5.6), dpi=300)
    fig.suptitle(
        "HÌNH 5. QUÁ TRÌNH HỘI TỤ HUẤN LUYỆN MẠNG HYBRID NEURAL CDR (BƯỚC 03_TRAIN)",
        fontsize=13.5, fontweight="bold", y=0.98
    )

    ax = axes[0]
    loss_cols = [c for c in df_hist.columns if "loss" in c.lower()]
    for c in loss_cols:
        ax.plot(epochs, df_hist[c], marker="o", linewidth=2.2, label=c)
    ax.set_title("A. Hàm mất mát huấn luyện (Training Loss) qua các Epoch", fontsize=11, fontweight="bold")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.grid(True, linestyle="--", alpha=0.45)
    if loss_cols:
        ax.legend(fontsize=9)

    ax = axes[1]
    val_cols = [c for c in df_hist.columns if any(k in c.lower() for k in ["recall", "ndcg", "val"])]
    for c in val_cols:
        ax.plot(epochs, df_hist[c], marker="s", linewidth=2.2, label=c)
    ax.set_title("B. Chất lượng xếp hạng trên tập Validation qua các Epoch", fontsize=11, fontweight="bold")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Giá trị chỉ số")
    ax.grid(True, linestyle="--", alpha=0.45)
    if val_cols:
        ax.legend(fontsize=9)

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.savefig(out_path, dpi=300)
    plt.close(fig)
    return True


def main():
    print_step("KHỞI ĐỘNG BƯỚC 05_VISUAL: XUẤT TRỌN BỘ BIỂU ĐỒ KHOA HỌC (300 DPI)")

    main_csv = TUNE_DIR / "final_tuned_comparison.csv"
    glob_csv = TUNE_DIR / "final_tuned_global_comparison.csv"
    search_csv = TUNE_DIR / "bayesian_search_history.csv"
    pareto_csv = TUNE_DIR / "pareto_frontier_configs.csv"

    for p in [main_csv, glob_csv, search_csv, pareto_csv]:
        if not p.exists():
            raise FileNotFoundError(f"Thiếu tệp đầu vào {p}. Vui lòng chạy bước 04_tune trước!")

    df_main = pd.read_csv(main_csv)
    df_glob = pd.read_csv(glob_csv)
    df_search = pd.read_csv(search_csv)
    df_pareto = pd.read_csv(pareto_csv)

    f1 = VISUAL_DIR / "fig1_ablation_accuracy_ranking.png"
    f2 = VISUAL_DIR / "fig2_calibration_fairness_diversity.png"
    f3 = VISUAL_DIR / "fig3_multidimensional_radar_and_composite.png"
    f4 = VISUAL_DIR / "fig4_bayesian_optimization_and_pareto_4d.png"
    f5 = VISUAL_DIR / "fig5_training_convergence.png"

    plot_fig1_accuracy(df_main, df_glob, f1)
    print(f"  [✓] Đã xuất: {f1.name}")

    plot_fig2_fairness_diversity(df_main, f2)
    print(f"  [✓] Đã xuất: {f2.name}")

    plot_fig3_radar_composite(df_main, df_glob, f3)
    print(f"  [✓] Đã xuất: {f3.name}")

    plot_fig4_bayesian_pareto(df_search, df_pareto, f4)
    print(f"  [✓] Đã xuất: {f4.name}")

    if plot_fig5_training_history(TRAIN_DIR / "training_history.csv", f5):
        print(f"  [✓] Đã xuất: {f5.name}")

    print(f"\n[★] Hoàn tất toàn bộ pipeline 5 bước! Toàn bộ biểu đồ 300 DPI lưu tại: {VISUAL_DIR}")


if __name__ == "__main__":
    main()