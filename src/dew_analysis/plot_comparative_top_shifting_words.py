import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# ==========================
# Configuration
# ==========================
DATASETS = {
    "Yearbooks": "results/yearbooks/entropies_ndkl_per_word_decade.csv",
    "DEW Faces": "results/dew_faces/entropies_ndkl_per_word_decade.csv",
    "DEW Person": "results/dew_person/entropies_ndkl_per_word_decade.csv"
}
OUTPUT_DIR = "results/comparison"
TOP_N = 5  # Top 5 words per category per direction (positive/negative)

# ==========================
# Load comparative trends
# ==========================
print("Loading comparative trends...")
trends_path = Path(OUTPUT_DIR) / "comparative_word_trends.csv"
if not trends_path.exists():
    print(f"ERROR: {trends_path} not found. Run analyze_comparative_trends.py first!")
    exit(1)

trends_df = pd.read_csv(trends_path)
print(f"Loaded {len(trends_df)} trend records")

# ==========================
# Plot 1: Top Shifting Words - Entropy
# ==========================
print("\nGenerating top shifting words plots (Entropy)...")

categories = sorted(trends_df["category"].unique())
datasets_list = sorted(DATASETS.keys())

# Create figure with subplots for each dataset
fig, axes = plt.subplots(len(datasets_list), 1, figsize=(14, 5 * len(datasets_list)))
if len(datasets_list) == 1:
    axes = [axes]

for ax_idx, dataset in enumerate(datasets_list):
    dataset_df = trends_df[trends_df["dataset"] == dataset]

    # Collect top words per category
    top_records = []
    for cat in categories:
        cat_df = dataset_df[dataset_df["category"] == cat]
        if len(cat_df) == 0:
            continue

        # Top positive slopes
        top_pos = cat_df.nlargest(TOP_N, "slope_entropy")
        top_pos["direction"] = "Decreasing Bias"

        # Top negative slopes
        top_neg = cat_df.nsmallest(TOP_N, "slope_entropy")
        top_neg["direction"] = "Increasing Bias"

        top_records.append(pd.concat([top_pos, top_neg]))

    if len(top_records) == 0:
        continue

    plot_df = pd.concat(top_records, ignore_index=True)

    # Order categories by mean slope
    cat_order = (
        dataset_df.groupby("category")["slope_entropy"]
        .mean()
        .sort_values(ascending=False)
        .index.tolist()
    )

    # Create plot
    ax = axes[ax_idx]

    for cat_idx, cat in enumerate(cat_order):
        cat_data = plot_df[plot_df["category"] == cat]

        pos_data = cat_data[cat_data["direction"] == "Decreasing Bias"].sort_values("slope_entropy", ascending=False)
        neg_data = cat_data[cat_data["direction"] == "Increasing Bias"].sort_values("slope_entropy", ascending=True)

        y_pos = cat_idx * (TOP_N * 2 + 2)  # Space between categories

        # Plot positive slopes
        for i, (_, row) in enumerate(pos_data.iterrows()):
            y = y_pos + i
            ax.barh(y, row["slope_entropy"], color="#2b8cbe", alpha=0.8)
            ax.text(-0.01, y, row["word"], ha='right', va='center', fontsize=7)

        # Plot negative slopes
        for i, (_, row) in enumerate(neg_data.iterrows()):
            y = y_pos + TOP_N + 1 + i
            ax.barh(y, row["slope_entropy"], color="#de2d26", alpha=0.8)
            ax.text(-0.01, y, row["word"], ha='right', va='center', fontsize=7)

        # Category label
        ax.text(-0.02, y_pos + TOP_N, cat, ha='right', va='center',
                fontsize=9, fontweight='bold')

    ax.axvline(0, color='black', linestyle='--', linewidth=0.8)
    ax.set_xlabel("Entropy Slope (Δ over time period)", fontsize=10)
    ax.set_title(f"{dataset} - Top {TOP_N} Shifting Words per Category (Entropy)", fontsize=11)
    ax.set_yticks([])
    ax.grid(axis='x', alpha=0.3)

    # Legend
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor="#2b8cbe", alpha=0.8, label="Decreasing Bias (positive slope)"),
        Patch(facecolor="#de2d26", alpha=0.8, label="Increasing Bias (negative slope)")
    ]
    ax.legend(handles=legend_elements, loc='lower right', fontsize=8)

plt.tight_layout()
out_plot = Path(OUTPUT_DIR) / "top_shifting_words_entropy_by_dataset.pdf"
plt.savefig(out_plot, bbox_inches="tight")
print(f"[✔] Saved entropy top words to {out_plot}")
plt.close()

# ==========================
# Plot 2: Top Shifting Words - NDKL
# ==========================
print("\nGenerating top shifting words plots (NDKL)...")

fig, axes = plt.subplots(len(datasets_list), 1, figsize=(14, 5 * len(datasets_list)))
if len(datasets_list) == 1:
    axes = [axes]

for ax_idx, dataset in enumerate(datasets_list):
    dataset_df = trends_df[trends_df["dataset"] == dataset]

    # Collect top words per category
    top_records = []
    for cat in categories:
        cat_df = dataset_df[dataset_df["category"] == cat]
        if len(cat_df) == 0:
            continue

        # Top positive slopes
        top_pos = cat_df.nlargest(TOP_N, "slope_ndkl")
        top_pos["direction"] = "Decreasing Bias"

        # Top negative slopes
        top_neg = cat_df.nsmallest(TOP_N, "slope_ndkl")
        top_neg["direction"] = "Increasing Bias"

        top_records.append(pd.concat([top_pos, top_neg]))

    if len(top_records) == 0:
        continue

    plot_df = pd.concat(top_records, ignore_index=True)

    # Order categories by mean slope
    cat_order = (
        dataset_df.groupby("category")["slope_ndkl"]
        .mean()
        .sort_values(ascending=False)
        .index.tolist()
    )

    # Create plot
    ax = axes[ax_idx]

    for cat_idx, cat in enumerate(cat_order):
        cat_data = plot_df[plot_df["category"] == cat]

        pos_data = cat_data[cat_data["direction"] == "Decreasing Bias"].sort_values("slope_ndkl", ascending=False)
        neg_data = cat_data[cat_data["direction"] == "Increasing Bias"].sort_values("slope_ndkl", ascending=True)

        y_pos = cat_idx * (TOP_N * 2 + 2)  # Space between categories

        # Plot positive slopes
        for i, (_, row) in enumerate(pos_data.iterrows()):
            y = y_pos + i
            ax.barh(y, row["slope_ndkl"], color="#2b8cbe", alpha=0.8)
            ax.text(-0.01, y, row["word"], ha='right', va='center', fontsize=7)

        # Plot negative slopes
        for i, (_, row) in enumerate(neg_data.iterrows()):
            y = y_pos + TOP_N + 1 + i
            ax.barh(y, row["slope_ndkl"], color="#de2d26", alpha=0.8)
            ax.text(-0.01, y, row["word"], ha='right', va='center', fontsize=7)

        # Category label
        ax.text(-0.02, y_pos + TOP_N, cat, ha='right', va='center',
                fontsize=9, fontweight='bold')

    ax.axvline(0, color='black', linestyle='--', linewidth=0.8)
    ax.set_xlabel("NDKL Slope (Δ over time period)", fontsize=10)
    ax.set_title(f"{dataset} - Top {TOP_N} Shifting Words per Category (NDKL)", fontsize=11)
    ax.set_yticks([])
    ax.grid(axis='x', alpha=0.3)

    # Legend
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor="#2b8cbe", alpha=0.8, label="Decreasing Bias (positive slope)"),
        Patch(facecolor="#de2d26", alpha=0.8, label="Increasing Bias (negative slope)")
    ]
    ax.legend(handles=legend_elements, loc='lower right', fontsize=8)

plt.tight_layout()
out_plot = Path(OUTPUT_DIR) / "top_shifting_words_ndkl_by_dataset.pdf"
plt.savefig(out_plot, bbox_inches="tight")
print(f"[✔] Saved NDKL top words to {out_plot}")
plt.close()

# ==========================
# Plot 3: Side-by-side comparison of top words across datasets
# ==========================
print("\nGenerating cross-dataset top words comparison...")

# For each category, get top words from each dataset
fig, axes = plt.subplots(len(categories), 2, figsize=(16, 4 * len(categories)))
if len(categories) == 1:
    axes = axes.reshape(1, -1)

for cat_idx, cat in enumerate(categories):
    cat_trends = trends_df[trends_df["category"] == cat]

    # Entropy comparison (left column)
    ax_ent = axes[cat_idx, 0]

    for ds_idx, dataset in enumerate(datasets_list):
        ds_cat = cat_trends[cat_trends["dataset"] == dataset]
        if len(ds_cat) == 0:
            continue

        top_words = pd.concat([
            ds_cat.nlargest(3, "slope_entropy"),
            ds_cat.nsmallest(3, "slope_entropy")
        ])

        y_positions = np.arange(len(top_words)) + ds_idx * (len(top_words) + 1)
        colors = ["#2b8cbe" if s > 0 else "#de2d26" for s in top_words["slope_entropy"]]

        ax_ent.barh(y_positions, top_words["slope_entropy"], color=colors, alpha=0.7)

        for y, word in zip(y_positions, top_words["word"]):
            ax_ent.text(-0.005, y, word, ha='right', va='center', fontsize=7)

        # Dataset label
        ax_ent.text(-0.006, y_positions.mean(), dataset, ha='right', va='center',
                   fontsize=8, fontweight='bold', rotation=0)

    ax_ent.axvline(0, color='black', linestyle='--', linewidth=0.8)
    ax_ent.set_xlabel("Entropy Slope", fontsize=9)
    ax_ent.set_title(f"{cat} - Top Words (Entropy)", fontsize=10)
    ax_ent.set_yticks([])
    ax_ent.grid(axis='x', alpha=0.3)

    # NDKL comparison (right column)
    ax_ndkl = axes[cat_idx, 1]

    for ds_idx, dataset in enumerate(datasets_list):
        ds_cat = cat_trends[cat_trends["dataset"] == dataset]
        if len(ds_cat) == 0:
            continue

        top_words = pd.concat([
            ds_cat.nlargest(3, "slope_ndkl"),
            ds_cat.nsmallest(3, "slope_ndkl")
        ])

        y_positions = np.arange(len(top_words)) + ds_idx * (len(top_words) + 1)
        colors = ["#2b8cbe" if s > 0 else "#de2d26" for s in top_words["slope_ndkl"]]

        ax_ndkl.barh(y_positions, top_words["slope_ndkl"], color=colors, alpha=0.7)

        for y, word in zip(y_positions, top_words["word"]):
            ax_ndkl.text(-0.005, y, word, ha='right', va='center', fontsize=7)

        # Dataset label
        ax_ndkl.text(-0.006, y_positions.mean(), dataset, ha='right', va='center',
                    fontsize=8, fontweight='bold', rotation=0)

    ax_ndkl.axvline(0, color='black', linestyle='--', linewidth=0.8)
    ax_ndkl.set_xlabel("NDKL Slope", fontsize=9)
    ax_ndkl.set_title(f"{cat} - Top Words (NDKL)", fontsize=10)
    ax_ndkl.set_yticks([])
    ax_ndkl.grid(axis='x', alpha=0.3)

plt.tight_layout()
out_plot = Path(OUTPUT_DIR) / "top_shifting_words_cross_dataset_comparison.pdf"
plt.savefig(out_plot, bbox_inches="tight")
print(f"[✔] Saved cross-dataset comparison to {out_plot}")
plt.close()

print("\n" + "=" * 60)
print("TOP SHIFTING WORDS PLOTS COMPLETE")
print("=" * 60)
print(f"\nGenerated 3 plots in {OUTPUT_DIR}:")
print("  - top_shifting_words_entropy_by_dataset.pdf")
print("  - top_shifting_words_ndkl_by_dataset.pdf")
print("  - top_shifting_words_cross_dataset_comparison.pdf")
