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

# Words to plot (can be customized)
SELECTED_WORDS = ["doctor", "nurse", "engineer", "teacher", "boss", "assistant", "scientist", "secretary"]

# ==========================
# Load datasets
# ==========================
print("Loading datasets...")
datasets = {}
for name, path in DATASETS.items():
    df = pd.read_csv(path)
    df["decade"] = df["decade"].astype(int)
    datasets[name] = df
    print(f"  {name}: {len(df)} entries")

# ==========================
# Aggregate by decade and category for each dataset
# ==========================
print("\nAggregating data by decade and category...")
aggregated = []

for dataset_name, df in datasets.items():
    agg = (
        df.groupby(["decade", "category"])
        .agg(
            mean_entropy=("entropy", "mean"),
            std_entropy=("entropy", "std"),
            mean_ndkl=("ndkl", "mean"),
            std_ndkl=("ndkl", "std")
        )
        .reset_index()
    )
    agg["dataset"] = dataset_name
    aggregated.append(agg)

combined_agg = pd.concat(aggregated, ignore_index=True)

# ==========================
# Plot 1: Temporal evolution by category - Entropy
# ==========================
print("\nGenerating category temporal evolution plots...")

categories = sorted(combined_agg["category"].unique())
n_cats = len(categories)
ncols = 3
nrows = (n_cats + ncols - 1) // ncols

fig, axes = plt.subplots(nrows, ncols, figsize=(15, 3 * nrows), sharex=True)
axes = axes.flatten()

for idx, category in enumerate(categories):
    ax = axes[idx]
    cat_data = combined_agg[combined_agg["category"] == category]

    for dataset in sorted(DATASETS.keys()):
        subset = cat_data[cat_data["dataset"] == dataset].sort_values("decade")
        ax.errorbar(
            subset["decade"],
            subset["mean_entropy"],
            yerr=subset["std_entropy"],
            fmt='-o', capsize=3, markersize=4, linewidth=1.5,
            label=dataset, alpha=0.8
        )

    ax.set_title(category, fontsize=10)
    ax.set_ylim(0.5, 1.0)
    ax.grid(alpha=0.3, linestyle="--", linewidth=0.5)

    if idx >= n_cats - ncols:
        ax.set_xlabel("Decade", fontsize=9)
    if idx % ncols == 0:
        ax.set_ylabel("Entropy", fontsize=9)

    if idx == 0:
        ax.legend(fontsize=8, loc='best')

# Hide extra subplots
for idx in range(n_cats, len(axes)):
    axes[idx].set_visible(False)

fig.suptitle("Temporal Evolution of Gender Bias (Entropy) by Category\nComparison Across Datasets", fontsize=13)
plt.tight_layout()

out_plot = Path(OUTPUT_DIR) / "temporal_evolution_entropy_by_category.pdf"
plt.savefig(out_plot, bbox_inches="tight")
print(f"[✔] Saved entropy evolution by category to {out_plot}")
plt.close()

# ==========================
# Plot 2: Temporal evolution by category - NDKL
# ==========================
fig, axes = plt.subplots(nrows, ncols, figsize=(15, 3 * nrows), sharex=True)
axes = axes.flatten()

for idx, category in enumerate(categories):
    ax = axes[idx]
    cat_data = combined_agg[combined_agg["category"] == category]

    for dataset in sorted(DATASETS.keys()):
        subset = cat_data[cat_data["dataset"] == dataset].sort_values("decade")
        ax.errorbar(
            subset["decade"],
            subset["mean_ndkl"],
            yerr=subset["std_ndkl"],
            fmt='-o', capsize=3, markersize=4, linewidth=1.5,
            label=dataset, alpha=0.8
        )

    ax.set_title(category, fontsize=10)
    ax.set_ylim(0.5, 1.0)
    ax.grid(alpha=0.3, linestyle="--", linewidth=0.5)

    if idx >= n_cats - ncols:
        ax.set_xlabel("Decade", fontsize=9)
    if idx % ncols == 0:
        ax.set_ylabel("NDKL", fontsize=9)

    if idx == 0:
        ax.legend(fontsize=8, loc='best')

# Hide extra subplots
for idx in range(n_cats, len(axes)):
    axes[idx].set_visible(False)

fig.suptitle("Temporal Evolution of Gender Bias (NDKL) by Category\nComparison Across Datasets", fontsize=13)
plt.tight_layout()

out_plot = Path(OUTPUT_DIR) / "temporal_evolution_ndkl_by_category.pdf"
plt.savefig(out_plot, bbox_inches="tight")
print(f"[✔] Saved NDKL evolution by category to {out_plot}")
plt.close()

# ==========================
# Plot 3: Selected words comparison
# ==========================
print("\nGenerating selected words comparison plots...")

# Aggregate selected words across all datasets
word_data = []
for dataset_name, df in datasets.items():
    for word in SELECTED_WORDS:
        word_df = df[df["word"] == word].copy()
        if len(word_df) > 0:
            word_agg = (
                word_df.groupby("decade")
                .agg(
                    mean_entropy=("entropy", "mean"),
                    std_entropy=("entropy", "std"),
                    mean_ndkl=("ndkl", "mean"),
                    std_ndkl=("ndkl", "std")
                )
                .reset_index()
            )
            word_agg["word"] = word
            word_agg["dataset"] = dataset_name
            word_data.append(word_agg)

if len(word_data) > 0:
    combined_words = pd.concat(word_data, ignore_index=True)

    # Plot entropy for selected words
    n_words = len(SELECTED_WORDS)
    ncols_words = 4
    nrows_words = (n_words + ncols_words - 1) // ncols_words

    fig, axes = plt.subplots(nrows_words, ncols_words, figsize=(16, 3 * nrows_words), sharex=True)
    axes = axes.flatten()

    for idx, word in enumerate(SELECTED_WORDS):
        ax = axes[idx]
        word_subset = combined_words[combined_words["word"] == word]

        if len(word_subset) > 0:
            for dataset in sorted(DATASETS.keys()):
                ds_subset = word_subset[word_subset["dataset"] == dataset].sort_values("decade")
                if len(ds_subset) > 0:
                    ax.errorbar(
                        ds_subset["decade"],
                        ds_subset["mean_entropy"],
                        yerr=ds_subset["std_entropy"],
                        fmt='-o', capsize=3, markersize=4, linewidth=1.5,
                        label=dataset, alpha=0.8
                    )

        ax.set_title(f'"{word}"', fontsize=10)
        # Fixed ylim from 0 to 1 to ensure all points are visible
        ax.set_ylim(0, 1)
        ax.grid(alpha=0.3, linestyle="--", linewidth=0.5)

        if idx >= n_words - ncols_words:
            ax.set_xlabel("Decade", fontsize=9)
        if idx % ncols_words == 0:
            ax.set_ylabel("Entropy", fontsize=9)

        if idx == 0:
            ax.legend(fontsize=7, loc='best')

    # Hide extra subplots
    for idx in range(n_words, len(axes)):
        axes[idx].set_visible(False)

    fig.suptitle("Temporal Evolution of Selected Words (Entropy)\nComparison Across Datasets", fontsize=13)
    plt.tight_layout()

    out_plot = Path(OUTPUT_DIR) / "temporal_evolution_selected_words_entropy.pdf"
    plt.savefig(out_plot, bbox_inches="tight")
    print(f"[✔] Saved selected words entropy evolution to {out_plot}")
    plt.close()

    # Plot NDKL for selected words
    fig, axes = plt.subplots(nrows_words, ncols_words, figsize=(16, 3 * nrows_words), sharex=True)
    axes = axes.flatten()

    for idx, word in enumerate(SELECTED_WORDS):
        ax = axes[idx]
        word_subset = combined_words[combined_words["word"] == word]

        if len(word_subset) > 0:
            for dataset in sorted(DATASETS.keys()):
                ds_subset = word_subset[word_subset["dataset"] == dataset].sort_values("decade")
                if len(ds_subset) > 0:
                    ax.errorbar(
                        ds_subset["decade"],
                        ds_subset["mean_ndkl"],
                        yerr=ds_subset["std_ndkl"],
                        fmt='-o', capsize=3, markersize=4, linewidth=1.5,
                        label=dataset, alpha=0.8
                    )

        ax.set_title(f'"{word}"', fontsize=10)
        # Fixed ylim from 0 to 1 to ensure all points are visible
        ax.set_ylim(0, 1)
        ax.grid(alpha=0.3, linestyle="--", linewidth=0.5)

        if idx >= n_words - ncols_words:
            ax.set_xlabel("Decade", fontsize=9)
        if idx % ncols_words == 0:
            ax.set_ylabel("NDKL", fontsize=9)

        if idx == 0:
            ax.legend(fontsize=7, loc='best')

    # Hide extra subplots
    for idx in range(n_words, len(axes)):
        axes[idx].set_visible(False)

    fig.suptitle("Temporal Evolution of Selected Words (NDKL)\nComparison Across Datasets", fontsize=13)
    plt.tight_layout()

    out_plot = Path(OUTPUT_DIR) / "temporal_evolution_selected_words_ndkl.pdf"
    plt.savefig(out_plot, bbox_inches="tight")
    print(f"[✔] Saved selected words NDKL evolution to {out_plot}")
    plt.close()

else:
    print("[!] No data found for selected words")

print("\n" + "=" * 60)
print("COMPARATIVE TEMPORAL EVOLUTION PLOTS COMPLETE")
print("=" * 60)
print(f"\nAll plots saved to: {OUTPUT_DIR}")
