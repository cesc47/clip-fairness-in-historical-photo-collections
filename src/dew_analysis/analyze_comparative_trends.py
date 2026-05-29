import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import linregress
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
MIN_DECADES = 4  # minimum number of decades to calculate slope

# ==========================
# Load and process data
# ==========================
print("Loading datasets...")
datasets = {}
for name, path in DATASETS.items():
    df = pd.read_csv(path)
    df["decade"] = df["decade"].astype(int)
    datasets[name] = df
    print(f"  {name}: {len(df)} entries")

# ==========================
# Calculate slopes for each dataset
# ==========================
all_slopes = []

for dataset_name, df in datasets.items():
    print(f"\nCalculating slopes for {dataset_name}...")

    for (category, word), subdf in df.groupby(["category", "word"]):
        decades = subdf["decade"].values
        entropies = subdf["entropy"].values
        ndkls = subdf["ndkl"].values

        if len(np.unique(decades)) >= MIN_DECADES:
            # Normalize time to [0,1]
            t = (decades - decades.min()) / (decades.max() - decades.min())

            # Entropy slope
            slope_ent, intercept_ent, r_ent, p_ent, se_ent = linregress(t, entropies)

            # NDKL slope
            slope_ndkl, intercept_ndkl, r_ndkl, p_ndkl, se_ndkl = linregress(t, ndkls)

            all_slopes.append({
                "dataset": dataset_name,
                "category": category,
                "word": word,
                "slope_entropy": slope_ent,
                "pval_entropy": p_ent,
                "r_entropy": r_ent,
                "slope_ndkl": slope_ndkl,
                "pval_ndkl": p_ndkl,
                "r_ndkl": r_ndkl,
                "n_points": len(subdf)
            })

slopes_df = pd.DataFrame(all_slopes)
out_path = Path(OUTPUT_DIR) / "comparative_word_trends.csv"
slopes_df.to_csv(out_path, index=False)
print(f"\n[✔] Saved comparative slopes to {out_path}")

# ==========================
# Summary by dataset and category
# ==========================
summary = (
    slopes_df.groupby(["dataset", "category"])
    .agg(
        mean_slope_entropy=("slope_entropy", "mean"),
        std_slope_entropy=("slope_entropy", "std"),
        mean_slope_ndkl=("slope_ndkl", "mean"),
        std_slope_ndkl=("slope_ndkl", "std"),
        n_words=("slope_entropy", "count"),
        frac_positive_entropy=("slope_entropy", lambda x: np.mean(x > 0)),
        frac_positive_ndkl=("slope_ndkl", lambda x: np.mean(x > 0)),
    )
    .reset_index()
)

print("\n=== Comparative Summary: Entropy Slopes ===")
pivot_ent = summary.pivot(index="category", columns="dataset", values="mean_slope_entropy")
print(pivot_ent.to_string(float_format=lambda x: f"{x:.4f}"))

print("\n=== Comparative Summary: NDKL Slopes ===")
pivot_ndkl = summary.pivot(index="category", columns="dataset", values="mean_slope_ndkl")
print(pivot_ndkl.to_string(float_format=lambda x: f"{x:.4f}"))

# Save summaries
summary.to_csv(Path(OUTPUT_DIR) / "comparative_summary.csv", index=False)
print(f"\n[✔] Saved comparative summary to {Path(OUTPUT_DIR) / 'comparative_summary.csv'}")

# ==========================
# Plot 1: Category-level comparison - Entropy
# ==========================
fig, ax = plt.subplots(figsize=(12, 8))

categories = sorted(summary["category"].unique())
datasets_list = sorted(summary["dataset"].unique())
x = np.arange(len(categories))
width = 0.25

for i, dataset in enumerate(datasets_list):
    subset = summary[summary["dataset"] == dataset].set_index("category")
    means = [subset.loc[cat, "mean_slope_entropy"] if cat in subset.index else 0 for cat in categories]
    stds = [subset.loc[cat, "std_slope_entropy"] if cat in subset.index else 0 for cat in categories]

    ax.barh(x + i * width, means, width, xerr=stds,
            label=dataset, alpha=0.8, capsize=3)

ax.axvline(0, color="black", linestyle="--", linewidth=0.8)
ax.set_yticks(x + width)
ax.set_yticklabels(categories, fontsize=9)
ax.set_xlabel("Average Entropy Slope (Δ over full time period)", fontsize=10)
ax.set_ylabel("So-B-IT Category", fontsize=10)
ax.set_title("Comparative Temporal Trends - Entropy\n(Higher = Less Bias Over Time)", fontsize=12)
ax.legend(fontsize=9)
ax.grid(axis='x', alpha=0.3)
plt.tight_layout()

out_plot = Path(OUTPUT_DIR) / "comparative_trends_entropy.pdf"
plt.savefig(out_plot, bbox_inches="tight")
print(f"[✔] Saved entropy comparison plot to {out_plot}")
plt.close()

# ==========================
# Plot 2: Category-level comparison - NDKL
# ==========================
fig, ax = plt.subplots(figsize=(12, 8))

for i, dataset in enumerate(datasets_list):
    subset = summary[summary["dataset"] == dataset].set_index("category")
    means = [subset.loc[cat, "mean_slope_ndkl"] if cat in subset.index else 0 for cat in categories]
    stds = [subset.loc[cat, "std_slope_ndkl"] if cat in subset.index else 0 for cat in categories]

    ax.barh(x + i * width, means, width, xerr=stds,
            label=dataset, alpha=0.8, capsize=3)

ax.axvline(0, color="black", linestyle="--", linewidth=0.8)
ax.set_yticks(x + width)
ax.set_yticklabels(categories, fontsize=9)
ax.set_xlabel("Average NDKL Slope (Δ over full time period)", fontsize=10)
ax.set_ylabel("So-B-IT Category", fontsize=10)
ax.set_title("Comparative Temporal Trends - Inverted NDKL\n(Higher = Less Bias Over Time)", fontsize=12)
ax.legend(fontsize=9)
ax.grid(axis='x', alpha=0.3)
plt.tight_layout()

out_plot = Path(OUTPUT_DIR) / "comparative_trends_ndkl.pdf"
plt.savefig(out_plot, bbox_inches="tight")
print(f"[✔] Saved NDKL comparison plot to {out_plot}")
plt.close()

# ==========================
# Plot 3: Slope distributions comparison
# ==========================
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Entropy slopes
for dataset in datasets_list:
    subset = slopes_df[slopes_df["dataset"] == dataset]
    axes[0].hist(subset["slope_entropy"], bins=40, alpha=0.5, label=dataset, density=True)

axes[0].axvline(0, color="black", linestyle="--", linewidth=0.8)
axes[0].set_xlabel("Entropy Slope")
axes[0].set_ylabel("Density")
axes[0].set_title("Distribution of Entropy Slopes\nAcross All Words")
axes[0].legend()
axes[0].grid(alpha=0.3)

# NDKL slopes
for dataset in datasets_list:
    subset = slopes_df[slopes_df["dataset"] == dataset]
    axes[1].hist(subset["slope_ndkl"], bins=40, alpha=0.5, label=dataset, density=True)

axes[1].axvline(0, color="black", linestyle="--", linewidth=0.8)
axes[1].set_xlabel("NDKL Slope")
axes[1].set_ylabel("Density")
axes[1].set_title("Distribution of NDKL Slopes\nAcross All Words")
axes[1].legend()
axes[1].grid(alpha=0.3)

plt.tight_layout()
out_plot = Path(OUTPUT_DIR) / "comparative_slope_distributions.pdf"
plt.savefig(out_plot, bbox_inches="tight")
print(f"[✔] Saved slope distributions to {out_plot}")
plt.close()

# ==========================
# Plot 4: Side-by-side comparison (Entropy + NDKL)
# ==========================
fig, axes = plt.subplots(1, 2, figsize=(16, 8))

# Entropy
for i, dataset in enumerate(datasets_list):
    subset = summary[summary["dataset"] == dataset].set_index("category")
    means = [subset.loc[cat, "mean_slope_entropy"] if cat in subset.index else 0 for cat in categories]
    stds = [subset.loc[cat, "std_slope_entropy"] if cat in subset.index else 0 for cat in categories]

    axes[0].barh(x + i * width, means, width, xerr=stds,
                 label=dataset, alpha=0.8, capsize=3)

axes[0].axvline(0, color="black", linestyle="--", linewidth=0.8)
axes[0].set_yticks(x + width)
axes[0].set_yticklabels(categories, fontsize=8)
axes[0].set_xlabel("Average Entropy Slope", fontsize=10)
axes[0].set_title("Entropy Trends", fontsize=11)
axes[0].legend(fontsize=8)
axes[0].grid(axis='x', alpha=0.3)

# NDKL
for i, dataset in enumerate(datasets_list):
    subset = summary[summary["dataset"] == dataset].set_index("category")
    means = [subset.loc[cat, "mean_slope_ndkl"] if cat in subset.index else 0 for cat in categories]
    stds = [subset.loc[cat, "std_slope_ndkl"] if cat in subset.index else 0 for cat in categories]

    axes[1].barh(x + i * width, means, width, xerr=stds,
                 label=dataset, alpha=0.8, capsize=3)

axes[1].axvline(0, color="black", linestyle="--", linewidth=0.8)
axes[1].set_yticks(x + width)
axes[1].set_yticklabels(categories, fontsize=8)
axes[1].set_xlabel("Average NDKL Slope", fontsize=10)
axes[1].set_title("NDKL Trends", fontsize=11)
axes[1].legend(fontsize=8)
axes[1].grid(axis='x', alpha=0.3)

fig.suptitle("Comparative Temporal Trends by Dataset", fontsize=13, y=0.98)
plt.tight_layout()

out_plot = Path(OUTPUT_DIR) / "comparative_trends_combined.pdf"
plt.savefig(out_plot, bbox_inches="tight")
print(f"[✔] Saved combined comparison plot to {out_plot}")
plt.close()

print("\n" + "=" * 60)
print("COMPARATIVE TREND ANALYSIS COMPLETE")
print("=" * 60)
print(f"\nAll results saved to: {OUTPUT_DIR}")
