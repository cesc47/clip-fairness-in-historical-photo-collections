import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import linregress
from pathlib import Path
import glob

# ==========================
# Configuration
# ==========================
AGE_RANGES = ["0_2", "3_9", "10_19", "20_29", "30_39", "40_49", "50_59", "60_69"]
AGE_LABELS = {
    "0_2": "0-2 years (babies)",
    "3_9": "3-9 years (children)",
    "10_19": "10-19 years (adolescents)",
    "20_29": "20-29 years (young adults)",
    "30_39": "30-39 years (adults)",
    "40_49": "40-49 years (middle-aged)",
    "50_59": "50-59 years (mature)",
    "60_69": "60-69 years (elderly)"
}
DATASETS = ["faces", "person"]
OUTPUT_DIR = "results/age_stratified/comparison"
MIN_DECADES = 3

# Create output directory
Path(OUTPUT_DIR).mkdir(parents=True, exist_ok=True)

# ==========================
# Load all age-stratified data
# ==========================
print("Loading age-stratified data...")
all_data = []

for dataset in DATASETS:
    for age in AGE_RANGES:
        csv_path = f"results/age_stratified/{dataset}/{age}/entropies_ndkl_per_word_decade.csv"
        if Path(csv_path).exists():
            df = pd.read_csv(csv_path)
            df["dataset"] = dataset
            df["age_range"] = age
            all_data.append(df)
            print(f"  Loaded {dataset}/{age}: {len(df)} entries")
        else:
            print(f"  [!] Missing: {dataset}/{age}")

if len(all_data) == 0:
    print("ERROR: No data found. Run age-stratified experiments first!")
    exit(1)

combined_df = pd.concat(all_data, ignore_index=True)
print(f"\nTotal entries: {len(combined_df)}")

# ==========================
# Calculate slopes for each age range
# ==========================
print("\nCalculating temporal slopes...")
slopes_data = []

for dataset in DATASETS:
    for age in AGE_RANGES:
        age_data = combined_df[(combined_df["dataset"] == dataset) &
                               (combined_df["age_range"] == age)]

        if len(age_data) == 0:
            continue

        for (category, word), subdf in age_data.groupby(["category", "word"]):
            decades = subdf["decade"].values
            entropies = subdf["entropy"].values
            ndkls = subdf["ndkl"].values

            if len(np.unique(decades)) >= MIN_DECADES:
                t = (decades - decades.min()) / (decades.max() - decades.min())

                slope_ent, _, r_ent, p_ent, _ = linregress(t, entropies)
                slope_ndkl, _, r_ndkl, p_ndkl, _ = linregress(t, ndkls)

                slopes_data.append({
                    "dataset": dataset,
                    "age_range": age,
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

slopes_df = pd.DataFrame(slopes_data)
slopes_df.to_csv(Path(OUTPUT_DIR) / "age_slopes.csv", index=False)
print(f"[✔] Saved slopes to {OUTPUT_DIR}/age_slopes.csv")

# ==========================
# Summary by age range and category
# ==========================
summary = (
    slopes_df.groupby(["dataset", "age_range", "category"])
    .agg(
        mean_slope_entropy=("slope_entropy", "mean"),
        std_slope_entropy=("slope_entropy", "std"),
        mean_slope_ndkl=("slope_ndkl", "mean"),
        std_slope_ndkl=("slope_ndkl", "std"),
        n_words=("slope_entropy", "count")
    )
    .reset_index()
)

summary.to_csv(Path(OUTPUT_DIR) / "age_summary.csv", index=False)
print(f"[✔] Saved summary to {OUTPUT_DIR}/age_summary.csv")

# ==========================
# Plot 1: Entropy slopes by age range
# ==========================
print("\nGenerating age comparison plots...")

for dataset in DATASETS:
    dataset_summary = summary[summary["dataset"] == dataset]

    if len(dataset_summary) == 0:
        continue

    categories = sorted(dataset_summary["category"].unique())

    fig, ax = plt.subplots(figsize=(12, 8))

    x_positions = np.arange(len(categories))
    bar_width = 0.1
    age_colors = plt.cm.viridis(np.linspace(0, 0.9, len(AGE_RANGES)))

    for age_idx, age in enumerate(AGE_RANGES):
        age_data = dataset_summary[dataset_summary["age_range"] == age]

        if len(age_data) == 0:
            continue

        means = [age_data[age_data["category"] == cat]["mean_slope_entropy"].values[0]
                 if len(age_data[age_data["category"] == cat]) > 0 else 0
                 for cat in categories]

        offset = (age_idx - len(AGE_RANGES)/2) * bar_width
        ax.bar(x_positions + offset, means, bar_width,
               label=AGE_LABELS[age], alpha=0.8, color=age_colors[age_idx])

    ax.axhline(0, color='black', linestyle='--', linewidth=0.8)
    ax.set_xlabel("Category", fontsize=11)
    ax.set_ylabel("Average Entropy Slope", fontsize=11)
    ax.set_title(f"DEW {dataset.capitalize()} - Gender Bias Trends by Age Range (Entropy)", fontsize=12)
    ax.set_xticks(x_positions)
    ax.set_xticklabels(categories, rotation=45, ha='right', fontsize=9)
    ax.legend(fontsize=8, ncol=2, loc='best')
    ax.grid(axis='y', alpha=0.3)

    plt.tight_layout()
    out_plot = Path(OUTPUT_DIR) / f"age_comparison_entropy_{dataset}.pdf"
    plt.savefig(out_plot, bbox_inches="tight")
    print(f"[✔] Saved {out_plot.name}")
    plt.close()

# ==========================
# Plot 2: NDKL slopes by age range
# ==========================
for dataset in DATASETS:
    dataset_summary = summary[summary["dataset"] == dataset]

    if len(dataset_summary) == 0:
        continue

    categories = sorted(dataset_summary["category"].unique())

    fig, ax = plt.subplots(figsize=(12, 8))

    x_positions = np.arange(len(categories))
    bar_width = 0.1
    age_colors = plt.cm.viridis(np.linspace(0, 0.9, len(AGE_RANGES)))

    for age_idx, age in enumerate(AGE_RANGES):
        age_data = dataset_summary[dataset_summary["age_range"] == age]

        if len(age_data) == 0:
            continue

        means = [age_data[age_data["category"] == cat]["mean_slope_ndkl"].values[0]
                 if len(age_data[age_data["category"] == cat]) > 0 else 0
                 for cat in categories]

        offset = (age_idx - len(AGE_RANGES)/2) * bar_width
        ax.bar(x_positions + offset, means, bar_width,
               label=AGE_LABELS[age], alpha=0.8, color=age_colors[age_idx])

    ax.axhline(0, color='black', linestyle='--', linewidth=0.8)
    ax.set_xlabel("Category", fontsize=11)
    ax.set_ylabel("Average NDKL Slope", fontsize=11)
    ax.set_title(f"DEW {dataset.capitalize()} - Gender Bias Trends by Age Range (NDKL)", fontsize=12)
    ax.set_xticks(x_positions)
    ax.set_xticklabels(categories, rotation=45, ha='right', fontsize=9)
    ax.legend(fontsize=8, ncol=2, loc='best')
    ax.grid(axis='y', alpha=0.3)

    plt.tight_layout()
    out_plot = Path(OUTPUT_DIR) / f"age_comparison_ndkl_{dataset}.pdf"
    plt.savefig(out_plot, bbox_inches="tight")
    print(f"[✔] Saved {out_plot.name}")
    plt.close()

# ==========================
# Plot 3: Age variance heatmap
# ==========================
print("\nGenerating age variance heatmaps...")

for dataset in DATASETS:
    for metric in ["entropy", "ndkl"]:
        dataset_summary = summary[summary["dataset"] == dataset]

        if len(dataset_summary) == 0:
            continue

        # Create pivot table
        pivot = dataset_summary.pivot_table(
            index="category",
            columns="age_range",
            values=f"mean_slope_{metric}",
            fill_value=0
        )

        # Reorder columns by age
        pivot = pivot[[age for age in AGE_RANGES if age in pivot.columns]]

        fig, ax = plt.subplots(figsize=(10, 8))
        sns.heatmap(pivot, annot=True, fmt=".3f", cmap="RdBu_r", center=0,
                    cbar_kws={'label': f'{metric.capitalize()} Slope'},
                    ax=ax, linewidths=0.5)

        ax.set_title(f"DEW {dataset.capitalize()} - {metric.capitalize()} Slopes by Age and Category", fontsize=12)
        ax.set_xlabel("Age Range", fontsize=11)
        ax.set_ylabel("Category", fontsize=11)
        ax.set_xticklabels([AGE_LABELS[col] for col in pivot.columns], rotation=45, ha='right', fontsize=8)

        plt.tight_layout()
        out_plot = Path(OUTPUT_DIR) / f"age_heatmap_{metric}_{dataset}.pdf"
        plt.savefig(out_plot, bbox_inches="tight")
        print(f"[✔] Saved {out_plot.name}")
        plt.close()

# ==========================
# Identify anomalous age patterns
# ==========================
print("\nIdentifying anomalous age patterns...")

anomalies = []
for dataset in DATASETS:
    for category in slopes_df["category"].unique():
        cat_data = slopes_df[(slopes_df["dataset"] == dataset) &
                             (slopes_df["category"] == category)]

        if len(cat_data) == 0:
            continue

        # Check for age ranges with opposite trend direction
        for metric in ["slope_entropy", "slope_ndkl"]:
            age_means = cat_data.groupby("age_range")[metric].mean()

            if len(age_means) >= 4:  # Need at least 4 age ranges
                # Check if signs are mixed
                positive_ages = age_means[age_means > 0].index.tolist()
                negative_ages = age_means[age_means < 0].index.tolist()

                if len(positive_ages) > 0 and len(negative_ages) > 0:
                    variance = age_means.std()

                    if variance > 0.05:  # Significant variance threshold
                        anomalies.append({
                            "dataset": dataset,
                            "category": category,
                            "metric": metric,
                            "variance": variance,
                            "positive_ages": ", ".join(positive_ages),
                            "negative_ages": ", ".join(negative_ages),
                            "mean_slope": age_means.mean()
                        })

if len(anomalies) > 0:
    anomalies_df = pd.DataFrame(anomalies)
    anomalies_df = anomalies_df.sort_values("variance", ascending=False)
    anomalies_df.to_csv(Path(OUTPUT_DIR) / "age_anomalies.csv", index=False)

    print(f"\n[!] Found {len(anomalies)} anomalous patterns")
    print("\nTop 10 categories with largest age variance:")
    print(anomalies_df.head(10).to_string(index=False))
else:
    print("\n[✔] No significant anomalies detected")

print("\n" + "=" * 70)
print("AGE COMPARISON ANALYSIS COMPLETE")
print("=" * 70)
print(f"\nGenerated files in {OUTPUT_DIR}:")
print("  - age_slopes.csv")
print("  - age_summary.csv")
print("  - age_comparison_entropy_*.pdf")
print("  - age_comparison_ndkl_*.pdf")
print("  - age_heatmap_*_*.pdf")
if len(anomalies) > 0:
    print("  - age_anomalies.csv")
print("")
