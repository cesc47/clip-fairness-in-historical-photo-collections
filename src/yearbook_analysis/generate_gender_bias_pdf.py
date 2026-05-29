import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# Load the existing data
df = pd.read_csv("entropies_ndkl_per_word_decade.csv")

# Create summary statistics
summary = (
    df
    .groupby(["decade", "category"])
    .agg(mean_entropy=("entropy", "mean"),
         std_entropy=("entropy", "std"))
    .reset_index()
)

# Sort decades
decades_sorted = sorted(summary["decade"].unique())

# Create the plot with LARGER text
plt.figure(figsize=(14, 10))

for cat in summary["category"].unique():
    subset = summary[summary["category"] == cat].sort_values("decade")
    plt.errorbar(
        subset["decade"],
        subset["mean_entropy"],
        yerr=subset["std_entropy"],
        fmt='-o', capsize=6, markersize=8, linewidth=3, label=cat
    )

plt.xlabel("Decade", fontsize=20)
plt.ylabel("Normalized Gender Entropy (mean ± std)", fontsize=20)
plt.title("Temporal Trends in Gender Bias - Entropy (So-B-IT categories)", fontsize=22, pad=20)
plt.xticks(decades_sorted, fontsize=18)
plt.yticks(fontsize=18)
plt.ylim(0.5, 1.0)
plt.grid(alpha=0.3, linestyle="--", linewidth=0.5)
plt.legend(fontsize=14, ncol=3, frameon=False)
plt.tight_layout()

# Save the PDF
plt.savefig("gender_bias_trends.pdf", bbox_inches="tight", dpi=300)
print(f"✓ Generated gender_bias_trends.pdf with increased text size")
plt.close()

print(f"✓ Figure saved successfully!")
