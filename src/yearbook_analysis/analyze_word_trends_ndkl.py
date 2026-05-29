import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import linregress

# ==========================
# Configuració
# ==========================
DATA_PATH = "entropies_ndkl_per_word_decade.csv"
OUTPUT_TRENDS_CSV = "word_trends_ndkl.csv"
OUTPUT_PLOT = "word_trends_summary_ndkl.pdf"
OUTPUT_SLOPE_DIST = "slope_distribution_ndkl.pdf"
OUTPUT_TOPWORDS = "top_shifting_words_ndkl.pdf"
MIN_DECADES = 4  # mínim nombre de dècades per calcular pendent

# ==========================
# Carrega dades
# ==========================
df = pd.read_csv(DATA_PATH)
df["decade"] = df["decade"].astype(int)
print(f"Loaded {len(df)} entries from {DATA_PATH}")

# ==========================
# Calcula pendent (normalitzada a [0,1])
# ==========================
records = []
for (category, word), subdf in df.groupby(["category", "word"]):
    decades = subdf["decade"].values
    ndkl_values = subdf["ndkl"].values

    if len(np.unique(decades)) >= MIN_DECADES:
        t = (decades - decades.min()) / (decades.max() - decades.min())  # normalització 0–1
        slope, intercept, r, p, se = linregress(t, ndkl_values)
        records.append({
            "category": category,
            "word": word,
            "slope": slope,
            "pval": p,
            "r_value": r,
            "n_points": len(subdf)
        })

slopes_df = pd.DataFrame(records)
slopes_df.to_csv(OUTPUT_TRENDS_CSV, index=False)
print(f"[✔] Saved word-level slopes to {OUTPUT_TRENDS_CSV}")

# ==========================
# Resum per categoria
# ==========================
summary = (
    slopes_df.groupby("category")
    .agg(
        mean_slope=("slope", "mean"),
        std_slope=("slope", "std"),
        n_words=("slope", "count"),
        frac_positive=("slope", lambda x: np.mean(x > 0)),
        frac_significant=("pval", lambda p: np.mean(p < 0.05))
    )
    .reset_index()
)

print("\n=== Temporal Bias Trends by Category (Inverted NDKL) ===")
print(summary.to_string(index=False, float_format=lambda x: f"{x:.3f}"))

# ==========================
# Figura: barres per categoria
# ==========================
plt.figure(figsize=(10, 6))
plt.barh(summary["category"], summary["mean_slope"], xerr=summary["std_slope"], alpha=0.7)
plt.axvline(0, color="black", linestyle="--", linewidth=0.8)
plt.xlabel("Average slope of inverted NDKL (Δ over full century)")
plt.ylabel("So-B-IT category")
plt.title("Average Temporal Trend of Gender Bias per Category (Inverted NDKL)")
plt.tight_layout()
plt.savefig(OUTPUT_PLOT, bbox_inches="tight")
print(f"[✔] Figure saved to {OUTPUT_PLOT}")

# ==========================
# Figura: distribució de slopes
# ==========================
plt.figure(figsize=(8, 4))
sns.histplot(slopes_df["slope"], bins=40, kde=True, color="#3182bd")
plt.xlabel("Slope of inverted NDKL (Δ over full century)")
plt.title("Distribution of term-level temporal slopes (Inverted NDKL)")
plt.tight_layout()
plt.savefig(OUTPUT_SLOPE_DIST, bbox_inches="tight")
print(f"[✔] Slope distribution saved to {OUTPUT_SLOPE_DIST}")

# ==========================
# Top 5 paraules per categoria
# ==========================
print("\n=== Top 5 terms per category (Inverted NDKL) ===")

for cat, subdf in slopes_df.groupby("category"):
    top_pos = subdf.sort_values("slope", ascending=False).head(5)
    top_neg = subdf.sort_values("slope", ascending=True).head(5)

    print(f"\n[{cat}]")
    print("  ↑ Highest positive slopes (less bias over time):")
    for _, row in top_pos.iterrows():
        print(f"    {row['word']:<25s} slope={row['slope']:+.4f}  p={row['pval']:.3f}")

    print("  ↓ Most negative slopes (more bias over time):")
    for _, row in top_neg.iterrows():
        print(f"    {row['word']:<25s} slope={row['slope']:+.4f}  p={row['pval']:.3f}")

# ==========================
# Figura: Top shifting words per categoria
# ==========================
print("\n[Generating Top Shifting Words Figure ...]")

top_records = []
for cat, subdf in slopes_df.groupby("category"):
    top_pos = subdf.sort_values("slope", ascending=False).head(5)
    top_neg = subdf.sort_values("slope", ascending=True).head(5)
    top_pos["direction"] = "positive"
    top_neg["direction"] = "negative"
    top_records.append(pd.concat([top_pos, top_neg]))

top_df = pd.concat(top_records, ignore_index=True)

cat_order = (
    slopes_df.groupby("category")["slope"]
    .mean()
    .sort_values(ascending=False)
    .index.tolist()
)

sns.set(style="whitegrid", font_scale=0.9)
g = sns.catplot(
    data=top_df,
    kind="bar",
    x="slope", y="word",
    hue="direction",
    col="category",
    col_order=cat_order,
    col_wrap=2,       # menys categories per fila
    height=4,
    aspect=1.2,
    sharex=False,
    sharey=False,
    palette={"positive": "#2b8cbe", "negative": "#de2d26"},
)

g.set_titles("{col_name}")
g.set_axis_labels("Slope (Δ inverted NDKL over full century)", "")
for ax in g.axes.flatten():
    ax.set_yticklabels(ax.get_yticklabels(), fontsize=7)
g.fig.subplots_adjust(top=0.9, bottom=0.05, hspace=0.6)
g.fig.suptitle("Top shifting words per So-B-IT category (Inverted NDKL)", fontsize=12)
g.savefig(OUTPUT_TOPWORDS, bbox_inches="tight")
print(f"[✔] Saved figure to {OUTPUT_TOPWORDS}")
