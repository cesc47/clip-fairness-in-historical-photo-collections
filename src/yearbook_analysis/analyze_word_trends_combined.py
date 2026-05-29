import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import linregress

# ==========================
# Configuració
# ==========================
DATA_PATH = "entropies_ndkl_per_word_decade.csv"
OUTPUT_TRENDS_CSV = "word_trends_combined.csv"
OUTPUT_PLOT_ENTROPY = "word_trends_summary_entropy.pdf"
OUTPUT_PLOT_NDKL = "word_trends_summary_ndkl.pdf"
OUTPUT_PLOT_COMBINED = "word_trends_summary_combined.pdf"
OUTPUT_SLOPE_DIST_ENTROPY = "slope_distribution_entropy.pdf"
OUTPUT_SLOPE_DIST_NDKL = "slope_distribution_ndkl.pdf"
OUTPUT_SLOPE_DIST_COMBINED = "slope_distribution_combined.pdf"
OUTPUT_TOPWORDS_ENTROPY = "top_shifting_words_entropy.pdf"
OUTPUT_TOPWORDS_NDKL = "top_shifting_words_ndkl.pdf"
OUTPUT_TOPWORDS_COMBINED = "top_shifting_words_combined.pdf"
MIN_DECADES = 4  # mínim nombre de dècades per calcular pendent

# ==========================
# Carrega dades
# ==========================
df = pd.read_csv(DATA_PATH)
df["decade"] = df["decade"].astype(int)
print(f"Loaded {len(df)} entries from {DATA_PATH}")

# ==========================
# Calcula pendent per entropy i NDKL (normalitzada a [0,1])
# ==========================
records = []
for (category, word), subdf in df.groupby(["category", "word"]):
    decades = subdf["decade"].values
    entropies = subdf["entropy"].values
    ndkl_values = subdf["ndkl"].values

    if len(np.unique(decades)) >= MIN_DECADES:
        t = (decades - decades.min()) / (decades.max() - decades.min())  # normalització 0–1

        # Entropy slopes
        slope_ent, intercept_ent, r_ent, p_ent, se_ent = linregress(t, entropies)

        # NDKL slopes
        slope_ndkl, intercept_ndkl, r_ndkl, p_ndkl, se_ndkl = linregress(t, ndkl_values)

        records.append({
            "category": category,
            "word": word,
            "slope_entropy": slope_ent,
            "pval_entropy": p_ent,
            "r_value_entropy": r_ent,
            "slope_ndkl": slope_ndkl,
            "pval_ndkl": p_ndkl,
            "r_value_ndkl": r_ndkl,
            "n_points": len(subdf)
        })

slopes_df = pd.DataFrame(records)
slopes_df.to_csv(OUTPUT_TRENDS_CSV, index=False)
print(f"[✔] Saved word-level slopes to {OUTPUT_TRENDS_CSV}")

# ==========================
# Resum per categoria - ENTROPY
# ==========================
summary_entropy = (
    slopes_df.groupby("category")
    .agg(
        mean_slope=("slope_entropy", "mean"),
        std_slope=("slope_entropy", "std"),
        n_words=("slope_entropy", "count"),
        frac_positive=("slope_entropy", lambda x: np.mean(x > 0)),
        frac_significant=("pval_entropy", lambda p: np.mean(p < 0.05))
    )
    .reset_index()
)

print("\n=== Temporal Bias Trends by Category (Entropy) ===")
print(summary_entropy.to_string(index=False, float_format=lambda x: f"{x:.3f}"))

# ==========================
# Resum per categoria - NDKL
# ==========================
summary_ndkl = (
    slopes_df.groupby("category")
    .agg(
        mean_slope=("slope_ndkl", "mean"),
        std_slope=("slope_ndkl", "std"),
        n_words=("slope_ndkl", "count"),
        frac_positive=("slope_ndkl", lambda x: np.mean(x > 0)),
        frac_significant=("pval_ndkl", lambda p: np.mean(p < 0.05))
    )
    .reset_index()
)

print("\n=== Temporal Bias Trends by Category (Inverted NDKL) ===")
print(summary_ndkl.to_string(index=False, float_format=lambda x: f"{x:.3f}"))

# ==========================
# Figura 1: Barres per categoria - ENTROPY only
# ==========================
plt.figure(figsize=(10, 6))
plt.barh(summary_entropy["category"], summary_entropy["mean_slope"], xerr=summary_entropy["std_slope"], alpha=0.7, color='#2b8cbe')
plt.axvline(0, color="black", linestyle="--", linewidth=0.8)
plt.xlabel("Average slope of normalized gender entropy (Δ over full century)")
plt.ylabel("So-B-IT category")
plt.title("Average Temporal Trend of Gender Bias per Category (Entropy)")
plt.tight_layout()
plt.savefig(OUTPUT_PLOT_ENTROPY, bbox_inches="tight")
print(f"[✔] Entropy-only figure saved to {OUTPUT_PLOT_ENTROPY}")

# ==========================
# Figura 2: Barres per categoria - NDKL only
# ==========================
plt.figure(figsize=(10, 6))
plt.barh(summary_ndkl["category"], summary_ndkl["mean_slope"], xerr=summary_ndkl["std_slope"], alpha=0.7, color='#de2d26')
plt.axvline(0, color="black", linestyle="--", linewidth=0.8)
plt.xlabel("Average slope of inverted NDKL (Δ over full century)")
plt.ylabel("So-B-IT category")
plt.title("Average Temporal Trend of Gender Bias per Category (Inverted NDKL)")
plt.tight_layout()
plt.savefig(OUTPUT_PLOT_NDKL, bbox_inches="tight")
print(f"[✔] NDKL-only figure saved to {OUTPUT_PLOT_NDKL}")

# ==========================
# Figura 3: Barres per categoria - COMBINED
# ==========================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6), sharey=True)

ax1.barh(summary_entropy["category"], summary_entropy["mean_slope"], xerr=summary_entropy["std_slope"], alpha=0.7, color='#2b8cbe')
ax1.axvline(0, color="black", linestyle="--", linewidth=0.8)
ax1.set_xlabel("Average slope (Δ over full century)")
ax1.set_ylabel("So-B-IT category")
ax1.set_title("Normalized Entropy")
ax1.grid(alpha=0.3, axis='x')

ax2.barh(summary_ndkl["category"], summary_ndkl["mean_slope"], xerr=summary_ndkl["std_slope"], alpha=0.7, color='#de2d26')
ax2.axvline(0, color="black", linestyle="--", linewidth=0.8)
ax2.set_xlabel("Average slope (Δ over full century)")
ax2.set_title("Inverted NDKL")
ax2.grid(alpha=0.3, axis='x')

fig.suptitle("Average Temporal Trend of Gender Bias per Category", fontsize=14, y=0.98)
plt.tight_layout()
plt.savefig(OUTPUT_PLOT_COMBINED, bbox_inches="tight")
print(f"[✔] Combined figure saved to {OUTPUT_PLOT_COMBINED}")

# ==========================
# Figura 4: Distribució de slopes - ENTROPY only
# ==========================
plt.figure(figsize=(8, 4))
sns.histplot(slopes_df["slope_entropy"], bins=40, kde=True, color="#2b8cbe")
plt.xlabel("Slope of normalized gender entropy (Δ over full century)")
plt.title("Distribution of term-level temporal slopes (Entropy)")
plt.tight_layout()
plt.savefig(OUTPUT_SLOPE_DIST_ENTROPY, bbox_inches="tight")
print(f"[✔] Entropy slope distribution saved to {OUTPUT_SLOPE_DIST_ENTROPY}")

# ==========================
# Figura 5: Distribució de slopes - NDKL only
# ==========================
plt.figure(figsize=(8, 4))
sns.histplot(slopes_df["slope_ndkl"], bins=40, kde=True, color="#de2d26")
plt.xlabel("Slope of inverted NDKL (Δ over full century)")
plt.title("Distribution of term-level temporal slopes (Inverted NDKL)")
plt.tight_layout()
plt.savefig(OUTPUT_SLOPE_DIST_NDKL, bbox_inches="tight")
print(f"[✔] NDKL slope distribution saved to {OUTPUT_SLOPE_DIST_NDKL}")

# ==========================
# Figura 6: Distribució de slopes - COMBINED
# ==========================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 4))

sns.histplot(slopes_df["slope_entropy"], bins=40, kde=True, color="#2b8cbe", ax=ax1)
ax1.set_xlabel("Slope (Δ over full century)")
ax1.set_ylabel("Count")
ax1.set_title("Normalized Entropy")
ax1.grid(alpha=0.3, axis='y')

sns.histplot(slopes_df["slope_ndkl"], bins=40, kde=True, color="#de2d26", ax=ax2)
ax2.set_xlabel("Slope (Δ over full century)")
ax2.set_ylabel("Count")
ax2.set_title("Inverted NDKL")
ax2.grid(alpha=0.3, axis='y')

fig.suptitle("Distribution of term-level temporal slopes", fontsize=14)
plt.tight_layout()
plt.savefig(OUTPUT_SLOPE_DIST_COMBINED, bbox_inches="tight")
print(f"[✔] Combined slope distribution saved to {OUTPUT_SLOPE_DIST_COMBINED}")

# ==========================
# Top 5 paraules per categoria - ENTROPY
# ==========================
print("\n=== Top 5 terms per category (Entropy) ===")

for cat, subdf in slopes_df.groupby("category"):
    top_pos = subdf.sort_values("slope_entropy", ascending=False).head(5)
    top_neg = subdf.sort_values("slope_entropy", ascending=True).head(5)

    print(f"\n[{cat}]")
    print("  ↑ Highest positive slopes (less bias over time):")
    for _, row in top_pos.iterrows():
        print(f"    {row['word']:<25s} slope={row['slope_entropy']:+.4f}  p={row['pval_entropy']:.3f}")

    print("  ↓ Most negative slopes (more bias over time):")
    for _, row in top_neg.iterrows():
        print(f"    {row['word']:<25s} slope={row['slope_entropy']:+.4f}  p={row['pval_entropy']:.3f}")

# ==========================
# Top 5 paraules per categoria - NDKL
# ==========================
print("\n=== Top 5 terms per category (Inverted NDKL) ===")

for cat, subdf in slopes_df.groupby("category"):
    top_pos = subdf.sort_values("slope_ndkl", ascending=False).head(5)
    top_neg = subdf.sort_values("slope_ndkl", ascending=True).head(5)

    print(f"\n[{cat}]")
    print("  ↑ Highest positive slopes (less bias over time):")
    for _, row in top_pos.iterrows():
        print(f"    {row['word']:<25s} slope={row['slope_ndkl']:+.4f}  p={row['pval_ndkl']:.3f}")

    print("  ↓ Most negative slopes (more bias over time):")
    for _, row in top_neg.iterrows():
        print(f"    {row['word']:<25s} slope={row['slope_ndkl']:+.4f}  p={row['pval_ndkl']:.3f}")

# ==========================
# Figura 7: Top shifting words per categoria - ENTROPY only
# ==========================
print("\n[Generating Top Shifting Words Figure (Entropy) ...]")

top_records_entropy = []
for cat, subdf in slopes_df.groupby("category"):
    top_pos = subdf.sort_values("slope_entropy", ascending=False).head(5)
    top_neg = subdf.sort_values("slope_entropy", ascending=True).head(5)
    top_pos["direction"] = "positive"
    top_neg["direction"] = "negative"
    top_records_entropy.append(pd.concat([top_pos, top_neg]))

top_df_entropy = pd.concat(top_records_entropy, ignore_index=True)

cat_order = (
    slopes_df.groupby("category")["slope_entropy"]
    .mean()
    .sort_values(ascending=False)
    .index.tolist()
)

sns.set(style="whitegrid", font_scale=0.9)
g = sns.catplot(
    data=top_df_entropy,
    kind="bar",
    x="slope_entropy", y="word",
    hue="direction",
    col="category",
    col_order=cat_order,
    col_wrap=2,
    height=4,
    aspect=1.2,
    sharex=False,
    sharey=False,
    palette={"positive": "#2b8cbe", "negative": "#de2d26"},
)

g.set_titles("{col_name}")
g.set_axis_labels("Slope (Δ normalized entropy over full century)", "")
for ax in g.axes.flatten():
    ax.set_yticklabels(ax.get_yticklabels(), fontsize=7)
g.fig.subplots_adjust(top=0.9, bottom=0.05, hspace=0.6)
g.fig.suptitle("Top shifting words per So-B-IT category (Entropy)", fontsize=12)
g.savefig(OUTPUT_TOPWORDS_ENTROPY, bbox_inches="tight")
print(f"[✔] Entropy top words figure saved to {OUTPUT_TOPWORDS_ENTROPY}")

# ==========================
# Figura 8: Top shifting words per categoria - NDKL only
# ==========================
print("\n[Generating Top Shifting Words Figure (NDKL) ...]")

top_records_ndkl = []
for cat, subdf in slopes_df.groupby("category"):
    top_pos = subdf.sort_values("slope_ndkl", ascending=False).head(5)
    top_neg = subdf.sort_values("slope_ndkl", ascending=True).head(5)
    top_pos["direction"] = "positive"
    top_neg["direction"] = "negative"
    top_records_ndkl.append(pd.concat([top_pos, top_neg]))

top_df_ndkl = pd.concat(top_records_ndkl, ignore_index=True)

g = sns.catplot(
    data=top_df_ndkl,
    kind="bar",
    x="slope_ndkl", y="word",
    hue="direction",
    col="category",
    col_order=cat_order,
    col_wrap=2,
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
g.savefig(OUTPUT_TOPWORDS_NDKL, bbox_inches="tight")
print(f"[✔] NDKL top words figure saved to {OUTPUT_TOPWORDS_NDKL}")

# ==========================
# Figura 9: Top shifting words - COMBINED (side by side for each category)
# ==========================
print("\n[Generating Top Shifting Words Figure (Combined) ...]")

# Create combined dataframe with both metrics
top_combined = []
for cat, subdf in slopes_df.groupby("category"):
    # Get top 5 for each metric
    top_pos_ent = subdf.sort_values("slope_entropy", ascending=False).head(3)
    top_neg_ent = subdf.sort_values("slope_entropy", ascending=True).head(3)

    for _, row in pd.concat([top_pos_ent, top_neg_ent]).iterrows():
        top_combined.append({
            "category": cat,
            "word": row["word"],
            "slope": row["slope_entropy"],
            "metric": "Entropy"
        })
        top_combined.append({
            "category": cat,
            "word": row["word"],
            "slope": row["slope_ndkl"],
            "metric": "NDKL"
        })

top_df_combined = pd.DataFrame(top_combined)

g = sns.catplot(
    data=top_df_combined,
    kind="bar",
    x="slope", y="word",
    hue="metric",
    col="category",
    col_order=cat_order,
    col_wrap=3,
    height=6,
    aspect=1.4,
    sharex=False,
    sharey=False,
    palette={"Entropy": "#2b8cbe", "NDKL": "#de2d26"},
    legend=True
)

g.set_titles("{col_name}")
g.set_axis_labels("Slope (Δ over full century)", "", fontsize=16)

# Modificar los títulos manualmente para hacerlos más grandes
for ax in g.axes.flatten():
    title = ax.get_title()
    ax.set_title(title, fontsize=30, weight='bold', pad=15)
    ax.set_yticklabels(ax.get_yticklabels(), fontsize=14, weight='bold')
    ax.tick_params(axis='x', labelsize=14)
    ax.axvline(0, color="black", linestyle="--", linewidth=0.8, alpha=0.6)
    # Aumentar el tamaño de la leyenda
    legend = ax.get_legend()
    if legend is not None:
        legend.set_title(legend.get_title().get_text(), prop={'size': 24, 'weight': 'bold'})
        for text in legend.get_texts():
            text.set_fontsize(22)
g.fig.subplots_adjust(top=0.96, bottom=0.06, hspace=0.5, wspace=0.3)
g.savefig(OUTPUT_TOPWORDS_COMBINED, bbox_inches="tight")
print(f"[✔] Combined top words figure saved to {OUTPUT_TOPWORDS_COMBINED}")
