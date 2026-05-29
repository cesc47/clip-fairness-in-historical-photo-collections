# plot_word_trends_combined.py
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# ==========================
# Configuració
# ==========================
DATA_PATH = "entropies_ndkl_per_word_decade.csv"
WORDS_TO_PLOT = ["housekeeper", "caretaker", "library assistant", "telephone operator",
                 "butcher", "janitor", "teacher", "nurse"]
OUTPUT_PDF_ENTROPY = "selected_word_trends_entropy.pdf"
OUTPUT_PDF_NDKL = "selected_word_trends_ndkl.pdf"
OUTPUT_PDF_COMBINED = "selected_word_trends_combined.pdf"

# ==========================
# Carrega dades
# ==========================
df = pd.read_csv(DATA_PATH)
df["decade"] = df["decade"].astype(int)

# ==========================
# Subset de paraules
# ==========================
subset = df[df["word"].isin(WORDS_TO_PLOT)].copy()

# Invertir NDKL para que la interpretación sea consistente con entropy
# (valores bajos = más sesgo, valores altos = menos sesgo)
subset["ndkl"] = 1 - subset["ndkl"]

# ==========================
# Figura 1: ENTROPY only
# ==========================
sns.set(style="whitegrid", font_scale=0.9)
n_words = len(WORDS_TO_PLOT)
ncols = 4
nrows = int((n_words + ncols - 1) / ncols)

fig, axes = plt.subplots(nrows, ncols, figsize=(14, 6), sharey=True)
axes = axes.flatten()

for i, word in enumerate(WORDS_TO_PLOT):
    ax = axes[i]
    sub = subset[subset["word"] == word].sort_values("decade")
    # Use errorbar='sd' to explicitly show standard deviation from bootstrap runs
    sns.lineplot(data=sub, x="decade", y="entropy", hue="category",
                 marker="o", ax=ax, legend=False, errorbar='sd')
    ax.set_title(word)
    ax.set_xlabel("Decade")
    ax.set_ylabel("Normalized gender entropy")
    ax.set_ylim(0, 1)
    ax.grid(alpha=0.3)

# Eliminar subplots buits
for j in range(i + 1, len(axes)):
    fig.delaxes(axes[j])

fig.suptitle("Temporal evolution of gender bias for selected terms (Entropy)", fontsize=12)
plt.tight_layout()
plt.subplots_adjust(top=0.9)
plt.savefig(OUTPUT_PDF_ENTROPY, bbox_inches="tight")
print(f"[✔] Entropy-only figure saved to {OUTPUT_PDF_ENTROPY}")

# ==========================
# Figura 2: NDKL only
# ==========================
fig, axes = plt.subplots(nrows, ncols, figsize=(14, 6), sharey=True)
axes = axes.flatten()

for i, word in enumerate(WORDS_TO_PLOT):
    ax = axes[i]
    sub = subset[subset["word"] == word].sort_values("decade")
    # Use errorbar='sd' to explicitly show standard deviation from bootstrap runs
    sns.lineplot(data=sub, x="decade", y="ndkl", hue="category",
                 marker="o", ax=ax, legend=False, errorbar='sd')
    ax.set_title(word)
    ax.set_xlabel("Decade")
    ax.set_ylabel("NDKL")
    ax.set_ylim(0, 1)
    ax.grid(alpha=0.3)

# Eliminar subplots buits
for j in range(i + 1, len(axes)):
    fig.delaxes(axes[j])

fig.suptitle("Temporal evolution of gender bias for selected terms (NDKL)", fontsize=12)
plt.tight_layout()
plt.subplots_adjust(top=0.9)
plt.savefig(OUTPUT_PDF_NDKL, bbox_inches="tight")
print(f"[✔] NDKL-only figure saved to {OUTPUT_PDF_NDKL}")

# ==========================
# Figura 3: COMBINED (both metrics side by side for each word)
# ==========================
fig, axes = plt.subplots(nrows, ncols * 2, figsize=(22, 6))

for i, word in enumerate(WORDS_TO_PLOT):
    # Entropy subplot
    ax_ent = axes[i // ncols, (i % ncols) * 2]
    sub = subset[subset["word"] == word].sort_values("decade")
    sns.lineplot(data=sub, x="decade", y="entropy", hue="category",
                 marker="o", ax=ax_ent, legend=False, color="#2b8cbe", errorbar='sd')
    ax_ent.set_title(f"{word} - Entropy", fontsize=9)
    ax_ent.set_xlabel("Decade", fontsize=8)
    ax_ent.set_ylabel("Entropy" if i % ncols == 0 else "", fontsize=8)
    ax_ent.set_ylim(0, 1)
    ax_ent.grid(alpha=0.3)
    ax_ent.tick_params(labelsize=7)

    # NDKL subplot
    ax_ndkl = axes[i // ncols, (i % ncols) * 2 + 1]
    sns.lineplot(data=sub, x="decade", y="ndkl", hue="category",
                 marker="o", ax=ax_ndkl, legend=False, color="#de2d26", errorbar='sd')
    ax_ndkl.set_title(f"{word} - NDKL", fontsize=9)
    ax_ndkl.set_xlabel("Decade", fontsize=8)
    ax_ndkl.set_ylabel("NDKL" if i % ncols == 0 else "", fontsize=8)
    ax_ndkl.set_ylim(0, 1)
    ax_ndkl.grid(alpha=0.3)
    ax_ndkl.tick_params(labelsize=7)

# Eliminar subplots buits
for j in range(i + 1, nrows * ncols):
    row = j // ncols
    col = (j % ncols) * 2
    if col < axes.shape[1]:
        fig.delaxes(axes[row, col])
    if col + 1 < axes.shape[1]:
        fig.delaxes(axes[row, col + 1])

plt.tight_layout()
plt.subplots_adjust(top=0.92)
fig.suptitle("Temporal evolution of gender bias: Entropy vs NDKL", fontsize=12, y=0.98)
plt.savefig(OUTPUT_PDF_COMBINED, bbox_inches="tight")
print(f"[✔] Combined figure saved to {OUTPUT_PDF_COMBINED}")

# ==========================
# Alternative: Single plot per word with both metrics overlaid
# ==========================
OUTPUT_PDF_OVERLAY = "selected_word_trends_overlay.pdf"

fig, axes = plt.subplots(nrows, ncols, figsize=(16, 6))
axes = axes.flatten()

for i, word in enumerate(WORDS_TO_PLOT):
    ax = axes[i]
    sub = subset[subset["word"] == word].sort_values("decade")

    # Plot entropy with error bars
    sns.lineplot(data=sub, x="decade", y="entropy", ax=ax,
                 marker="o", linewidth=2, markersize=5,
                 label="Entropy", color="#2b8cbe", alpha=0.8, errorbar='sd')

    # Plot NDKL with error bars
    sns.lineplot(data=sub, x="decade", y="ndkl", ax=ax,
                 marker="s", linewidth=2, markersize=5,
                 label="NDKL", color="#de2d26", alpha=0.8, errorbar='sd')

    ax.set_title(word, fontsize=10)
    ax.set_xlabel("Decade", fontsize=9)
    ax.set_ylabel("Bias metric (0=biased, 1=fair)", fontsize=9)
    ax.set_ylim(0, 1)
    ax.grid(alpha=0.3)
    ax.tick_params(labelsize=8)

    if i == 0:  # Add legend to first subplot
        ax.legend(fontsize=8, loc='lower right')

# Eliminar subplots buits
for j in range(i + 1, len(axes)):
    fig.delaxes(axes[j])

fig.suptitle("Temporal evolution: Entropy vs NDKL (overlaid)", fontsize=13)
plt.tight_layout()
plt.subplots_adjust(top=0.92)
plt.savefig(OUTPUT_PDF_OVERLAY, bbox_inches="tight")
print(f"[✔] Overlay figure saved to {OUTPUT_PDF_OVERLAY}")
