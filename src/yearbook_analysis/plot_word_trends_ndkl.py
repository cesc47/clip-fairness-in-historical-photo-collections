# plot_word_trends_ndkl.py
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# ==========================
# Configuració
# ==========================
DATA_PATH = "entropies_ndkl_per_word_decade.csv"
WORDS_TO_PLOT = ["housekeeper", "caretaker", "library assistant", "telephone operator",
                 "butcher", "janitor", "teacher", "nurse"]
OUTPUT_PDF = "selected_word_trends_ndkl.pdf"

# ==========================
# Carrega dades
# ==========================
df = pd.read_csv(DATA_PATH)
df["decade"] = df["decade"].astype(int)

# ==========================
# Subset de paraules
# ==========================
subset = df[df["word"].isin(WORDS_TO_PLOT)]

# ==========================
# Figura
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
    sns.lineplot(data=sub, x="decade", y="ndkl", hue="category",
                 marker="o", ax=ax, legend=False)
    ax.set_title(word)
    ax.set_xlabel("Decade")
    ax.set_ylabel("Inverted NDKL")
    ax.set_ylim(0, 1)
    ax.grid(alpha=0.3)

# Eliminar subplots buits
for j in range(i + 1, len(axes)):
    fig.delaxes(axes[j])

fig.suptitle("Temporal evolution of gender bias for selected terms (Inverted NDKL)", fontsize=12)
plt.tight_layout()
plt.subplots_adjust(top=0.9)
plt.savefig(OUTPUT_PDF, bbox_inches="tight")
print(f"[✔] Saved figure to {OUTPUT_PDF}")
