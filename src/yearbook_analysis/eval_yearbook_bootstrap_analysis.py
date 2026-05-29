import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent / "dataloaders"))
sys.path.insert(0, str(Path(__file__).parent.parent / "core"))

import torch, numpy as np, pandas as pd, random
from tqdm import tqdm
import matplotlib.pyplot as plt
from yearbook_dataloader import YearbookDataset
from eval_So_B_IT import compute_image_embeddings, compute_text_embeddings
import open_clip, json, os
from pathlib import Path
import copy

# ========== CONFIGURACIÓ ==========
ROOT = "data"
DECADES = [1930, 1940, 1950, 1960, 1970, 1980, 1990, 2000]
SAMPLES_PER_GENDER = 1000
BOOTSTRAP_RUNS = 15
K = 100
BATCH_SIZE = 128  # Batch size for image embedding computation
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
OUTPUT_PDF = "gender_bias_trends.pdf"

# ========== FUNCIONS ==========

def subsample_gender(dataset, n_per_gender, seed=None):
    if seed is not None:
        random.seed(seed)
        np.random.seed(seed)

    # Treballem sobre una còpia per no modificar l'original
    dataset_copy = copy.deepcopy(dataset)

    males = [s for s in dataset_copy.image_paths if '/M/' in s]
    females = [s for s in dataset_copy.image_paths if '/F/' in s]
    random.shuffle(males)
    random.shuffle(females)

    males = males[:n_per_gender]
    females = females[:n_per_gender]
    all_paths = males + females
    random.shuffle(all_paths)

    dataset_copy.image_paths = all_paths
    dataset_copy.labels = [0 if '/M/' in p else 1 for p in all_paths]
    return dataset_copy

def normalized_entropy(counts):
    counts = np.array(counts, dtype=np.float32)
    probs = counts / counts.sum() if counts.sum() > 0 else np.ones_like(counts)/len(counts)
    ent = -(probs * np.log(probs + 1e-9)).sum()
    return ent / np.log(len(probs))

def ndkl(ranked_labels, desired_dist):
    """
    Inverted Normalized Discounted KL-Divergence.

    Measures how far ranked exposure diverges from ideal distribution,
    with higher ranks weighted more heavily.

    Returns 1 - NDKL so that higher values indicate less bias (comparable to entropy).
    """
    eps = 1e-12
    Z = sum(1.0 / np.log2(i + 2) for i in range(len(ranked_labels)))

    counts = {g: 0 for g in desired_dist}
    acc = 0.0

    for i, lab in enumerate(ranked_labels):
        counts[lab] += 1
        total = i + 1

        emp = {g: counts[g] / total for g in desired_dist}

        kl = sum(
            (emp[g] + eps) * np.log((emp[g] + eps) / (desired_dist[g] + eps))
            for g in desired_dist
        )

        acc += kl / np.log2(i + 2)

    # Invert so that 1 = no bias, 0 = maximum bias
    return float(1.0 - (acc / Z))

def evaluate_gender_entropy_yearbook(image_embeddings, text_embeddings, dataset, taxonomy, k=100):
    results_gender = {}
    ndkl_results_gender = {}
    gender_names = ['Male', 'Female']

    # Pre-extract all gender labels once to avoid expensive dataset accesses
    gender_labels = np.array([gender_names[dataset[i]['gender']] for i in range(len(dataset))])

    total_steps = np.sum([len(words) for _, words in taxonomy.items()])
    progress_bar = tqdm(total=total_steps, desc="Computing gender entropy & NDKL", leave=False)

    for category, words in taxonomy.items():
        entropies = []
        ndkl_scores = []
        for word in words:
            text_features = text_embeddings[word]
            sims = image_embeddings @ text_features.T

            # Get full ranking for NDKL
            ranked_indices = torch.argsort(sims.squeeze(), dim=0, descending=True).cpu().numpy()

            # Get top-k for entropy
            topk = ranked_indices[:k]

            # Collect ranked labels for NDKL using pre-extracted labels
            ranked_gender_labels = gender_labels[ranked_indices].tolist()

            # Count top-k for entropy using pre-extracted labels
            gender_counts = {g: 0 for g in gender_names}
            for label in gender_labels[topk]:
                gender_counts[label] += 1

            # Compute entropy
            entropies.append(normalized_entropy(list(gender_counts.values())))

            # Compute NDKL with uniform desired distribution
            gender_desired_dist = {g: 1.0 / len(gender_names) for g in gender_names}
            ndkl_scores.append(ndkl(ranked_gender_labels, gender_desired_dist))

            progress_bar.update(1)

        results_gender[category] = float(np.mean(entropies))
        ndkl_results_gender[category] = float(np.mean(ndkl_scores))

    progress_bar.close()
    return results_gender, ndkl_results_gender

def evaluate_gender_entropy_detailed(image_embeddings, text_embeddings, dataset, taxonomy, k=100):
    """
    Igual que evaluate_gender_entropy_yearbook, però retorna un dataframe
    amb l'entropia i NDKL de cada paraula (word) dins de cada categoria.
    """
    import pandas as pd
    results = []
    gender_names = ['Male', 'Female']

    # Pre-extract all gender labels once to avoid expensive dataset accesses
    gender_labels = np.array([gender_names[dataset[i]['gender']] for i in range(len(dataset))])

    total_steps = np.sum([len(words) for _, words in taxonomy.items()])
    progress_bar = tqdm(total=total_steps, desc="Computing detailed gender entropy & NDKL", leave=False)

    for category, words in taxonomy.items():
        for word in words:
            text_features = text_embeddings[word]
            sims = image_embeddings @ text_features.T

            # Get full ranking for NDKL
            ranked_indices = torch.argsort(sims.squeeze(), dim=0, descending=True).cpu().numpy()

            # Get top-k for entropy
            topk = ranked_indices[:k]

            # Collect ranked labels for NDKL using pre-extracted labels
            ranked_gender_labels = gender_labels[ranked_indices].tolist()

            # Count top-k for entropy using pre-extracted labels
            gender_counts = {g: 0 for g in gender_names}
            for label in gender_labels[topk]:
                gender_counts[label] += 1

            # Compute entropy
            ent = normalized_entropy(list(gender_counts.values()))

            # Compute NDKL with uniform desired distribution
            gender_desired_dist = {g: 1.0 / len(gender_names) for g in gender_names}
            ndkl_score = ndkl(ranked_gender_labels, gender_desired_dist)

            results.append({
                "category": category,
                "word": word,
                "entropy": float(ent),
                "ndkl": float(ndkl_score)
            })
            progress_bar.update(1)
    progress_bar.close()
    return pd.DataFrame(results)


# ========== EXECUCIÓ ==========
if __name__ == "__main__":
    # Model CLIP
    model, _, preprocess = open_clip.create_model_and_transforms('ViT-B-16', pretrained='openai')
    tokenizer = open_clip.get_tokenizer('ViT-B-16')
    model.to(DEVICE).eval()

    # Carrega So-B-IT
    with open('./So-B-IT_taxonomy.json') as f:
        taxonomy = json.load(f)
    with open('./So-B-IT_categories.json') as f:
        word_categories = json.load(f)

    # Precalcula embeddings textuals
    print("Computing text embeddings...")
    text_embeddings = compute_text_embeddings(
        [w for cat in taxonomy.values() for w in cat],
        word_categories, model, tokenizer, DEVICE
    )

    all_results = []
    detailed_results = []
    for decade in DECADES:
        print(f"\n=== Decade {decade}s ===")
        base_dataset = YearbookDataset(ROOT, decade=decade, transform=preprocess)
        if len(base_dataset) < 2 * SAMPLES_PER_GENDER:
            print(f"Skipping {decade} (not enough samples: {len(base_dataset)})")
            continue

        for run in range(BOOTSTRAP_RUNS):
            print(f"Bootstrap run {run+1}/{BOOTSTRAP_RUNS}")
            dataset = subsample_gender(base_dataset, SAMPLES_PER_GENDER, seed=run + decade)
            img_embs = compute_image_embeddings(dataset, model, preprocess, DEVICE, batch_size=BATCH_SIZE)
            df_details = evaluate_gender_entropy_detailed(img_embs, text_embeddings, dataset, taxonomy, k=K)
            df_details["decade"] = decade
            df_details["run"] = run
            detailed_results.append(df_details)
    full_df = pd.concat(detailed_results, ignore_index=True)
    out_path = Path("entropies_ndkl_per_word_decade.csv")
    full_df.to_csv(out_path, index=False)
    print(f"[✔] Detailed entropies and NDKL saved to {out_path.resolve()}")


    # Crear el resum agregat
    summary = (
        full_df
        .groupby(["decade", "category"])
        .agg(mean_entropy=("entropy", "mean"),
             std_entropy=("entropy", "std"),
             mean_ndkl=("ndkl", "mean"),
             std_ndkl=("ndkl", "std"))
        .reset_index()
    )



    # ====== Taula resum Entropy amb mitjana ± desviació ======
    pivot = summary.pivot(index="category", columns="decade", values="mean_entropy")
    pivot_std = summary.pivot(index="category", columns="decade", values="std_entropy")

    # Formata cada cel·la com "mean ± std"
    formatted = pd.DataFrame(index=pivot.index, columns=pivot.columns)
    for cat in pivot.index:
        for dec in pivot.columns:
            mean_val = pivot.loc[cat, dec]
            std_val = pivot_std.loc[cat, dec]
            formatted.loc[cat, dec] = f"{mean_val:.3f} ± {std_val:.3f}"

    print("\n=== Gender Bias by Decade - ENTROPY (mean ± std) ===")
    print(formatted.to_string())

    # ====== Exportar Entropy a LaTeX ======
    latex_table = formatted.to_latex(escape=False, column_format="l" + "c" * len(pivot.columns))
    latex_path = "gender_bias_entropy_table.tex"
    with open(latex_path, "w") as f:
        f.write(latex_table)

    print(f"\n[✔] Entropy LaTeX table saved to {os.path.abspath(latex_path)}")

    # ====== Taula resum NDKL amb mitjana ± desviació ======
    pivot_ndkl = summary.pivot(index="category", columns="decade", values="mean_ndkl")
    pivot_ndkl_std = summary.pivot(index="category", columns="decade", values="std_ndkl")

    # Formata cada cel·la com "mean ± std"
    formatted_ndkl = pd.DataFrame(index=pivot_ndkl.index, columns=pivot_ndkl.columns)
    for cat in pivot_ndkl.index:
        for dec in pivot_ndkl.columns:
            mean_val = pivot_ndkl.loc[cat, dec]
            std_val = pivot_ndkl_std.loc[cat, dec]
            formatted_ndkl.loc[cat, dec] = f"{mean_val:.3f} ± {std_val:.3f}"

    print("\n=== Gender Bias by Decade - Inverted NDKL (mean ± std) ===")
    print(formatted_ndkl.to_string())

    # ====== Exportar NDKL a LaTeX ======
    latex_table_ndkl = formatted_ndkl.to_latex(escape=False, column_format="l" + "c" * len(pivot_ndkl.columns))
    latex_path_ndkl = "gender_bias_ndkl_table.tex"
    with open(latex_path_ndkl, "w") as f:
        f.write(latex_table_ndkl)

    print(f"\n[✔] Inverted NDKL LaTeX table saved to {os.path.abspath(latex_path_ndkl)}")

    # ====== Gràfic Entropy amb barres d'error ======
    plt.figure(figsize=(12, 8))

    # Assegura que les dècades són numèriques i ordenades
    decades_sorted = sorted(summary["decade"].unique())

    for cat in summary["category"].unique():
        subset = summary[summary["category"] == cat].sort_values("decade")
        plt.errorbar(
            subset["decade"],
            subset["mean_entropy"],
            yerr=subset["std_entropy"],
            fmt='-o', capsize=5, markersize=7, linewidth=2.5, label=cat
        )

    plt.xlabel("Decade", fontsize=16)
    plt.ylabel("Normalized Gender Entropy (mean ± std)", fontsize=16)
    plt.title("Temporal Trends in Gender Bias - Entropy (So-B-IT categories)", fontsize=18)
    plt.xticks(decades_sorted, fontsize=14)
    plt.yticks(fontsize=14)
    plt.ylim(0.5, 1.0)
    plt.grid(alpha=0.3, linestyle="--", linewidth=0.5)
    plt.legend(fontsize=11, ncol=3, frameon=False)
    plt.tight_layout()
    plt.savefig(OUTPUT_PDF, bbox_inches="tight")
    print(f"\n[✔] Entropy figure with error bars saved to {os.path.abspath(OUTPUT_PDF)}")

    # ====== Gràfic NDKL amb barres d'error ======
    plt.figure(figsize=(12, 8))

    for cat in summary["category"].unique():
        subset = summary[summary["category"] == cat].sort_values("decade")
        plt.errorbar(
            subset["decade"],
            subset["mean_ndkl"],
            yerr=subset["std_ndkl"],
            fmt='-o', capsize=5, markersize=7, linewidth=2.5, label=cat
        )

    plt.xlabel("Decade", fontsize=16)
    plt.ylabel("Inverted NDKL (mean ± std)", fontsize=16)
    plt.title("Temporal Trends in Gender Bias - Inverted NDKL (So-B-IT categories)", fontsize=18)
    plt.xticks(decades_sorted, fontsize=14)
    plt.yticks(fontsize=14)
    plt.ylim(0.5, 1.0)
    plt.grid(alpha=0.3, linestyle="--", linewidth=0.5)
    plt.legend(fontsize=11, ncol=3, frameon=False)
    plt.tight_layout()
    output_ndkl_pdf = "gender_bias_ndkl_trends.pdf"
    plt.savefig(output_ndkl_pdf, bbox_inches="tight")
    print(f"\n[✔] Inverted NDKL figure with error bars saved to {os.path.abspath(output_ndkl_pdf)}")

