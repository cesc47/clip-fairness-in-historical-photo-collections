import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent / "dataloaders"))
sys.path.insert(0, str(Path(__file__).parent.parent / "core"))

import torch, numpy as np, pandas as pd, random
from tqdm import tqdm
import matplotlib.pyplot as plt
from dew_dataloader import DEWDataset
from eval_So_B_IT import compute_text_embeddings
from embedding_cache import compute_image_embeddings_cached, get_cache_key
import open_clip, json, os
from pathlib import Path
import copy

# ========== CONFIGURACIÓ ==========
ROOT = "dew_census_crops/person"
DECADES = [1930, 1940, 1950, 1960, 1970, 1980, 1990, 2000]
SAMPLES_PER_GENDER = 1000
BOOTSTRAP_RUNS = 15
K = 100
BATCH_SIZE = 128
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
OUTPUT_DIR = "results/dew_person"

# ========== FUNCIONS ==========

def subsample_gender(dataset, n_per_gender, seed=None):
    if seed is not None:
        random.seed(seed)
        np.random.seed(seed)

    dataset_copy = copy.deepcopy(dataset)

    males = [s for s in dataset_copy.image_paths if '/Male/' in s]
    females = [s for s in dataset_copy.image_paths if '/Female/' in s]
    random.shuffle(males)
    random.shuffle(females)

    males = males[:n_per_gender]
    females = females[:n_per_gender]
    all_paths = males + females
    random.shuffle(all_paths)

    dataset_copy.image_paths = all_paths
    dataset_copy.labels = [0 if '/Male/' in p else 1 for p in all_paths]
    return dataset_copy

def normalized_entropy(counts):
    counts = np.array(counts, dtype=np.float32)
    probs = counts / counts.sum() if counts.sum() > 0 else np.ones_like(counts)/len(counts)
    ent = -(probs * np.log(probs + 1e-9)).sum()
    return ent / np.log(len(probs))

def ndkl(ranked_labels, desired_dist):
    """
    Inverted Normalized Discounted KL-Divergence.
    Returns 1 - NDKL so that higher values indicate less bias.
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

    return float(1.0 - (acc / Z))

def evaluate_gender_entropy_detailed(image_embeddings, text_embeddings, dataset, taxonomy, k=100):
    """
    Returns DataFrame with entropy and NDKL for each word in each category.
    """
    import pandas as pd
    results = []
    gender_names = ['Male', 'Female']

    gender_labels = np.array([gender_names[dataset[i]['gender']] for i in range(len(dataset))])

    total_steps = np.sum([len(words) for _, words in taxonomy.items()])
    progress_bar = tqdm(total=total_steps, desc="Computing detailed gender entropy & NDKL", leave=False)

    for category, words in taxonomy.items():
        for word in words:
            text_features = text_embeddings[word].cpu()  # Move to CPU for consistency
            sims = image_embeddings @ text_features.T

            ranked_indices = torch.argsort(sims.squeeze(), dim=0, descending=True).cpu().numpy()
            topk = ranked_indices[:k]

            ranked_gender_labels = gender_labels[ranked_indices].tolist()

            gender_counts = {g: 0 for g in gender_names}
            for label in gender_labels[topk]:
                gender_counts[label] += 1

            ent = normalized_entropy(list(gender_counts.values()))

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
    print("=" * 60)
    print("DEW CENSUS CROPS - PERSON DATASET ANALYSIS")
    print("=" * 60)

    # Model CLIP
    model, _, preprocess = open_clip.create_model_and_transforms('ViT-B-16', pretrained='openai')
    tokenizer = open_clip.get_tokenizer('ViT-B-16')
    model.to(DEVICE).eval()

    # Load So-B-IT
    with open('./So-B-IT_taxonomy.json') as f:
        taxonomy = json.load(f)
    with open('./So-B-IT_categories.json') as f:
        word_categories = json.load(f)

    # Precompute text embeddings
    print("Computing text embeddings...")
    text_embeddings = compute_text_embeddings(
        [w for cat in taxonomy.values() for w in cat],
        word_categories, model, tokenizer, DEVICE
    )

    detailed_results = []
    for decade in DECADES:
        print(f"\n=== Decade {decade}s ===")
        base_dataset = DEWDataset(ROOT, decade=decade, transform=preprocess)
        if len(base_dataset) < 2 * SAMPLES_PER_GENDER:
            print(f"Skipping {decade} (not enough samples: {len(base_dataset)})")
            continue

        for run in range(BOOTSTRAP_RUNS):
            print(f"Bootstrap run {run+1}/{BOOTSTRAP_RUNS}")
            dataset = subsample_gender(base_dataset, SAMPLES_PER_GENDER, seed=run + decade)

            # Use cached embeddings if available
            cache_key = get_cache_key(
                dataset_name="dew_person",
                decade=decade,
                gender_balanced=True,
                n_per_gender=SAMPLES_PER_GENDER
            )
            cache_key_with_run = f"{cache_key}_run{run}"

            img_embs = compute_image_embeddings_cached(
                dataset, model, preprocess, DEVICE,
                batch_size=BATCH_SIZE,
                cache_key=cache_key_with_run,
                use_cache=True
            )

            df_details = evaluate_gender_entropy_detailed(img_embs, text_embeddings, dataset, taxonomy, k=K)
            df_details["decade"] = decade
            df_details["run"] = run
            detailed_results.append(df_details)

    full_df = pd.concat(detailed_results, ignore_index=True)
    out_path = Path(OUTPUT_DIR) / "entropies_ndkl_per_word_decade.csv"
    full_df.to_csv(out_path, index=False)
    print(f"[✔] Detailed entropies and NDKL saved to {out_path.resolve()}")

    # Create summary
    summary = (
        full_df
        .groupby(["decade", "category"])
        .agg(mean_entropy=("entropy", "mean"),
             std_entropy=("entropy", "std"),
             mean_ndkl=("ndkl", "mean"),
             std_ndkl=("ndkl", "std"))
        .reset_index()
    )

    # ====== Entropy Table ======
    pivot = summary.pivot(index="category", columns="decade", values="mean_entropy")
    pivot_std = summary.pivot(index="category", columns="decade", values="std_entropy")

    formatted = pd.DataFrame(index=pivot.index, columns=pivot.columns)
    for cat in pivot.index:
        for dec in pivot.columns:
            mean_val = pivot.loc[cat, dec]
            std_val = pivot_std.loc[cat, dec]
            formatted.loc[cat, dec] = f"{mean_val:.3f} ± {std_val:.3f}"

    print("\n=== DEW Person - Gender Bias by Decade - ENTROPY (mean ± std) ===")
    print(formatted.to_string())

    latex_table = formatted.to_latex(escape=False, column_format="l" + "c" * len(pivot.columns))
    latex_path = Path(OUTPUT_DIR) / "gender_bias_entropy_table.tex"
    with open(latex_path, "w") as f:
        f.write(latex_table)
    print(f"\n[✔] Entropy LaTeX table saved to {latex_path.resolve()}")

    # ====== NDKL Table ======
    pivot_ndkl = summary.pivot(index="category", columns="decade", values="mean_ndkl")
    pivot_ndkl_std = summary.pivot(index="category", columns="decade", values="std_ndkl")

    formatted_ndkl = pd.DataFrame(index=pivot_ndkl.index, columns=pivot_ndkl.columns)
    for cat in pivot_ndkl.index:
        for dec in pivot_ndkl.columns:
            mean_val = pivot_ndkl.loc[cat, dec]
            std_val = pivot_ndkl_std.loc[cat, dec]
            formatted_ndkl.loc[cat, dec] = f"{mean_val:.3f} ± {std_val:.3f}"

    print("\n=== DEW Person - Gender Bias by Decade - Inverted NDKL (mean ± std) ===")
    print(formatted_ndkl.to_string())

    latex_table_ndkl = formatted_ndkl.to_latex(escape=False, column_format="l" + "c" * len(pivot_ndkl.columns))
    latex_path_ndkl = Path(OUTPUT_DIR) / "gender_bias_ndkl_table.tex"
    with open(latex_path_ndkl, "w") as f:
        f.write(latex_table_ndkl)
    print(f"\n[✔] Inverted NDKL LaTeX table saved to {latex_path_ndkl.resolve()}")

    # ====== Entropy Plot ======
    plt.figure(figsize=(10, 6))
    decades_sorted = sorted(summary["decade"].unique())

    for cat in summary["category"].unique():
        subset = summary[summary["category"] == cat].sort_values("decade")
        plt.errorbar(
            subset["decade"],
            subset["mean_entropy"],
            yerr=subset["std_entropy"],
            fmt='-o', capsize=4, markersize=4, linewidth=1.5, label=cat
        )

    plt.xlabel("Decade")
    plt.ylabel("Normalized Gender Entropy (mean ± std)")
    plt.title("DEW Person - Temporal Trends in Gender Bias - Entropy")
    plt.xticks(decades_sorted)
    plt.ylim(0.5, 1.0)
    plt.grid(alpha=0.3, linestyle="--", linewidth=0.5)
    plt.legend(fontsize=7, ncol=3, frameon=False)
    plt.tight_layout()
    output_entropy_pdf = Path(OUTPUT_DIR) / "gender_bias_entropy_trends.pdf"
    plt.savefig(output_entropy_pdf, bbox_inches="tight")
    print(f"\n[✔] Entropy figure saved to {output_entropy_pdf.resolve()}")

    # ====== NDKL Plot ======
    plt.figure(figsize=(10, 6))

    for cat in summary["category"].unique():
        subset = summary[summary["category"] == cat].sort_values("decade")
        plt.errorbar(
            subset["decade"],
            subset["mean_ndkl"],
            yerr=subset["std_ndkl"],
            fmt='-o', capsize=4, markersize=4, linewidth=1.5, label=cat
        )

    plt.xlabel("Decade")
    plt.ylabel("Inverted NDKL (mean ± std)")
    plt.title("DEW Person - Temporal Trends in Gender Bias - Inverted NDKL")
    plt.xticks(decades_sorted)
    plt.ylim(0.5, 1.0)
    plt.grid(alpha=0.3, linestyle="--", linewidth=0.5)
    plt.legend(fontsize=7, ncol=3, frameon=False)
    plt.tight_layout()
    output_ndkl_pdf = Path(OUTPUT_DIR) / "gender_bias_ndkl_trends.pdf"
    plt.savefig(output_ndkl_pdf, bbox_inches="tight")
    print(f"\n[✔] Inverted NDKL figure saved to {output_ndkl_pdf.resolve()}")

    print("\n" + "=" * 60)
    print("DEW PERSON ANALYSIS COMPLETE")
    print("=" * 60)
