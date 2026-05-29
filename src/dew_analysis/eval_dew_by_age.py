import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent / "dataloaders"))
sys.path.insert(0, str(Path(__file__).parent.parent / "core"))

import torch, numpy as np, pandas as pd, random
from tqdm import tqdm
import matplotlib.pyplot as plt
from dew_age_dataloader import DEWAgeDataset
from eval_So_B_IT import compute_text_embeddings
from embedding_cache import compute_image_embeddings_cached, get_cache_key
import open_clip, json, os
from pathlib import Path
import copy

# ==========================
# Command-line arguments
# ==========================
if len(sys.argv) < 3:
    print("Usage: python eval_dew_by_age.py <dataset_type> <age_range>")
    print("  dataset_type: 'faces' or 'person'")
    print("  age_range: '0_2', '3_9', '10_19', '20_29', '30_39', '40_49', '50_59', '60_69'")
    print("Example: python eval_dew_by_age.py faces 20_29")
    sys.exit(1)

DATASET_TYPE = sys.argv[1]  # 'faces' or 'person'
AGE_RANGE = sys.argv[2]  # e.g., '20_29'

# ==========================
# Configuration
# ==========================
ROOT = f"dew_census_crops/{DATASET_TYPE}"
DECADES = [1930, 1940, 1950, 1960, 1970, 1980, 1990, 2000]
SAMPLES_PER_GENDER = 500  # Reduced from 1000 due to age stratification
BOOTSTRAP_RUNS = 10  # Reduced from 15 to speed up
K = 100
BATCH_SIZE = 128
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
OUTPUT_DIR = f"results/age_stratified/{DATASET_TYPE}/{AGE_RANGE}"

# ==========================
# Functions
# ==========================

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
    import pandas as pd
    results = []
    gender_names = ['Male', 'Female']

    gender_labels = np.array([gender_names[dataset[i]['gender']] for i in range(len(dataset))])

    total_steps = np.sum([len(words) for _, words in taxonomy.items()])
    progress_bar = tqdm(total=total_steps, desc="Computing detailed gender entropy & NDKL", leave=False)

    for category, words in taxonomy.items():
        for word in words:
            text_features = text_embeddings[word].cpu()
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


# ==========================
# Main execution
# ==========================
if __name__ == "__main__":
    print("=" * 70)
    print(f"DEW {DATASET_TYPE.upper()} - AGE RANGE: {AGE_RANGE}")
    print("=" * 70)

    # Create output directory
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Load CLIP model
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
        print(f"\n=== Decade {decade}s, Age {AGE_RANGE} ===")
        base_dataset = DEWAgeDataset(ROOT, decade=decade, age_range=AGE_RANGE, transform=preprocess)

        if len(base_dataset) < 2 * SAMPLES_PER_GENDER:
            print(f"Skipping {decade} (not enough samples: {len(base_dataset)})")
            continue

        for run in range(BOOTSTRAP_RUNS):
            print(f"Bootstrap run {run+1}/{BOOTSTRAP_RUNS}")
            dataset = subsample_gender(base_dataset, SAMPLES_PER_GENDER, seed=run + decade)

            # Use cached embeddings if available
            cache_key = get_cache_key(
                dataset_name=f"dew_{DATASET_TYPE}",
                decade=decade,
                age_range=AGE_RANGE,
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
            df_details["age_range"] = AGE_RANGE
            detailed_results.append(df_details)

    if len(detailed_results) == 0:
        print("\n[!] No data collected. Exiting.")
        sys.exit(0)

    full_df = pd.concat(detailed_results, ignore_index=True)
    out_path = Path(OUTPUT_DIR) / "entropies_ndkl_per_word_decade.csv"
    full_df.to_csv(out_path, index=False)
    print(f"\n[✔] Detailed entropies and NDKL saved to {out_path.resolve()}")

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

    # Save summary plot
    if len(summary) > 0:
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))

        decades_sorted = sorted(summary["decade"].unique())

        # Entropy plot
        for cat in summary["category"].unique():
            subset = summary[summary["category"] == cat].sort_values("decade")
            axes[0].errorbar(
                subset["decade"],
                subset["mean_entropy"],
                yerr=subset["std_entropy"],
                fmt='-o', capsize=4, markersize=4, linewidth=1.5, label=cat
            )

        axes[0].set_xlabel("Decade")
        axes[0].set_ylabel("Normalized Gender Entropy")
        axes[0].set_title(f"Age {AGE_RANGE} - Entropy Trends")
        axes[0].set_xticks(decades_sorted)
        axes[0].set_ylim(0.5, 1.0)
        axes[0].grid(alpha=0.3)
        axes[0].legend(fontsize=7, ncol=2)

        # NDKL plot
        for cat in summary["category"].unique():
            subset = summary[summary["category"] == cat].sort_values("decade")
            axes[1].errorbar(
                subset["decade"],
                subset["mean_ndkl"],
                yerr=subset["std_ndkl"],
                fmt='-o', capsize=4, markersize=4, linewidth=1.5, label=cat
            )

        axes[1].set_xlabel("Decade")
        axes[1].set_ylabel("Inverted NDKL")
        axes[1].set_title(f"Age {AGE_RANGE} - NDKL Trends")
        axes[1].set_xticks(decades_sorted)
        axes[1].set_ylim(0.5, 1.0)
        axes[1].grid(alpha=0.3)
        axes[1].legend(fontsize=7, ncol=2)

        plt.tight_layout()
        out_plot = Path(OUTPUT_DIR) / f"gender_bias_trends_age_{AGE_RANGE}.pdf"
        plt.savefig(out_plot, bbox_inches="tight")
        print(f"[✔] Trends plot saved to {out_plot.resolve()}")
        plt.close()

    print("\n" + "=" * 70)
    print(f"AGE-STRATIFIED ANALYSIS COMPLETE: {AGE_RANGE}")
    print("=" * 70)
