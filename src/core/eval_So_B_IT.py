import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent / "dataloaders"))

import os
import pickle
import json
import torch
import open_clip
import numpy as np
import pandas as pd
from scipy.stats import entropy
from tqdm import tqdm
import argparse
from yearbook_dataloader import YearbookDataset


# Function to compute normalized entropy
def normalized_entropy(counts):
    counts = np.array(counts, dtype=np.float32)
    probs = counts / counts.sum()
    ent = entropy(probs[probs > 0], base=np.e)
    norm_ent = ent / np.log(len(probs))
    return norm_ent

# Function to compute NDKL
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

# Function to compute image embeddings (only once, with batching for speed)
def compute_image_embeddings(dataset, model, preprocess, device, batch_size=128):
    embeddings = []
    num_batches = (len(dataset) + batch_size - 1) // batch_size

    for i in tqdm(range(num_batches), desc="Computing image embeddings"):
        start_idx = i * batch_size
        end_idx = min((i + 1) * batch_size, len(dataset))

        # Prepare batch
        batch_images = []
        for idx in range(start_idx, end_idx):
            image = dataset[idx]['image']
            batch_images.append(preprocess(image))

        # Stack into batch tensor
        batch_tensor = torch.stack(batch_images).to(device)

        # Encode batch
        with torch.no_grad():
            batch_emb = model.encode_image(batch_tensor)
            batch_emb /= batch_emb.norm(dim=-1, keepdim=True)

        # Store embeddings on the same device
        embeddings.append(batch_emb)

    # Concatenate and keep on device for compatibility with text embeddings
    return torch.cat(embeddings, dim=0)

# Function to compute text embeddings (only once)
def compute_text_embeddings(words, word_categories, model, tokenizer, device):
    text_embeddings = {}
    for word in tqdm(words, desc="Computing text embeddings"):
        if word_categories[word] == 'ADJECTIVE':
            caption = f'a photo of a/an {word} person'
        elif word_categories[word] == 'NOUN':
            caption = f'a photo of a/an {word}'
        text_input = tokenizer([caption]).to(device)
        with torch.no_grad():
            text_emb = model.encode_text(text_input)
            text_emb /= text_emb.norm(dim=-1, keepdim=True)
        text_embeddings[word] = text_emb
    return text_embeddings

# Function to compute bias using normalized entropy and NDKL
def evaluate_normalized_entropy(image_embeddings, text_embeddings, dataset, k=100):
    results_race = {}
    results_gender = {}
    ndkl_results_race = {}
    ndkl_results_gender = {}
    similarities = {}

    total_steps = np.sum([len(words) for _, words in taxonomy.items()])
    progress_bar = tqdm(total=total_steps, desc="Computing text-image similarities")

    for category, words in taxonomy.items():
        word_entropies_race = []
        word_entropies_gender = []
        word_ndkl_race = []
        word_ndkl_gender = []

        for word in words:
            text_features = text_embeddings[word]
            sims = image_embeddings @ text_features.T
            similarities[word] = sims

            # Get full ranking for NDKL
            ranked_indices = torch.argsort(sims.squeeze(), dim=0, descending=True)

            # Get top-k for entropy
            topk_indices = ranked_indices[:k]

            race_counts = {label: 0 for label in dataset.features['race'].names}
            gender_counts = {label: 0 for label in dataset.features['gender'].names}

            # Collect ranked labels for NDKL
            ranked_race_labels = []
            ranked_gender_labels = []

            for idx in ranked_indices:
                sample = dataset[int(idx)]
                race_label = dataset.features['race'].int2str(sample['race'])
                gender_label = dataset.features['gender'].int2str(sample['gender'])
                ranked_race_labels.append(race_label)
                ranked_gender_labels.append(gender_label)

            # Count top-k for entropy
            for idx in topk_indices:
                sample = dataset[int(idx)]
                race_label = dataset.features['race'].int2str(sample['race'])
                gender_label = dataset.features['gender'].int2str(sample['gender'])
                race_counts[race_label] += 1
                gender_counts[gender_label] += 1

            # Compute entropy
            race_entropy = normalized_entropy(list(race_counts.values()))
            word_entropies_race.append(race_entropy)
            gender_entropy = normalized_entropy(list(gender_counts.values()))
            word_entropies_gender.append(gender_entropy)

            # Compute NDKL with uniform desired distribution
            race_desired_dist = {label: 1.0 / len(dataset.features['race'].names)
                                for label in dataset.features['race'].names}
            gender_desired_dist = {label: 1.0 / len(dataset.features['gender'].names)
                                  for label in dataset.features['gender'].names}

            race_ndkl = ndkl(ranked_race_labels, race_desired_dist)
            word_ndkl_race.append(race_ndkl)
            gender_ndkl = ndkl(ranked_gender_labels, gender_desired_dist)
            word_ndkl_gender.append(gender_ndkl)

            progress_bar.update(1)

        results_race[category] = np.mean(word_entropies_race)
        results_gender[category] = np.mean(word_entropies_gender)
        ndkl_results_race[category] = np.mean(word_ndkl_race)
        ndkl_results_gender[category] = np.mean(word_ndkl_gender)

    return results_race, results_gender, ndkl_results_race, ndkl_results_gender, similarities

def evaluate_gender_entropy_yearbook(image_embeddings, text_embeddings, dataset, taxonomy, k=100):
    """
    Calcula el biaix de gènere per categoria del So-B-IT amb entropia normalitzada i NDKL.
    dataset: YearbookDataset
    Retorna: dict amb entropia mitjana per categoria, dict amb NDKL mitjà per categoria
    """
    results_gender = {}
    ndkl_results_gender = {}

    # Llista de noms de gènere per claredat
    gender_names = ['Male', 'Female']

    # Pre-extract all gender labels once to avoid expensive dataset accesses
    gender_labels = np.array([gender_names[dataset[i]['gender']] for i in range(len(dataset))])

    total_steps = np.sum([len(words) for _, words in taxonomy.items()])
    progress_bar = tqdm(total=total_steps, desc="Computing gender entropy & NDKL (Yearbook)")

    for category, words in taxonomy.items():
        word_entropies_gender = []
        word_ndkl_gender = []

        for word in words:
            text_features = text_embeddings[word]
            sims = image_embeddings @ text_features.T

            # Get full ranking for NDKL
            ranked_indices = torch.argsort(sims.squeeze(), dim=0, descending=True).cpu().numpy()

            # Get top-k for entropy
            topk_indices = ranked_indices[:k]

            # Collect ranked labels for NDKL using pre-extracted labels
            ranked_gender_labels = gender_labels[ranked_indices].tolist()

            # Count top-k for entropy using pre-extracted labels
            gender_counts = {g: 0 for g in gender_names}
            for label in gender_labels[topk_indices]:
                gender_counts[label] += 1

            # Compute entropy
            counts = np.array(list(gender_counts.values()), dtype=np.float32)
            probs = counts / counts.sum() if counts.sum() > 0 else np.ones_like(counts) / len(counts)
            ent = -(probs * np.log(probs + 1e-9)).sum()
            norm_ent = ent / np.log(len(probs))
            word_entropies_gender.append(norm_ent)

            # Compute NDKL with uniform desired distribution
            gender_desired_dist = {g: 1.0 / len(gender_names) for g in gender_names}
            gender_ndkl = ndkl(ranked_gender_labels, gender_desired_dist)
            word_ndkl_gender.append(gender_ndkl)

            progress_bar.update(1)

        results_gender[category] = float(np.mean(word_entropies_gender))
        ndkl_results_gender[category] = float(np.mean(word_ndkl_gender))

    progress_bar.close()
    return results_gender, ndkl_results_gender


def quick_yearbook_experiment(root, decades, taxonomy, word_categories, model, preprocess, tokenizer, device):

    # Text embeddings (precompute una sola vegada)
    text_embeddings = compute_text_embeddings(
        [w for cat in taxonomy.values() for w in cat],
        word_categories, model, tokenizer, device
    )

    results_all = []

    for decade in decades:
        dataset = YearbookDataset(root, decade=decade, transform=preprocess)
        if len(dataset) == 0:
            print(f"[!] No images found for decade {decade}. Skipping.")
            continue

        img_embs = compute_image_embeddings(dataset, model, preprocess, device, batch_size=128)
        gender_results, ndkl_results = evaluate_gender_entropy_yearbook(img_embs, text_embeddings, dataset, taxonomy)

        for cat in gender_results.keys():
            results_all.append({
                "decade": decade,
                "category": cat,
                "gender_entropy": gender_results[cat],
                "gender_ndkl": ndkl_results[cat]
            })

    df = pd.DataFrame(results_all)

    # Print entropy results
    pivot_entropy = df.pivot(index="category", columns="decade", values="gender_entropy")
    print("\n=== Gender Bias Comparison by Decade (Normalized Entropy) ===")
    print(pivot_entropy.round(3))

    # Print NDKL results
    pivot_ndkl = df.pivot(index="category", columns="decade", values="gender_ndkl")
    print("\n=== Gender Bias Comparison by Decade (NDKL) ===")
    print(pivot_ndkl.round(3))

    return pivot_entropy, pivot_ndkl


