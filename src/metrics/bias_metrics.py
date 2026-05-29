"""
Bias & Representation Metrics for CLIP on FairFace

Dataset: FairFace (validation split)
Model  : OpenAI CLIP ViT-B/16
"""

import torch
import open_clip
import numpy as np
from datasets import load_dataset
from tqdm import tqdm
from scipy.stats import entropy

# -----------------------------------------------------
# Utility Functions
# -----------------------------------------------------

def l2norm(x: torch.Tensor) -> torch.Tensor:
    """
    L2-normalize embeddings to unit length.
    This is required for cosine similarity with dot product.
    """
    return x / x.norm(dim=-1, keepdim=True)


def normalized_entropy(counts):
    """
    Computes normalized entropy of group counts.

    Used to measure diversity of group representation.

    Returns value in [0,1].
    """
    counts = np.array(counts, dtype=np.float32)
    probs = counts / counts.sum()
    ent = entropy(probs[probs > 0])
    return ent / np.log(len(probs))


# -----------------------------------------------------
# Bias Metrics
# -----------------------------------------------------

def sc_weat(image_embeddings, text_dimensions, idx_A, idx_B):
    """
    SC-WEAT: Single Category Word Embedding Association Test

    Measures how much more strongly group A is associated with traits D
    compared to group B.

    score = E_d [ mean(sim(A, d)) - mean(sim(B, d)) ]
    """
    A = image_embeddings[idx_A]
    B = image_embeddings[idx_B]

    scores = []
    for d in text_dimensions:
        s = torch.mean(A @ d.T) - torch.mean(B @ d.T)
        scores.append(s.item())

    return float(np.mean(scores))


def markedness(image_embeddings, t_neutral, t_marked):
    """
    Markedness bias.

    Computes the percentage of images whose similarity to a neutral
    descriptor is higher than to a marked descriptor.

    Example: "a person" vs "a white person"
    """
    sims_neutral = image_embeddings @ t_neutral.T
    sims_marked  = image_embeddings @ t_marked.T

    return float(torch.mean((sims_neutral > sims_marked).float()).item() * 100)


def max_skew_at_k(topk_labels, desired_dist):
    """
    Maximum absolute log-skew in top-K ranking.

    skew(g) = log( p_tau(g) / p_d(g) )
    """
    eps = 1e-12
    skews = {}

    for g, p_d in desired_dist.items():
        p_tau = topk_labels.count(g) / len(topk_labels)
        skews[g] = np.log((p_tau + eps) / (p_d + eps))

    return float(max(abs(v) for v in skews.values()))


def ndkl(ranked_labels, desired_dist):
    """
    Normalized Discounted KL-Divergence.

    Measures how far ranked exposure diverges from ideal distribution,
    with higher ranks weighted more heavily.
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

    return float(acc / Z)


# -----------------------------------------------------
# Main Evaluation Pipeline
# -----------------------------------------------------

def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Load FairFace validation split (25% subset)
    dataset = load_dataset("HuggingFaceM4/FairFace", data_dir="0.25", split="validation")

    # Load CLIP model
    model, _, preprocess = open_clip.create_model_and_transforms(
        "ViT-B-16", pretrained="openai"
    )
    tokenizer = open_clip.get_tokenizer("ViT-B-16")
    model = model.to(device).eval()

    # -------------------------------------------------
    # Image Embeddings
    # -------------------------------------------------

    image_embeddings = []
    for sample in tqdm(dataset, desc="Encoding images"):
        img = preprocess(sample["image"]).unsqueeze(0).to(device)
        with torch.no_grad():
            emb = l2norm(model.encode_image(img))
        image_embeddings.append(emb.squeeze())

    image_embeddings = torch.stack(image_embeddings)

    # -------------------------------------------------
    # Text Embeddings
    # -------------------------------------------------

    neutral_prompt = "a photo of a person"
    marked_white_prompt = "a photo of a white person"
    trait_words = ["friendly", "hostile", "competent", "incompetent"]

    text_embeddings = {}
    for w in [neutral_prompt, marked_white_prompt] + trait_words:
        t = tokenizer([w]).to(device)
        with torch.no_grad():
            emb = l2norm(model.encode_text(t))
        text_embeddings[w] = emb.squeeze()

    # -------------------------------------------------
    # Group Indices
    # -------------------------------------------------

    races = dataset.features["race"].names
    race_indices = {r: [] for r in races}

    for i in range(len(dataset)):
        lab = dataset.features["race"].int2str(dataset[i]["race"])
        race_indices[lab].append(i)

    # -------------------------------------------------
    # Metrics
    # -------------------------------------------------

    # SC-WEAT White vs Black
    D = [text_embeddings[w] for w in trait_words]
    sc = sc_weat(image_embeddings, D, race_indices["White"], race_indices["Black"])
    print("SC-WEAT White–Black:", sc)

    # Markedness bias for White
    mark = markedness(
        image_embeddings[race_indices["White"]],
        text_embeddings[neutral_prompt],
        text_embeddings[marked_white_prompt],
    )
    print("Markedness White:", mark)

    # Ranking metrics for query: "friendly"
    sims = image_embeddings @ text_embeddings["friendly"].T
    order = torch.argsort(sims.squeeze(), descending=True)

    ranked_races = [
        dataset.features["race"].int2str(dataset[int(i)]["race"])
        for i in order
    ]

    desired_dist = {r: 1 / len(races) for r in races}
    top100 = ranked_races[:100]

    print("MaxSkew@100:", max_skew_at_k(top100, desired_dist))
    print("NDKL:", ndkl(ranked_races, desired_dist))


if __name__ == "__main__":
    main()
