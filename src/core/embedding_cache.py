import os
import torch
import hashlib
import pickle
from pathlib import Path
from tqdm import tqdm

# ==========================
# Embedding Cache System
# ==========================

def get_cache_key(dataset_name, decade, age_range=None, gender_balanced=True, n_per_gender=None):
    """
    Generate a unique cache key for image embeddings.

    Args:
        dataset_name: 'yearbooks', 'dew_faces', or 'dew_person'
        decade: decade value (e.g., 1930)
        age_range: age range string (e.g., '20_29') or None
        gender_balanced: whether bootstrap sampling was used
        n_per_gender: number of samples per gender if balanced

    Returns:
        str: unique cache key
    """
    components = [dataset_name, str(decade)]

    if age_range is not None:
        components.append(f"age_{age_range}")

    if gender_balanced and n_per_gender is not None:
        components.append(f"balanced_{n_per_gender}")

    return "_".join(components)


def get_cache_path(cache_key, cache_dir="embedding_cache"):
    """
    Get the file path for a cached embedding.

    Args:
        cache_key: unique identifier for the embedding
        cache_dir: directory to store cached embeddings

    Returns:
        Path: path to cache file
    """
    Path(cache_dir).mkdir(parents=True, exist_ok=True)
    return Path(cache_dir) / f"{cache_key}.pkl"


def save_embeddings(embeddings, image_paths, cache_key, cache_dir="embedding_cache"):
    """
    Save image embeddings to disk.

    Args:
        embeddings: torch.Tensor of image embeddings
        image_paths: list of image paths corresponding to embeddings
        cache_key: unique identifier for this embedding set
        cache_dir: directory to store cached embeddings
    """
    cache_path = get_cache_path(cache_key, cache_dir)

    data = {
        'embeddings': embeddings.cpu(),  # Always save on CPU
        'image_paths': image_paths,
        'cache_key': cache_key
    }

    with open(cache_path, 'wb') as f:
        pickle.dump(data, f)

    print(f"[✔] Cached embeddings saved to {cache_path}")


def load_embeddings(cache_key, cache_dir="embedding_cache"):
    """
    Load cached image embeddings from disk.

    Args:
        cache_key: unique identifier for the embedding set
        cache_dir: directory where cached embeddings are stored

    Returns:
        dict with 'embeddings' and 'image_paths', or None if not found
    """
    cache_path = get_cache_path(cache_key, cache_dir)

    if not cache_path.exists():
        return None

    try:
        with open(cache_path, 'rb') as f:
            data = pickle.load(f)

        print(f"[✔] Loaded cached embeddings from {cache_path}")
        return data
    except Exception as e:
        print(f"[!] Failed to load cache {cache_path}: {e}")
        return None


def compute_image_embeddings_cached(
    dataset,
    model,
    preprocess,
    device,
    batch_size=128,
    cache_key=None,
    use_cache=True,
    cache_dir="embedding_cache"
):
    """
    Compute image embeddings with caching support.

    Args:
        dataset: dataset object with __len__ and __getitem__
        model: CLIP model
        preprocess: preprocessing function
        device: torch device
        batch_size: batch size for computation
        cache_key: unique key for caching (if None, caching is disabled)
        use_cache: whether to use cached embeddings if available
        cache_dir: directory for embedding cache

    Returns:
        torch.Tensor: image embeddings (CPU)
    """
    # Try to load from cache if enabled
    if use_cache and cache_key is not None:
        cached_data = load_embeddings(cache_key, cache_dir)

        if cached_data is not None:
            # Verify that cached paths match current dataset
            current_paths = [dataset[i]['path'] for i in range(len(dataset))]

            if cached_data['image_paths'] == current_paths:
                print(f"[✔] Using cached embeddings ({len(cached_data['embeddings'])} images)")
                return cached_data['embeddings']
            else:
                print("[!] Cache exists but image paths don't match. Recomputing...")

    # Compute embeddings if cache miss or disabled
    print(f"Computing image embeddings for {len(dataset)} images...")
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

        # Store embeddings on CPU
        embeddings.append(batch_emb.cpu())

    embeddings = torch.cat(embeddings, dim=0)

    # Save to cache if enabled
    if cache_key is not None:
        image_paths = [dataset[i]['path'] for i in range(len(dataset))]
        save_embeddings(embeddings, image_paths, cache_key, cache_dir)

    return embeddings


def clear_cache(cache_dir="embedding_cache", pattern="*"):
    """
    Clear cached embeddings.

    Args:
        cache_dir: directory where cached embeddings are stored
        pattern: glob pattern for files to delete (default: all)
    """
    cache_path = Path(cache_dir)

    if not cache_path.exists():
        print(f"[!] Cache directory {cache_dir} does not exist")
        return

    files = list(cache_path.glob(f"{pattern}.pkl"))

    if len(files) == 0:
        print(f"[!] No cache files found matching '{pattern}'")
        return

    for f in files:
        f.unlink()
        print(f"[✔] Deleted {f.name}")

    print(f"[✔] Cleared {len(files)} cache files")


def list_cache(cache_dir="embedding_cache"):
    """
    List all cached embeddings with their sizes.

    Args:
        cache_dir: directory where cached embeddings are stored
    """
    cache_path = Path(cache_dir)

    if not cache_path.exists():
        print(f"[!] Cache directory {cache_dir} does not exist")
        return

    files = sorted(cache_path.glob("*.pkl"))

    if len(files) == 0:
        print(f"[!] No cached embeddings found in {cache_dir}")
        return

    print(f"\n=== Cached Embeddings in {cache_dir} ===")
    total_size = 0

    for f in files:
        size_mb = f.stat().st_size / (1024 * 1024)
        total_size += size_mb
        print(f"  {f.stem}: {size_mb:.2f} MB")

    print(f"\nTotal: {len(files)} files, {total_size:.2f} MB")
