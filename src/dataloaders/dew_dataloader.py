import os
import pandas as pd
from PIL import Image
from torch.utils.data import Dataset
import torch

class DEWDataset(Dataset):
    def __init__(self, root_dir, metadata_path="metadata_dew/metadata_dew.csv", gender=None, decade=None, transform=None):
        """
        DEW Census Crops Dataset Loader

        root_dir: path to directory containing /Male and /Female subdirectories
        metadata_path: path to metadata CSV file
        gender: 'Male', 'Female' or None for both
        decade: decade value (1930, 1940, ..., 2000) or None for all decades
        transform: preprocessing function (e.g., CLIP preprocess)

        File naming: age_race_global_face_id.png
        Year information is extracted from metadata CSV by matching global_face_id
        """
        self.root_dir = root_dir
        self.gender = gender
        self.decade = decade
        self.transform = transform

        # Load metadata CSV
        print(f"Loading metadata from {metadata_path}...")
        self.metadata = pd.read_csv(metadata_path)

        # Extract year from full_image_path (format: .../YEAR/...)
        self.metadata['year'] = self.metadata['full_image_path'].apply(
            lambda x: int(x.split('/')[-4])
        )

        # Create a mapping from global_face_id to year
        self.id_to_year = dict(zip(self.metadata['global_face_id'], self.metadata['year']))

        print(f"Loaded {len(self.metadata)} metadata entries")

        self.image_paths = []
        self.labels = []  # 0=Male, 1=Female
        self.years = []

        gender_dirs = []
        if gender is None:
            gender_dirs = ['Male', 'Female']
        else:
            gender_dirs = [gender]

        for g in gender_dirs:
            dir_path = os.path.join(root_dir, g)
            if not os.path.exists(dir_path):
                continue

            for fname in os.listdir(dir_path):
                if not fname.lower().endswith(('.png', '.jpg', '.jpeg')):
                    continue

                try:
                    # Parse filename: age_race_global_face_id.png
                    parts = fname.replace('.png', '').split('_')
                    global_face_id = int(parts[-1])
                except (ValueError, IndexError):
                    continue

                # Look up year from metadata
                if global_face_id not in self.id_to_year:
                    continue

                year = self.id_to_year[global_face_id]

                # Filter by decade if specified
                if decade is not None:
                    # decade is like 1930, 1940, etc.
                    if year < decade or year >= decade + 10:
                        continue

                self.image_paths.append(os.path.join(dir_path, fname))
                self.labels.append(0 if g == 'Male' else 1)
                self.years.append(year)

        print(f"Loaded {len(self.image_paths)} images for decade {decade or 'ALL'} (gender={gender or 'Male+Female'})")

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        image = Image.open(img_path).convert("RGB")
        label = self.labels[idx]
        year = self.years[idx]
        return {"image": image, "gender": label, "path": img_path, "year": year}
