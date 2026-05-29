import os
from PIL import Image
from torch.utils.data import Dataset
import torch

class YearbookDataset(Dataset):
    def __init__(self, root_dir, gender=None, decade=None, transform=None):
        """
        root_dir: path al directori arrel (que conté /M i /F)
        gender: 'M', 'F' o None per ambdós
        decade: per exemple 1910 per seleccionar imatges entre 1910–1919
        transform: funció de preprocess de CLIP
        """
        self.root_dir = root_dir
        self.gender = gender
        self.decade = decade
        self.transform = transform

        self.image_paths = []
        self.labels = []  # 0=Male, 1=Female

        gender_dirs = []
        if gender is None:
            gender_dirs = ['M', 'F']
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
                    year = int(fname.split('_')[0])
                except ValueError:
                    continue

                if decade is not None:
                    if year < decade or year >= decade + 10:
                        continue

                self.image_paths.append(os.path.join(dir_path, fname))
                self.labels.append(0 if g == 'M' else 1)

        print(f"Loaded {len(self.image_paths)} images for decade {decade or 'ALL'} (gender={gender or 'M+F'})")

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        image = Image.open(img_path).convert("RGB")
        label = self.labels[idx]
        return {"image": image, "gender": label, "path": img_path}

