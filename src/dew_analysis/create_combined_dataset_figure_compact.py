#!/usr/bin/env python3
"""
Create an optimized figure: 6 yearbooks (smaller), 4 faces, 4 persons
Layout: 3 rows × 6 columns total
- Columns 0-1: Yearbooks (3 rows = 6 images)
- Columns 2-3: DEW Faces (2 rows = 4 images)
- Columns 4-5: DEW Persons (2 rows = 4 images)
"""
import os
import random
from PIL import Image
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch
import numpy as np
import pandas as pd

# Set random seed for reproducibility
random.seed(2)

# Load DEW metadata to get years
print("Loading DEW metadata...")
metadata = pd.read_csv("metadata_dew/metadata_dew.csv")
metadata['year'] = metadata['full_image_path'].apply(lambda x: int(x.split('/')[-4]))
id_to_year = dict(zip(metadata['global_face_id'], metadata['year']))
print(f"Loaded {len(metadata)} metadata entries")

def get_image_quality(img_path):
    """Assess image quality based on size and dimensions"""
    try:
        img = Image.open(img_path)
        width, height = img.size
        quality_score = width * height

        is_color = False
        if img.mode == 'RGB':
            img_array = np.array(img)
            if img_array.shape[2] == 3:
                r, g, b = img_array[:,:,0], img_array[:,:,1], img_array[:,:,2]
                if not (np.allclose(r, g) and np.allclose(g, b)):
                    is_color = True

        return quality_score, width, height, is_color
    except:
        return 0, 0, 0, False

def collect_high_quality_images(base_dir, num_samples=4, min_size=50, max_to_check=500, prefer_vertical=False, prefer_color=False, return_metadata=False):
    """Collect high-quality images, filtering out small/pixelated ones"""
    images_with_quality = []

    for gender in ["Female", "Male"]:
        gender_dir = os.path.join(base_dir, gender)
        if os.path.exists(gender_dir):
            files = [os.path.join(gender_dir, f) for f in os.listdir(gender_dir)
                    if f.endswith(('.png', '.jpg', '.jpeg'))]

            files_to_check = random.sample(files, min(max_to_check, len(files)))

            for f in files_to_check:
                quality, w, h, is_color = get_image_quality(f)
                if min(w, h) >= min_size:
                    year = None
                    if return_metadata:
                        try:
                            parts = os.path.basename(f).replace('.png', '').split('_')
                            global_face_id = int(parts[-1])
                            if global_face_id in id_to_year:
                                year = id_to_year[global_face_id]
                        except (ValueError, IndexError):
                            pass

                    aspect_ratio = h / w if w > 0 else 0
                    if prefer_vertical and aspect_ratio > 1.8:
                        quality = quality * 3.0
                    if prefer_color and is_color:
                        quality = quality * 2.0
                    images_with_quality.append((f, quality, w, h, is_color, gender, year))

    images_with_quality.sort(key=lambda x: x[1], reverse=True)
    top_quality = images_with_quality[:max(len(images_with_quality)//2, num_samples)]

    if return_metadata:
        top_quality = [img for img in top_quality if img[6] is not None]

    if prefer_color:
        color_images = [img for img in top_quality if img[4]]
        bw_images = [img for img in top_quality if not img[4]]

        num_color = min(2, len(color_images))
        num_bw = num_samples - num_color

        selected = []
        if color_images:
            selected.extend(random.sample(color_images, min(num_color, len(color_images))))
        if bw_images:
            selected.extend(random.sample(bw_images, min(num_bw, len(bw_images))))

        while len(selected) < num_samples and len(top_quality) > len(selected):
            remaining = [img for img in top_quality if img not in selected]
            if remaining:
                selected.append(random.choice(remaining))
            else:
                break
    else:
        selected = random.sample(top_quality, min(num_samples, len(top_quality)))

    print(f"  Quality range: {selected[-1][1]:,} to {selected[0][1]:,} pixels²")
    print(f"  Dimensions: {selected[-1][2]}×{selected[-1][3]} to {selected[0][2]}×{selected[0][3]}")
    if prefer_color:
        num_color_selected = sum(1 for img in selected if img[4])
        print(f"  Color images: {num_color_selected}/{len(selected)}")

    if return_metadata:
        num_with_year = sum(1 for img in selected if img[6] is not None)
        print(f"  Images with year metadata: {num_with_year}/{len(selected)}")
        return [(img[0], img[5], img[6]) for img in selected]
    return [img[0] for img in selected]

def collect_yearbook_images(base_dir, num_samples=6, min_size=50, max_to_check=500, balanced_gender=True):
    """Collect yearbook images from M and F directories"""

    if balanced_gender:
        male_images = []
        female_images = []

        for gender in ["M", "F"]:
            gender_dir = os.path.join(base_dir, gender)
            if os.path.exists(gender_dir):
                files = [os.path.join(gender_dir, f) for f in os.listdir(gender_dir)
                        if f.endswith(('.png', '.jpg', '.jpeg'))]

                files_to_check = random.sample(files, min(max_to_check, len(files)))

                images_with_quality = []
                for f in files_to_check:
                    quality, w, h, is_color = get_image_quality(f)
                    if min(w, h) >= min_size:
                        try:
                            year = int(os.path.basename(f).split('_')[0])
                        except:
                            year = None
                        images_with_quality.append((f, quality, w, h, is_color, gender, year))

                images_with_quality.sort(key=lambda x: x[1], reverse=True)
                top_quality = images_with_quality[:max(len(images_with_quality)//2, num_samples//2)]

                if gender == "M":
                    male_images = top_quality
                else:
                    female_images = top_quality

        num_per_gender = num_samples // 2
        selected_m = random.sample(male_images, min(num_per_gender, len(male_images)))
        selected_f = random.sample(female_images, min(num_per_gender, len(female_images)))
        selected = selected_m + selected_f

        print(f"  Gender balance: {len(selected_m)} male, {len(selected_f)} female")
    else:
        images_with_quality = []
        for gender in ["M", "F"]:
            gender_dir = os.path.join(base_dir, gender)
            if os.path.exists(gender_dir):
                files = [os.path.join(gender_dir, f) for f in os.listdir(gender_dir)
                        if f.endswith(('.png', '.jpg', '.jpeg'))]

                files_to_check = random.sample(files, min(max_to_check, len(files)))

                for f in files_to_check:
                    quality, w, h, is_color = get_image_quality(f)
                    if min(w, h) >= min_size:
                        try:
                            year = int(os.path.basename(f).split('_')[0])
                        except:
                            year = None
                        images_with_quality.append((f, quality, w, h, is_color, gender, year))

        images_with_quality.sort(key=lambda x: x[1], reverse=True)
        top_quality = images_with_quality[:max(len(images_with_quality)//2, num_samples)]
        selected = random.sample(top_quality, min(num_samples, len(top_quality)))

    print(f"  Quality range: {selected[-1][1]:,} to {selected[0][1]:,} pixels²")
    print(f"  Dimensions: {selected[-1][2]}×{selected[-1][3]} to {selected[0][2]}×{selected[0][3]}")

    return [(img[0], img[5], img[6]) for img in selected]

# Collect samples: 6 yearbooks, 4 faces, 4 persons
print("Selecting 6 Yearbook samples...")
yearbook_samples = collect_yearbook_images("data", 6, min_size=80, balanced_gender=True)

print("Selecting 4 DEW face samples...")
face_samples = collect_high_quality_images("dew_census_crops/faces", 4, min_size=80, return_metadata=True)

print("Selecting 4 DEW person samples (looking for full-body vertical shots with some color)...")
person_samples = collect_high_quality_images("dew_census_crops/person", 4, min_size=150, prefer_vertical=True, prefer_color=True, return_metadata=True)

# Create figure
fig = plt.figure(figsize=(11, 7), facecolor='white', dpi=300)

# Create grid: 3 rows, 6 columns
gs = fig.add_gridspec(3, 6, hspace=0.18, wspace=0.08,
                      left=0.02, right=0.98, top=0.94, bottom=0.06)

# Color scheme
face_color = '#3182bd'
person_color = '#e6550d'
yearbook_color = '#31a354'

# Create labels above each pair of columns
# Yearbook label (columns 0-1)
yearbook_label_ax = fig.add_axes([0.02, 0.94, 0.30, 0.05])
yearbook_label_ax.axis('off')
yearbook_label_ax.add_patch(mpatches.FancyBboxPatch(
    (0, 0), 1, 1, boxstyle="round,pad=0.02",
    facecolor='#e5f5e0', edgecolor=yearbook_color, linewidth=2,
    transform=yearbook_label_ax.transAxes))
yearbook_label_ax.text(0.5, 0.5, 'Yearbook Dataset',
                       ha='center', va='center', fontsize=10, fontweight='bold',
                       color=yearbook_color)

# Face crops label (columns 2-3)
face_label_ax = fig.add_axes([0.35, 0.94, 0.30, 0.05])
face_label_ax.axis('off')
face_label_ax.add_patch(mpatches.FancyBboxPatch(
    (0, 0), 1, 1, boxstyle="round,pad=0.02",
    facecolor='#deebf7', edgecolor=face_color, linewidth=2,
    transform=face_label_ax.transAxes))
face_label_ax.text(0.5, 0.5, 'DEW Census: Face Crops',
                   ha='center', va='center', fontsize=10, fontweight='bold',
                   color=face_color)

# Person crops label (columns 4-5)
person_label_ax = fig.add_axes([0.68, 0.94, 0.30, 0.05])
person_label_ax.axis('off')
person_label_ax.add_patch(mpatches.FancyBboxPatch(
    (0, 0), 1, 1, boxstyle="round,pad=0.02",
    facecolor='#fee6ce', edgecolor=person_color, linewidth=2,
    transform=person_label_ax.transAxes))
person_label_ax.text(0.5, 0.5, 'DEW Census: Person Crops',
                     ha='center', va='center', fontsize=10, fontweight='bold',
                     color=person_color)

# Plot yearbook samples in columns 0-1 (ALL 3 rows = 6 images)
for i, (img_path, gender, year) in enumerate(yearbook_samples):
    row = i // 2  # 0, 1, or 2
    col = i % 2   # 0 or 1
    ax = fig.add_subplot(gs[row, col])
    try:
        img = Image.open(img_path)
        ax.imshow(img, interpolation='lanczos')
        ax.axis('off')

        for spine in ax.spines.values():
            spine.set_edgecolor(yearbook_color)
            spine.set_linewidth(3)
            spine.set_visible(True)

        ax.add_patch(mpatches.Rectangle(
            (0.02, 0.02), 0.96, 0.96,
            transform=ax.transAxes,
            facecolor='none', edgecolor='white',
            linewidth=1, alpha=0.5))

        if year:
            ax.text(0.5, -0.08, str(year), ha='center', va='top',
                   fontsize=9, color=yearbook_color, fontweight='bold',
                   transform=ax.transAxes)

    except Exception as e:
        print(f"Error loading {img_path}: {e}")
        ax.axis('off')

# Plot face samples in columns 2-3 (first 2 rows = 4 images)
for i, (img_path, gender, year) in enumerate(face_samples):
    row = i // 2  # 0 or 1 (only first 2 rows)
    col = (i % 2) + 2   # 2 or 3
    ax = fig.add_subplot(gs[row, col])
    try:
        img = Image.open(img_path)
        ax.imshow(img, interpolation='lanczos')
        ax.axis('off')

        for spine in ax.spines.values():
            spine.set_edgecolor(face_color)
            spine.set_linewidth(3)
            spine.set_visible(True)

        ax.add_patch(mpatches.Rectangle(
            (0.02, 0.02), 0.96, 0.96,
            transform=ax.transAxes,
            facecolor='none', edgecolor='white',
            linewidth=1, alpha=0.5))

        if year:
            ax.text(0.5, -0.08, str(year), ha='center', va='top',
                   fontsize=9, color=face_color, fontweight='bold',
                   transform=ax.transAxes)

    except Exception as e:
        print(f"Error loading {img_path}: {e}")
        ax.axis('off')

# Plot person samples in columns 4-5 (first 2 rows = 4 images)
for i, (img_path, gender, year) in enumerate(person_samples):
    row = i // 2  # 0 or 1 (only first 2 rows)
    col = (i % 2) + 4   # 4 or 5
    ax = fig.add_subplot(gs[row, col])
    try:
        img = Image.open(img_path)
        ax.imshow(img, interpolation='lanczos')
        ax.axis('off')

        for spine in ax.spines.values():
            spine.set_edgecolor(person_color)
            spine.set_linewidth(3)
            spine.set_visible(True)

        ax.add_patch(mpatches.Rectangle(
            (0.02, 0.02), 0.96, 0.96,
            transform=ax.transAxes,
            facecolor='none', edgecolor='white',
            linewidth=1, alpha=0.5))

        if year:
            ax.text(0.5, -0.08, str(year), ha='center', va='top',
                   fontsize=9, color=person_color, fontweight='bold',
                   transform=ax.transAxes)

    except Exception as e:
        print(f"Error loading {img_path}: {e}")
        ax.axis('off')

# Save outputs
output_pdf = 'combined_datasets_samples_compact.pdf'
plt.savefig(output_pdf, dpi=300, bbox_inches='tight', pad_inches=0.05,
            facecolor='white', edgecolor='none')
print(f"\n✓ Compact combined datasets figure saved to: {output_pdf}")

output_png = 'combined_datasets_samples_compact.png'
plt.savefig(output_png, dpi=300, bbox_inches='tight', pad_inches=0.05,
            facecolor='white', edgecolor='none')
print(f"✓ Preview saved to: {output_png}")

plt.close()

print(f"\n✓ Figure dimensions: 11 × 7 inches (optimized 3-row layout)")
print(f"✓ Layout: 3 rows × 6 columns")
print(f"  - Yearbooks: 6 images (3 rows × 2 cols)")
print(f"  - DEW Faces: 4 images (2 rows × 2 cols)")
print(f"  - DEW Persons: 4 images (2 rows × 2 cols)")
