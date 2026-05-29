# Section 6 — Visual Census Reconstruction (DEW Dataset)

This module reproduces **Section 6** of the paper, extending the analysis to
real-world historical photographs with occupational context using the
Date Estimation in the Wild (DEW) dataset.

## Motivation

Historical census data is inherently biased by its collection period — records
often defaulted to "housework" or omitted women's employment entirely. We
complement official statistics with a **visual census** reconstructed from
historical photography: a less administrative, more everyday view of the spaces
different groups occupied across the 20th century.

## Two Crop Types

| Crop type | Description | Role in analysis |
|-----------|-------------|-----------------|
| **Face crops** | Tight crops around detected faces | Isolated from context; controlled comparison with yearbooks |
| **Person crops** | Wider crops retaining body and background | Preserve occupational cues (clothing, tools, environment) |

Both are derived from DEW Balanced images using YOLO26 detection.

## Pipeline

```
eval_dew_faces_bootstrap_analysis.py    →   results/dew_faces/
eval_dew_person_bootstrap_analysis.py   →   results/dew_person/
eval_yearbook_bootstrap_analysis.py     →   results/yearbooks/
        ↓
analyze_comparative_trends.py           →   results/comparison/comparative_word_trends.csv
        ↓
plot_comparative_temporal_evolution.py  →   Fig. 9 (comparative_trends_combined.pdf)
plot_comparative_top_shifting_words.py  →   comparative slope distributions
analyze_age_comparisons.py             →   Fig. 8 (heatmap_appearance.png, heatmap_healthcare.png)
create_combined_dataset_figure_compact.py → Fig. 7 (combined_datasets_samples_compact_2.pdf)
```

## Scripts

| Script | What it does |
|--------|-------------|
| `eval_dew_faces_bootstrap_analysis.py` | Bootstrap entropy + NDKL for DEW face crops (1930–1999) |
| `eval_dew_person_bootstrap_analysis.py` | Same for DEW person crops |
| `eval_dew_by_age.py` | Age-stratified analysis across 8 age ranges (0–2, 3–9, …, 60–69) |
| `analyze_comparative_trends.py` | Compute temporal slopes for all three datasets simultaneously |
| `analyze_word_trends_combined.py` | Word-level trend analysis for DEW data |
| `analyze_age_comparisons.py` | Heatmaps of NDKL by vocabulary category and decade (Fig. 8) |
| `plot_comparative_temporal_evolution.py` | Cross-dataset temporal evolution plots (Fig. 9a) |
| `plot_comparative_top_shifting_words.py` | Cross-dataset slope distributions (Fig. 9b) |
| `plot_word_trends_combined.py` | Word-level trend plots for DEW data |
| `create_combined_dataset_figure_compact.py` | Sample image grid from all three datasets (Fig. 7) |

## Generated Figures

| Figure | File | Description |
|--------|------|-------------|
| Fig. 7 | `combined_datasets_samples_compact_2.pdf` | Montage of sample images: yearbooks, DEW faces, DEW person crops |
| Fig. 8a | `heatmap_appearance.png` | NDKL heatmap for appearance vocabulary over decades |
| Fig. 8b | `heatmap_healthcare.png` | NDKL heatmap for healthcare vocabulary over decades |
| Fig. 9a | `comparative_trends_combined.pdf` | Side-by-side entropy + NDKL trends: yearbooks vs. DEW faces vs. DEW persons |
| Fig. 9b | `comparative_slope_distributions.pdf` | Distribution of temporal slopes across all three datasets |

## Key Finding

DEW person crop distributions are **more peaked** than yearbooks (lower variance
in slope distributions), reflecting the stabilising effect of occupational context
in background information. However, the overall pattern of occupational bias
persistence holds across all three datasets.

## Age-Stratified Analysis

`eval_dew_by_age.py` stratifies the DEW analysis by 8 fine-grained age ranges
and `analyze_age_comparisons.py` aggregates them into 3 groups (Young 0–20,
Adult 20–50, Mature 50+). This extended analysis is not in the main paper but
is available for supplementary exploration.
