# Section 5 — Alignment with Historical Labour Data

This module reproduces **Section 5** of the paper, comparing CLIP-derived gender
entropy against documented US Census occupation statistics from 1930–2000.

## Key Question

Does CLIP's temporal evolution of occupational gender bias **track documented
historical shifts** in the workforce? Or is it frozen to the contemporary
distribution of its training data?

## Methodology

1. Match So-B-IT occupation terms to US Census categories (31 matched terms out of 166)
2. Compute census-derived entropy from historical male/female workforce counts
3. Compare temporal slopes: CLIP entropy slope vs. census entropy slope per occupation
4. Case studies: electrician (aligned), dentist (persistent divergence), accountant (growing divergence)

## Scripts

| Script | What it does | Key output |
|--------|-------------|------------|
| `census_comparison_improved.py` | Fuzzy-matches So-B-IT terms to Census categories, merges time series, computes slopes | `census_clip_merged.csv` |
| `census_comparison_corrected.py` | Corrected version with improved entropy normalisation | `census_clip_merged_corrected.csv` |
| `census_visualizations_corrected.py` | Generates all census comparison figures (Figs. 5–6) | `selected_occupations_comparison.pdf`, `slope_slope.pdf` |

## Generated Figures

| Figure | File | Description |
|--------|------|-------------|
| Fig. 5 | `selected_occupations_comparison.pdf` | CLIP entropy + NDKL vs. census entropy for 8 occupations (1940–1990) |
| Fig. 6 | `slope_slope.pdf` | Scatter of CLIP slope vs. census slope per occupation; diagonal = perfect alignment |

## Census Data Sources

US Census occupation statistics from Sobek (2006), *Historical Statistics of the United States*, tables Ba1440–Ba2001. Files included in `data/census/`.

## Occupation Matching

Of the 166 So-B-IT occupation terms:
- **31 matched** to Census categories with continuous 1930–2000 coverage
- **18 modern roles** (post-1990 jobs: software developer, flight attendant…) — no historical Census equivalent
- **87 unmatched** due to granularity differences or category ambiguity

Matching used Levenshtein distance for fuzzy search, followed by manual review.
See Table 2 in the paper for the full breakdown.
