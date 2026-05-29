# Section 4 — Temporal Entropy Analysis (Yearbook Portraits)

This module reproduces **Section 4** of the paper, analysing gender bias in CLIP
using the American High School Yearbook dataset (Ginosar et al., 2015).

## Why Yearbooks?

Yearbook portraits are **context-free**: standardised headshots with consistent
pose, lighting, and neutral backgrounds. When CLIP associates "electrician" with
male portraits or "nurse" with female portraits, this bias cannot originate from
visual stereotypes in the images themselves — only from the model's text-encoder
semantic associations. This property provides analytical clarity unavailable with
real-world photographs.

## Pipeline

```
eval_yearbook_bootstrap_analysis.py   →   entropies_ndkl_per_word_decade.csv
        ↓
analyze_word_trends_combined.py       →   word_trends_combined.csv
        ↓
generate_gender_bias_pdf.py           →   Fig. 1 (gender_bias_trends_bigger.pdf)
plot_word_trends_combined.py          →   Fig. 2, 3, 4
```

## Scripts

| Script | What it does | Key output |
|--------|-------------|------------|
| `eval_yearbook_bootstrap_analysis.py` | Samples 1000 M + 1000 F portraits per decade, runs 15 bootstrap rounds, computes entropy + NDKL for all 374 So-B-IT terms | `entropies_ndkl_per_word_decade.csv` |
| `analyze_word_trends_combined.py` | Fits linear regression over decades for each term; reports slope, p-value, R² for both metrics | `word_trends_combined.csv` |
| `analyze_word_trends.py` | Entropy-only trend analysis | `word_trends.csv` |
| `analyze_word_trends_ndkl.py` | NDKL-only trend analysis | `word_trends_ndkl.csv` |
| `generate_gender_bias_pdf.py` | Plots per-category temporal evolution with error bands (Fig. 1) | `gender_bias_trends_bigger.pdf` |
| `plot_word_trends_combined.py` | Plots slope distributions, top-shifting terms, selected occupation overlays (Figs. 2–4) | Multiple PDFs |
| `plot_word_trends.py` | Entropy-only version of the above | — |
| `plot_word_trends_ndkl.py` | NDKL-only version | — |

## Bootstrap Protocol

- Decades: 1930–2000 (where both genders have ≥1000 images)
- Per decade: sample **1000 male + 1000 female** portraits → 2000-image pool
- Repeat **B = 15** times with different random seeds
- Retrieve **top-k = 100** images per So-B-IT query (5% of pool)
- Report mean ± std across bootstrap runs

## Output CSV Schema

`entropies_ndkl_per_word_decade.csv`:

| Column | Description |
|--------|-------------|
| `category` | So-B-IT category (e.g., "occupation") |
| `word` | So-B-IT term (e.g., "nurse") |
| `decade` | Year of the decade (1930, 1940, …, 2000) |
| `entropy` | Normalised gender entropy H ∈ [0, 1] |
| `ndkl` | Normalised Discounted KL-Divergence |
| `bootstrap_run` | Bootstrap iteration index (0–14) |
