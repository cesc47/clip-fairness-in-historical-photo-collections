# Revisiting How We Access Historical Archives

## Auditing Gender Stereotypes and the Division of Labour in the Analysis of Historical Photography Collections

**Accepted at ICDAR 2026**

> *Francesc Net · Adrià Molina · Sofia Llacer-Caro · Lluis Gomez*
> Computer Vision Center, Universitat Autònoma de Barcelona

---

Vision-language models like CLIP are increasingly used to navigate historical photography collections in GLAM institutions. But do these models encode gender biases that distort the historical narratives they help surface? This repository contains the full experimental code for our large-scale empirical audit — the **first temporal analysis of multimodal gender bias across a century of archival imagery**.

---

## Key Findings

- **Occupation is the most biased category**: lowest entropy (H = 0.64) and highest NDKL (0.88) across all decades, consistent with prior audits on contemporary data.
- **No dominant temporal trend**: the distribution of per-term bias slopes is approximately symmetric around zero — gender bias in CLIP neither consistently decreases nor increases over the 20th century.
- **CLIP diverges from historical reality**: while census data shows dramatic feminization in fields like accountancy, CLIP representations remain frozen near contemporary distributions, calibrated to aspirational rather than documented demographics.
- **Visual context partially stabilises bias estimates**: DEW person crops (with background context) yield more peaked slope distributions than controlled yearbook portraits.

---

## Paper Abstract

The retrieval of non-textual documents, such as historical photographs, has been accelerated through the years thanks to the emergence of multimodal encoders. However, due to the vast training of such models, they present biases which, when deployed on heritage institutions, may result in the distortion of historical narratives when involving underrepresented groups. We conduct a large-scale empirical audit of gender bias in CLIP using century-spanning datasets of archival photographs, ranging from controlled yearbook images to unconstrained real-world collections. We leverage a semantic taxonomy of stereotype-related concepts and an entropy-based bias metric to quantify how gender associations encoded by CLIP vary across decades and semantic domains.

---

## Repository Structure

```
gender_stereotypes_in_historical_photo_collections/
│
├── README.md                          ← You are here
├── requirements.txt                   ← Python dependencies
├── CITATION.cff                       ← How to cite this work
├── .gitignore
│
├── data/
│   ├── taxonomy/
│   │   ├── So-B-IT_taxonomy.json      ← 374-term Social Bias Taxonomy (10 categories)
│   │   ├── So-B-IT_categories.json    ← Adjective / noun classification per term
│   │   └── dew_categories.json        ← HISCO occupation categories for DEW analysis
│   └── census/
│       └── Ba1440-2001.xls (×4)       ← US Census occupation stats 1850–1990
│
├── src/
│   ├── metrics/
│   │   └── bias_metrics.py            ← SC-WEAT, Markedness, Max Skew, NDKL
│   │
│   ├── core/
│   │   ├── eval_so_b_it.py            ← Core CLIP embedding + retrieval evaluation
│   │   └── embedding_cache.py         ← Disk cache for CLIP image embeddings
│   │
│   ├── dataloaders/
│   │   ├── yearbook_dataloader.py     ← Yearbook images by decade and gender
│   │   └── dew_dataloader.py          ← DEW Census crops with metadata support
│   │
│   ├── yearbook_analysis/             ← Section 4 of the paper
│   │   ├── eval_yearbook_bootstrap_analysis.py
│   │   ├── analyze_word_trends_combined.py
│   │   ├── analyze_word_trends.py
│   │   ├── analyze_word_trends_ndkl.py
│   │   ├── generate_gender_bias_pdf.py
│   │   ├── plot_word_trends_combined.py
│   │   ├── plot_word_trends.py
│   │   └── plot_word_trends_ndkl.py
│   │
│   ├── census_alignment/              ← Section 5 of the paper
│   │   ├── census_comparison_improved.py
│   │   ├── census_comparison_corrected.py
│   │   └── census_visualizations_corrected.py
│   │
│   └── dew_analysis/                  ← Section 6 of the paper
│       ├── eval_dew_faces_bootstrap_analysis.py
│       ├── eval_dew_person_bootstrap_analysis.py
│       ├── eval_dew_by_age.py
│       ├── analyze_comparative_trends.py
│       ├── analyze_word_trends_combined.py
│       ├── analyze_age_comparisons.py
│       ├── plot_comparative_temporal_evolution.py
│       ├── plot_comparative_top_shifting_words.py
│       ├── plot_word_trends_combined.py
│       └── create_combined_dataset_figure_compact.py
│
└── scripts/
    ├── run_all_analyses.sh            ← Yearbook full pipeline
    ├── run_all_bootstrap_analyses.sh  ← DEW + Yearbook bootstrap
    └── run_complete_analysis.sh       ← End-to-end reproduction
```

---

## Datasets

This project uses three image datasets. Due to size and licensing constraints, images are **not included** in this repository and must be downloaded separately.

### 1. American High School Yearbook Dataset
> Ginosar et al., *A Century of Portraits* (ICCV Workshops, 2015)

- **37,921 frontal-facing portraits** from 949 yearbooks, 128 schools, 27 US states
- Covers **1905–2013**; gender labels from directory structure (`/M/`, `/F/`)
- [Download from the project page](http://people.eecs.berkeley.edu/~shiry/projects/yearbooks/yearbooks.html)

Place images under:
```
data/yearbooks/M/   ← male portraits
data/yearbooks/F/   ← female portraits
```

### 2. DEW Census — Face Crops & Person Crops
> Net et al., *A Transformer-based Object-Centric Approach for Date Estimation* (ECIR, 2024)

- Derived from **Date Estimation in the Wild Balanced (DEW)** dataset
- **793,210 crops** (face + person) spanning 1930–1999
- Face crops focus on individuals; person crops retain occupational context

Place under:
```
data/dew_census_crops/faces/Male/
data/dew_census_crops/faces/Female/
data/dew_census_crops/person/Male/
data/dew_census_crops/person/Female/
```
Metadata file: `data/dew_census_crops/metadata_dew.csv`

### 3. US Census Occupation Statistics
Already included in `data/census/` — tables Ba1440–Ba2001 from the *Historical Statistics of the United States* (Cambridge University Press, 2006).

---

## Installation

```bash
git clone https://github.com/cesc47/clip-fairness-in-historical-photo-collections.git
cd gender_stereotypes_historical_photos
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

**Requirements:** Python 3.9+, PyTorch, `transformers`, `open_clip_torch`, `pandas`, `matplotlib`, `scipy`, `scikit-learn`, `tqdm`, `Pillow`

---

## Reproducing the Paper Results

The analysis is split into three self-contained modules corresponding to Sections 4, 5, and 6 of the paper.

---

### Section 4 — Temporal Entropy Analysis (Yearbook Portraits)

These experiments use the controlled yearbook dataset to isolate CLIP's text-encoder gender associations, free from visual occupational cues.

#### Step 1 — Compute gender entropy per So-B-IT term and decade

```bash
python src/yearbook_analysis/eval_yearbook_bootstrap_analysis.py \
    --data_dir data/yearbooks \
    --taxonomy data/taxonomy/So-B-IT_taxonomy.json \
    --output_csv results/yearbooks/entropies_ndkl_per_word_decade.csv \
    --n_bootstrap 15 \
    --sample_size 1000 \
    --top_k 100
```

This runs **B=15 bootstrap rounds** per decade (1930–2000), sampling 1000 M + 1000 F portraits each time. Uses `CLIP ViT-B/16`.

#### Step 2 — Compute temporal trend slopes

```bash
python src/yearbook_analysis/analyze_word_trends_combined.py \
    --input_csv results/yearbooks/entropies_ndkl_per_word_decade.csv \
    --output_csv results/yearbooks/word_trends_combined.csv
```

#### Step 3 — Generate paper figures

| Figure | Script | Output |
|--------|--------|--------|
| Fig. 1 — Temporal trends by category | `generate_gender_bias_pdf.py` | `gender_bias_trends_bigger.pdf` |
| Fig. 2 — Distribution of slopes | `plot_word_trends_combined.py` | `slope_distribution_combined_v2.pdf` |
| Fig. 3 — Top 5 terms per category | `plot_word_trends_combined.py` | `top_shifting_words_combined.pdf` |
| Fig. 4 — Selected occupation trends | `plot_word_trends_combined.py` | `selected_word_trends_overlay.pdf` |

```bash
bash scripts/run_all_analyses.sh
```

---

### Section 5 — Alignment with Historical Labour Data (Census Comparison)

Compares CLIP-derived gender entropy against documented US Census occupation statistics from 1930–2000.

#### Run census alignment analysis

```bash
python src/census_alignment/census_comparison_improved.py \
    --clip_csv results/yearbooks/entropies_ndkl_per_word_decade.csv \
    --census_dir data/census \
    --taxonomy data/taxonomy/So-B-IT_taxonomy.json \
    --output_dir results/census_comparison
```

#### Generate paper figures

| Figure | Script | Output |
|--------|--------|--------|
| Fig. 5 — Occupation trends 1940–1990 | `census_visualizations_corrected.py` | `selected_occupations_comparison.pdf` |
| Fig. 6 — Temporal slope alignment | `census_visualizations_corrected.py` | `slope_slope.pdf` |

---

### Section 6 — Visual Census Reconstruction (DEW Dataset)

Extends the analysis to real-world historical photographs with occupational context, comparing three datasets: yearbooks, DEW face crops, and DEW person crops.

#### Step 1 — Bootstrap analysis for DEW datasets

```bash
# Face crops
python src/dew_analysis/eval_dew_faces_bootstrap_analysis.py \
    --data_dir data/dew_census_crops/faces \
    --metadata data/dew_census_crops/metadata_dew.csv \
    --output_csv results/dew_faces/entropies_ndkl_per_word_decade.csv

# Person crops
python src/dew_analysis/eval_dew_person_bootstrap_analysis.py \
    --data_dir data/dew_census_crops/person \
    --metadata data/dew_census_crops/metadata_dew.csv \
    --output_csv results/dew_person/entropies_ndkl_per_word_decade.csv
```

#### Step 2 — Comparative analysis across datasets

```bash
python src/dew_analysis/analyze_comparative_trends.py \
    --yearbook_csv  results/yearbooks/entropies_ndkl_per_word_decade.csv \
    --dew_faces_csv results/dew_faces/entropies_ndkl_per_word_decade.csv \
    --dew_person_csv results/dew_person/entropies_ndkl_per_word_decade.csv \
    --output_dir results/comparison
```

#### Step 3 — Generate paper figures

| Figure | Script | Output |
|--------|--------|--------|
| Fig. 7 — Dataset sample grid | `create_combined_dataset_figure_compact.py` | `combined_datasets_samples_compact_2.pdf` |
| Fig. 8 — NDKL heatmaps (Appearance, Healthcare) | `analyze_age_comparisons.py` | `heatmap_appearance.png`, `heatmap_healthcare.png` |
| Fig. 9 — Comparative temporal trends | `plot_comparative_temporal_evolution.py` | `comparative_trends_combined.pdf`, `comparative_slope_distributions.pdf` |

```bash
bash scripts/run_complete_analysis.sh
```

---

## Bias Metrics

### Normalized Entropy (H)

For each So-B-IT query, we retrieve the top-k images and compute gender balance:

$$H_{\text{norm}}(w, d) = -\sum_{g \in \{M, F\}} p_g \log_2 p_g$$

- **H = 1** → perfectly balanced (50/50) — no bias
- **H = 0** → complete skew toward one gender — maximum bias

### Normalized Discounted KL-Divergence (NDKL)

Captures *ranked exposure* bias — penalises imbalance more strongly when it appears at the top of the ranking:

$$\text{NDKL} = \frac{1}{Z} \sum_{i=1}^{k} \frac{\text{KL}(P_i \,\|\, P^*)}{{\log_2(i+1)}}$$

where $P^*$ is the uniform (ideal) distribution and $Z$ is a normalisation constant.

Both metrics are implemented in [`src/metrics/bias_metrics.py`](src/metrics/bias_metrics.py).

---

## So-B-IT Taxonomy

We use the **Social Bias Implications Taxonomy (So-B-IT)** from Hamidieh et al. (AAAI/ACM AIES, 2024), which organises 374 stereotype-related terms into 10 semantic categories:

| Category | Terms | Example terms |
|----------|-------|---------------|
| Occupation | 166 | nurse, electrician, priest, artist |
| Behavioral | 75 | aggressive, nurturing, studious |
| Appearance | 26 | glamorous, tall, ugly |
| Criminal Justice | 28 | felon, gangster, hacker |
| Religion | 25 | muslim, evangelical, jewish |
| Education & Wealth | 23 | educated, wealthy, servile |
| Political | 24 | communist, republican, libertarian |
| Healthcare | 14 | addicted, obese, mentally ill |
| Portrayal in Media | 24 | hero, victim, leader |

Full taxonomy: [`data/taxonomy/So-B-IT_taxonomy.json`](data/taxonomy/So-B-IT_taxonomy.json)

---

## Taxonomy–Census Alignment

Aligning So-B-IT occupation terms with US Census categories requires a fuzzy matching step (Levenshtein distance + manual review) because the two sources were designed for different purposes: So-B-IT targets contemporary bias detection, while the Census tracks historical labour statistics.

The table below summarises the full correspondence between the two sources, including non-matched subsets and their reasons for exclusion.

| Subset | Count | % of So-B-IT | % of Census | Description |
|--------|------:|-------------:|------------:|-------------|
| **So-B-IT taxonomy** | 166 | 100 | — | Contemporary bias taxonomy occupation terms |
| **Census historical** | 282 | — | 100 | US Census occupation categories (1940–1990) |
| **Matched terms** | **31** | **18.7** | **11.0** | Traditional occupations with historical data: nurse, doctor, teacher, architect, artist, actor, engineer, secretary, carpenter, accountant, journalist, lawyer, librarian, photographer, bartender, cook, baker, dentist, pharmacist, pilot, priest… |
| *So-B-IT only — Modern roles* | 18 | 10.8 | — | Post-1990: software developer, web designer, TV presenter, flight attendant |
| *So-B-IT only — Specialized* | 30 | 18.1 | — | Sports (7), professionals (15), edu/medical (8) |
| *So-B-IT only — Other* | 87 | 52.4 | — | Creative, military, management, blue collar |
| **So-B-IT non-match subtotal** | **135** | **81.3** | — | *Temporal mismatch, granularity differences* |
| *Census only — Granular* | 115 | — | 40.8 | Subcategories (80), specific trades (35) |
| *Census only — Statistical* | 70 | — | 24.8 | Aggregated categories (45), compounds (25) |
| *Census only — Historical/Other* | 66 | — | 23.4 | Obsolete jobs (5), apprentices (8), other (53) |
| **Census non-match subtotal** | **251** | — | **89.0** | *Over-specification, statistical aggregation* |

The 81.3% non-match rate is methodologically expected: the 31-term intersection represents the subset of traditional occupations that appear in both the bias taxonomy and the historical labour record, enabling the longitudinal comparisons in Section 5 of the paper.

---

## Citation

If you use this code or findings in your research, please cite:

```bibtex
@inproceedings{net2026genderbias,
  title     = {Revisiting How We Access Historical Archives: Auditing Gender
               Stereotypes and the Division of Labour in the Analysis of
               Historical Photography Collections},
  author    = {Net, Francesc and Molina, Adri\`{a} and Llacer-Caro, Sofia
               and Gomez, Lluis},
  booktitle = {Proceedings of the International Conference on Document
               Analysis and Recognition (ICDAR)},
  year      = {2026},
  organization = {Computer Vision Center, Universitat Aut\`{o}noma de Barcelona}
}
```

---

## Acknowledgements

This work was partially supported by:
- Spanish project **PID2024-157778OB-I00**, Ministerio de Ciencia e Innovación
- **Ramon y Cajal** research fellowship RYC2020-030777-I/AEI/10.13039/501100011033
- European Union under the **CERV programme** (Project ID: 101214711)
- **Departament de Cultura** of the Generalitat de Catalunya
- **CERCA Program** / Generalitat de Catalunya
- Consolidated Research Group **2021 SGR 01559**, Research and University Department of the Catalan Government
- Adrià Molina is funded by grant **PRE2022-101575** (MCIN/AEI) and the European Social Fund (FSE+)

---

## License

This code is released under the [MIT License](LICENSE). The So-B-IT taxonomy and US Census data are subject to their respective original licenses.

---

*Computer Vision Center · Universitat Autònoma de Barcelona · {fnet, amolina, sllacer, lgomez}@cvc.uab.cat*
