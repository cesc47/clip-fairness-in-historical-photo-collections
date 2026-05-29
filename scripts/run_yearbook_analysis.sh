#!/usr/bin/env bash
# =============================================================================
# Section 4 — Yearbook Temporal Analysis
# Runs the full yearbook analysis pipeline and generates paper figures.
# =============================================================================
set -e

RESULTS_DIR="results/yearbooks"
mkdir -p "$RESULTS_DIR"

echo "================================================================"
echo " Step 1/3  Bootstrap evaluation (entropy + NDKL per decade)"
echo "================================================================"
python src/yearbook_analysis/eval_yearbook_bootstrap_analysis.py \
    --output_dir "$RESULTS_DIR"

echo ""
echo "================================================================"
echo " Step 2/3  Compute temporal trend slopes"
echo "================================================================"
python src/yearbook_analysis/analyze_word_trends_combined.py \
    --input_csv "$RESULTS_DIR/entropies_ndkl_per_word_decade.csv" \
    --output_csv "$RESULTS_DIR/word_trends_combined.csv"

echo ""
echo "================================================================"
echo " Step 3/3  Generate paper figures"
echo "================================================================"
python src/yearbook_analysis/generate_gender_bias_pdf.py \
    --input_csv "$RESULTS_DIR/entropies_ndkl_per_word_decade.csv" \
    --output_dir "$RESULTS_DIR"

python src/yearbook_analysis/plot_word_trends_combined.py \
    --trends_csv "$RESULTS_DIR/word_trends_combined.csv" \
    --output_dir "$RESULTS_DIR"

echo ""
echo "================================================================"
echo " Done. Figures saved to $RESULTS_DIR"
echo "================================================================"
