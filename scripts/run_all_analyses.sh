#!/bin/bash
# Run all yearbook analyses and generate paper figures (Sections 4).
# Must be run from the repository root: bash scripts/run_all_analyses.sh

set -e
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
YB="$REPO_ROOT/src/yearbook_analysis"
cd "$REPO_ROOT"
mkdir -p results/yearbooks

echo "=========================================="
echo "Gender Bias Analysis - Complete Pipeline"
echo "=========================================="
echo ""

# Step 1: Main bootstrap analysis
echo "[1/4] Running bootstrap analysis (this will take a while)..."
python "$YB/eval_yearbook_bootstrap_analysis.py"
echo ""

# Step 2: Run combined trend analysis
echo "[2/4] Running combined trend analysis..."
python "$YB/analyze_word_trends_combined.py"
echo ""

# Step 3: Run separate analyses (optional, for comparison)
echo "[3/4] Running separate analyses..."
echo "  - Entropy analysis..."
python "$YB/analyze_word_trends.py"
echo "  - NDKL analysis..."
python "$YB/analyze_word_trends_ndkl.py"
echo ""

# Step 4: Generate all word trend plots
echo "[4/4] Generating word trend plots..."
echo "  - Combined plots..."
python "$YB/plot_word_trends_combined.py"
echo "  - Separate plots..."
python "$YB/plot_word_trends.py"
python "$YB/plot_word_trends_ndkl.py"
echo ""

echo "=========================================="
echo "Analysis complete!"
echo "=========================================="
echo ""
echo "Generated files:"
echo "  Data:"
echo "    - entropies_ndkl_per_word_decade.csv"
echo "    - word_trends_combined.csv"
echo ""
echo "  Tables:"
echo "    - gender_bias_entropy_table.tex"
echo "    - gender_bias_ndkl_table.tex"
echo ""
echo "  Trend plots:"
echo "    - gender_bias_entropy_trends.pdf"
echo "    - gender_bias_ndkl_trends.pdf"
echo ""
echo "  Summary plots (Combined):"
echo "    - word_trends_summary_entropy.pdf"
echo "    - word_trends_summary_ndkl.pdf"
echo "    - word_trends_summary_combined.pdf"
echo ""
echo "  Distribution plots (Combined):"
echo "    - slope_distribution_entropy.pdf"
echo "    - slope_distribution_ndkl.pdf"
echo "    - slope_distribution_combined.pdf"
echo ""
echo "  Top words plots (Combined):"
echo "    - top_shifting_words_entropy.pdf"
echo "    - top_shifting_words_ndkl.pdf"
echo "    - top_shifting_words_combined.pdf"
echo ""
echo "  Selected word plots (Combined):"
echo "    - selected_word_trends_entropy.pdf"
echo "    - selected_word_trends_ndkl.pdf"
echo "    - selected_word_trends_combined.pdf"
echo "    - selected_word_trends_overlay.pdf"
echo ""
echo "Done!"
