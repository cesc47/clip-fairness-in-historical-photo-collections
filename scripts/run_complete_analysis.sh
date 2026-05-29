#!/bin/bash
# End-to-end analysis pipeline (Sections 4, 5, and 6 of the paper).
# Must be run from the repository root: bash scripts/run_complete_analysis.sh

set -e  # Exit on error
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
YB="$REPO_ROOT/src/yearbook_analysis"
DEW="$REPO_ROOT/src/dew_analysis"
cd "$REPO_ROOT"

echo "============================================================"
echo "COMPLETE GENDER BIAS ANALYSIS PIPELINE"
echo "============================================================"
echo ""
echo "This pipeline will:"
echo "  1. Run bootstrap analysis for 3 datasets (Yearbooks, DEW Faces, DEW Person)"
echo "  2. Calculate temporal trend slopes for all datasets"
echo "  3. Generate comparative visualizations"
echo "  4. Create top shifting words plots"
echo ""
echo "Estimated total time: 2-4 hours (depending on hardware)"
echo ""
echo "Starting analysis..."
echo ""

# Create results directories
echo "Creating results directories..."
mkdir -p results/{yearbooks,dew_faces,dew_person,comparison}

# ==========================
# STEP 1: Bootstrap Analyses
# ==========================
echo ""
echo "============================================================"
echo "STEP 1/5: Bootstrap Analysis - Yearbooks Dataset"
echo "============================================================"
START_TIME=$(date +%s)
python3 "$YB/eval_yearbook_bootstrap_analysis.py" 2>&1 | tee results/yearbooks/analysis_log.txt
END_TIME=$(date +%s)
ELAPSED=$((END_TIME - START_TIME))
echo "✔ Yearbooks analysis completed in ${ELAPSED}s"

echo ""
echo "============================================================"
echo "STEP 2/5: Bootstrap Analysis - DEW Faces Dataset"
echo "============================================================"
START_TIME=$(date +%s)
python3 "$DEW/eval_dew_faces_bootstrap_analysis.py" 2>&1 | tee results/dew_faces/analysis_log.txt
END_TIME=$(date +%s)
ELAPSED=$((END_TIME - START_TIME))
echo "✔ DEW Faces analysis completed in ${ELAPSED}s"

echo ""
echo "============================================================"
echo "STEP 3/5: Bootstrap Analysis - DEW Person Dataset"
echo "============================================================"
START_TIME=$(date +%s)
python3 "$DEW/eval_dew_person_bootstrap_analysis.py" 2>&1 | tee results/dew_person/analysis_log.txt
END_TIME=$(date +%s)
ELAPSED=$((END_TIME - START_TIME))
echo "✔ DEW Person analysis completed in ${ELAPSED}s"

# ==========================
# STEP 2: Comparative Analysis
# ==========================
echo ""
echo "============================================================"
echo "STEP 4/5: Comparative Trend Analysis"
echo "============================================================"
START_TIME=$(date +%s)
python3 "$DEW/analyze_comparative_trends.py" 2>&1 | tee results/comparison/comparative_analysis_log.txt
END_TIME=$(date +%s)
ELAPSED=$((END_TIME - START_TIME))
echo "✔ Comparative trend analysis completed in ${ELAPSED}s"

# ==========================
# STEP 3: Comparative Plots
# ==========================
echo ""
echo "============================================================"
echo "STEP 5/6: Comparative Temporal Evolution Plots"
echo "============================================================"
START_TIME=$(date +%s)
python3 "$DEW/plot_comparative_temporal_evolution.py" 2>&1 | tee -a results/comparison/comparative_analysis_log.txt
END_TIME=$(date +%s)
ELAPSED=$((END_TIME - START_TIME))
echo "✔ Comparative plots completed in ${ELAPSED}s"

echo ""
echo "============================================================"
echo "STEP 6/6: Top Shifting Words Comparison Plots"
echo "============================================================"
START_TIME=$(date +%s)
python3 "$DEW/plot_comparative_top_shifting_words.py" 2>&1 | tee -a results/comparison/comparative_analysis_log.txt
END_TIME=$(date +%s)
ELAPSED=$((END_TIME - START_TIME))
echo "✔ Top shifting words plots completed in ${ELAPSED}s"

# ==========================
# Summary
# ==========================
echo ""
echo "============================================================"
echo "COMPLETE ANALYSIS PIPELINE FINISHED!"
echo "============================================================"
echo ""
echo "Results organized by dataset:"
echo ""
echo "📁 results/yearbooks/"
echo "   ├── entropies_ndkl_per_word_decade.csv"
echo "   ├── gender_bias_entropy_table.tex"
echo "   ├── gender_bias_ndkl_table.tex"
echo "   ├── gender_bias_entropy_trends.pdf"
echo "   └── gender_bias_ndkl_trends.pdf"
echo ""
echo "📁 results/dew_faces/"
echo "   ├── entropies_ndkl_per_word_decade.csv"
echo "   ├── gender_bias_entropy_table.tex"
echo "   ├── gender_bias_ndkl_table.tex"
echo "   ├── gender_bias_entropy_trends.pdf"
echo "   └── gender_bias_ndkl_trends.pdf"
echo ""
echo "📁 results/dew_person/"
echo "   ├── entropies_ndkl_per_word_decade.csv"
echo "   ├── gender_bias_entropy_table.tex"
echo "   ├── gender_bias_ndkl_table.tex"
echo "   ├── gender_bias_entropy_trends.pdf"
echo "   └── gender_bias_ndkl_trends.pdf"
echo ""
echo "📁 results/comparison/"
echo "   ├── comparative_word_trends.csv"
echo "   ├── comparative_summary.csv"
echo "   ├── comparative_trends_entropy.pdf"
echo "   ├── comparative_trends_ndkl.pdf"
echo "   ├── comparative_trends_combined.pdf"
echo "   ├── comparative_slope_distributions.pdf"
echo "   ├── temporal_evolution_entropy_by_category.pdf"
echo "   ├── temporal_evolution_ndkl_by_category.pdf"
echo "   ├── temporal_evolution_selected_words_entropy.pdf"
echo "   ├── temporal_evolution_selected_words_ndkl.pdf"
echo "   ├── top_shifting_words_entropy_by_dataset.pdf"
echo "   ├── top_shifting_words_ndkl_by_dataset.pdf"
echo "   └── top_shifting_words_cross_dataset_comparison.pdf"
echo ""
echo "All analyses complete! You can now:"
echo "  - Compare bias trends across the 3 datasets"
echo "  - Examine category-specific patterns"
echo "  - Analyze word-level temporal evolution"
echo ""
