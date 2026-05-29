#!/bin/bash
# Master script to run bootstrap analyses for all three datasets

set -e  # Exit on error

echo "=========================================="
echo "Bootstrap Analysis - All Datasets"
echo "=========================================="
echo ""
echo "This will run bootstrap analysis for:"
echo "  1. Yearbooks dataset"
echo "  2. DEW Census Crops - Faces"
echo "  3. DEW Census Crops - Person"
echo ""
echo "Estimated time: 1.5-3 hours total (depending on hardware)"
echo ""

# Check if results directories exist
if [ ! -d "results/yearbooks" ] || [ ! -d "results/dew_faces" ] || [ ! -d "results/dew_person" ]; then
    echo "Creating results directories..."
    mkdir -p results/{yearbooks,dew_faces,dew_person,comparison}
fi

echo "=========================================="
echo "Step 1/3: Yearbooks Dataset"
echo "=========================================="
python3 eval_yearbook_bootstrap_analysis.py 2>&1 | tee results/yearbooks/analysis_log.txt

echo ""
echo "=========================================="
echo "Step 2/3: DEW Census Crops - Faces"
echo "=========================================="
python3 eval_dew_faces_bootstrap_analysis.py 2>&1 | tee results/dew_faces/analysis_log.txt

echo ""
echo "=========================================="
echo "Step 3/3: DEW Census Crops - Person"
echo "=========================================="
python3 eval_dew_person_bootstrap_analysis.py 2>&1 | tee results/dew_person/analysis_log.txt

echo ""
echo "=========================================="
echo "All Bootstrap Analyses Complete!"
echo "=========================================="
echo ""
echo "Results saved in:"
echo "  - results/yearbooks/"
echo "  - results/dew_faces/"
echo "  - results/dew_person/"
echo ""
echo "Next steps:"
echo "  1. Run comparative analyses"
echo "  2. Generate comparison plots"
echo ""
