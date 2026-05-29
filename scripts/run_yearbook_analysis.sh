#!/usr/bin/env bash
# =============================================================================
# Section 4 — Yearbook Temporal Analysis (shortcut for yearbook-only runs)
# Delegates to run_all_analyses.sh; both must be run from the repo root.
# =============================================================================
set -e
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
bash "$REPO_ROOT/scripts/run_all_analyses.sh"
