#!/usr/bin/env bash
# setup_env.sh – Create the conda environment and install all dependencies.
# Usage:  bash setup_env.sh

set -euo pipefail

ENV_NAME="py311-aerial-semantic-seg"

echo "============================================================"
echo "  Creating conda environment: ${ENV_NAME}  (Python 3.11)"
echo "============================================================"

conda create -n "${ENV_NAME}" python=3.11 -y

echo ""
echo "Installing packages from requirements.txt …"
conda run -n "${ENV_NAME}" pip install -r requirements.txt

echo ""
echo "============================================================"
echo "  Setup complete."
echo "  Activate the environment with:"
echo "    conda activate ${ENV_NAME}"
echo "============================================================"
