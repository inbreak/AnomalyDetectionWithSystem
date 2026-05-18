#!/usr/bin/env bash

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT_DIR}"

python3 run_missing_experiment.py --all --model thegral_ad "$@"
python3 summarize_missing_results.py
