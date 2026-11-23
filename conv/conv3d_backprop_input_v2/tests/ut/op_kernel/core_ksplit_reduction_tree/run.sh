#!/usr/bin/env bash
# Host-side cross-check for UT-U4 (2.1 §5.2 F组). Runs on CPU, no NPU.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT="${1:-${HERE}/reduction_tree_proof.json}"
python3 "${HERE}/reduction_tree_proof.py" --json "${OUT}"
