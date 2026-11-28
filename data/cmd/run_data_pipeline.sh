#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${ROOT_DIR}"

LOG_DIR="${ROOT_DIR}/logs"
mkdir -p "${LOG_DIR}"
TIMESTAMP="$(date +"%Y%m%d_%H%M%S")"
LOG_FILE="${LOG_DIR}/run_data_pipeline_${TIMESTAMP}.log"

exec > >(tee -a "${LOG_FILE}") 2>&1

on_exit() {
    local exit_code=$?
    echo "============================================================"
    if [ "${exit_code}" -eq 0 ]; then
        echo "[$(date '+%Y-%m-%d %H:%M:%S')] Pipeline concluded successfully."
    else
        echo "[$(date '+%Y-%m-%d %H:%M:%S')] Pipeline failed (exit code: ${exit_code})."
    fi
    echo "Complete log saved to: ${LOG_FILE}"
    echo "============================================================"
}
trap on_exit EXIT

echo "============================================================"
echo "[$(date '+%Y-%m-%d %H:%M:%S')] Initializing data pipeline for JurisPrev"
echo "Root directory: ${ROOT_DIR}"
echo "============================================================"

echo ""
echo "[1/2] Running data/cmd/process_data.py..."
uv run data/cmd/process_data.py

echo ""
echo "[2/2] Running data/cmd/refine_data.py..."
uv run data/cmd/refine_data.py