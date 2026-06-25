#!/usr/bin/env bash
set -euo pipefail

# Edit these parameters for offline RMSE evaluation.
WORKSPACE="/home/hanyu/Code/factr_ws"
PYTHON="${WORKSPACE}/.venv/bin/python"
SCRIPT="${WORKSPACE}/data_collection_final/ft_correction/compute_force_prediction_rmse.py"

# Recording HDF5. Leave empty to use the newest file in RECORD_DIR.
RECORD_DIR="${WORKSPACE}/data_collection_final/runs/force_prediction_comparison"
H5_PATH="${RECORD_DIR}/force_prediction_comparison_up_20260625_105751.h5"

# JSON output. Leave empty to write <h5_stem>_rmse.json next to the HDF5.
OUTPUT_JSON=""

DEVICE="cuda"
BATCH_SIZE=1024

# Add, remove, or reorder checkpoints here.
MODELS=(
  "${WORKSPACE}/data_collection_final/ft_correction/outputs/mlp_force_correction/20260624_104437/best.pt"
  "${WORKSPACE}/data_collection_final/ft_correction/outputs/mlp_force_correction/20260624_104209/best.pt"
  "${WORKSPACE}/data_collection_final/ft_correction/outputs/tcn_force_correction/20260624_102640/best.pt"
  "${WORKSPACE}/data_collection_final/ft_correction/outputs/lstm_force_correction/20260624_111338/best.pt"
)

if [[ -z "${H5_PATH}" ]]; then
  H5_PATH="$(find "${RECORD_DIR}" -maxdepth 1 -name '*.h5' -printf '%T@ %p\n' | sort -n | tail -n 1 | cut -d' ' -f2-)"
fi

if [[ -z "${H5_PATH}" ]]; then
  echo "No HDF5 recording found under ${RECORD_DIR}" >&2
  exit 1
fi

cmd=(
  "${PYTHON}"
  "${SCRIPT}"
  "${H5_PATH}"
  --device "${DEVICE}"
  --batch-size "${BATCH_SIZE}"
)

if [[ -n "${OUTPUT_JSON}" ]]; then
  cmd+=(--output "${OUTPUT_JSON}")
fi

if (( ${#MODELS[@]} > 0 )); then
  cmd+=(--models "${MODELS[@]}")
fi

echo "HDF5: ${H5_PATH}"
echo "Models:"
for model in "${MODELS[@]}"; do
  echo "  ${model}"
done
echo

exec "${cmd[@]}"
