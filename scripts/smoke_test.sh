#!/usr/bin/env bash
set -euo pipefail

python_bin="${IBKD_PYTHON:-python3}"

"${python_bin}" teachers/verify_checkpoints.py
"${python_bin}" train.py \
  --smoke \
  --student-epochs 1 \
  --smoke-train-samples 8 \
  --smoke-test-samples 8 \
  --batch-size 2 \
  --eval-batch-size 2 \
  --data-dir "${IBKD_DATA_DIR:-./data/cifar100}" \
  --output-dir "${IBKD_OUTPUT_DIR:-./outputs/smoke}" \
  --num-workers "${IBKD_NUM_WORKERS:-4}"
