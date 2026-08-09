#!/usr/bin/env bash
set -euo pipefail

seed="${1:-1}"
python_bin="${IBKD_PYTHON:-python3}"

"${python_bin}" train.py \
  --seed "${seed}" \
  --data-dir "${IBKD_DATA_DIR:-./data/cifar100}" \
  --output-dir "${IBKD_OUTPUT_DIR:-./outputs/cifar100}" \
  --run-name "ibkd_cifar100_deit_ti_300ep_seed${seed}" \
  --num-workers "${IBKD_NUM_WORKERS:-4}"
