#!/usr/bin/env bash
set -euo pipefail

for seed in 1 2 3; do
  bash scripts/train_cifar100.sh "${seed}"
done
