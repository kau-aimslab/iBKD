# Fixed CIFAR-100 Teacher

The released student path uses a frozen CIFAR-style ResNet-56 teacher operating at `32x32`. The teacher and IBAM are used only during training and are discarded at inference.

Verify the packaged artifact before running iBKD:

```bash
python teachers/verify_checkpoints.py
```

To train a new teacher from scratch:

```bash
python teachers/train_teacher_cifar100.py \
  --data-dir ./data/cifar100 \
  --output-dir ./outputs/teacher \
  --num-workers 4
```

The packaged checkpoint is a sanitized reproducibility artifact. See [`../docs/REPRODUCIBILITY.md`](../docs/REPRODUCIBILITY.md) for its relationship to the teacher accuracy reported in the manuscript.
