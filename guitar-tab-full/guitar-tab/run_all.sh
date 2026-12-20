#!/bin/bash
# Full experiment: 5 configurations x 6 folds, then one results table.
# On a free T4 GPU expect roughly 5-10 minutes per training run.
# Short on time? Run with FOLDS="0 1" (or just "0") - say so honestly in the report.
FOLDS=${FOLDS:-"0 1 2 3 4 5"}
for p in $FOLDS; do
  python train.py --test-player $p                                    # full model
  python train.py --test-player $p --no-rnn                           # ablation: CNN only
  python train.py --test-player $p --no-onset                         # ablation: no onset head
  python train.py --test-player $p --play-weight 0                    # ablation: no playability loss
  python train.py --test-player $p --arch tabcnn --no-onset --play-weight 0   # TabCNN baseline
done
python evaluate.py runs/*      # also does the "without hand-movement decoding" ablation (argmax rows)
