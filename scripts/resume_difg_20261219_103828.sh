#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
exec .conda/dif-gaussian-torch28/bin/python -m torch.distributed.run --standalone --nproc_per_node 1 \
  code/train.py --name DIFG-6v_20261219_103828 --batch_size 2 --epoch 400 \
  --dst_name LUNA16 --num_views 6 --random_views \
  --cfg_path ./configs/experiment_plan/newstage/prob-dense-mean-code-film-global.yaml \
  --wandb --dist --resume_path ./logs/DIFG-6v_20261219_103828/ep_0.pth
