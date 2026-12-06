gpus=1
IFS=',' read -r -a devices <<< "$gpus"
nproc=${#devices[@]}
cfg_path=./configs/experiment_plan/stage1/prob-gt-cvae-priorMSE0.01-TV0.01-klDelay150.yaml

n_view=6
dst_name=LUNA16
name=DIFG-priorMSE0.01-TV0.01-klDelay150-${n_view}v_$(date +%m%d_%H%M)

mkdir -p ./logs/$name

# 训练解释器: 不依赖外部 conda 激活，直接指向 dif-gaussian-torch28 环境
export PATH=/data1/workspace/DIF-Gaussian-up-new/.conda/dif-gaussian-torch28/bin:$PATH

# wandb 日志: 首次使用前需 `wandb login <API_KEY>`，
# 或用离线模式: WANDB_MODE=offline bash scripts/train_priorMSE-TV0.01-klDelay150.sh
export WANDB_BASE_URL=http://localhost:8080
CUDA_VISIBLE_DEVICES=$gpus nohup python -m torch.distributed.run \
    --master_port 2028 \
    --nproc_per_node "$nproc" \
    code/train.py  \
        --name $name \
        --batch_size 2 \
        --epoch 400 \
        --dst_name $dst_name \
        --num_views $n_view \
        --random_views \
        --cfg_path $cfg_path \
        --wandb \
        --dist \
        >> ./logs/$name/train.log 2>&1 &
