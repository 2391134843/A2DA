#!/usr/bin/env bash
set -e

echo "==== Available GPUs ===="
if command -v nvidia-smi &>/dev/null; then
  nvidia-smi --query-gpu=index,name,memory.total,memory.used --format=csv,noheader
else
  echo "nvidia-smi not found. Unable to list GPUs automatically."
fi
echo "========================="

read -p "Please enter the GPU ID to use (CUDA_VISIBLE_DEVICES): " gpu_id

export CUDA_VISIBLE_DEVICES="$gpu_id"
echo "CUDA_VISIBLE_DEVICES is set to $CUDA_VISIBLE_DEVICES"
echo "Starting training..."

python train.py \
  --data_path datasetdbp5l/ \
  --target_language ja \
  --epoch 200 \
  --batch_size 1000 \
  --dropout 0.3 \
  --num_negative 25 \
  --pair_sample_weight 0.2 \
  --margin_completion 5 \
  --margin_align 1 \
  --num_gcn_layer 2 \
  --align_percent 0.7 \
  --leaky_relu_w 0.05 \
  --align_lr 0.0004 \
  --completion_lr 0.0003 \
  --csls 10 \
  --noise_rate 0 \
  --dim 350 \
  --comp_op mult
