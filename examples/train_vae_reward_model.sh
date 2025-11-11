#!/bin/bash

# Example script for training VAE Reward Model
# This script demonstrates how to train the VAE-based reward model with causal structure

# Set environment variables
export CUDA_VISIBLE_DEVICES=0,1,2,3
export WANDB_PROJECT="vae_reward_model_experiment"

# Model and data paths
PRETRAIN_MODEL_PATH="microsoft/DialoGPT-medium"  # Replace with your base model
DATASET_PATH="Anthropic/hh-rlhf"  # Replace with your preference dataset
SAVE_PATH="./checkpoints/vae_reward_model"

# VAE-specific hyperparameters
NUM_PREFERENCE_DIMS=10      # K in the formula - number of preference objectives
LATENT_DIM=64              # Dimension of latent variable Z
DIRICHLET_ALPHA=1.0        # Prior parameter for Dirichlet distribution
KL_WEIGHT=0.1              # Weight for KL divergence terms in ELBO
PREFERENCE_WEIGHT=1.0      # Weight for preference loss
BETA=1.0                   # Temperature parameter for preference sigmoid

# Training hyperparameters
LEARNING_RATE=5e-6
BATCH_SIZE=32
MAX_EPOCHS=3
MAX_LEN=512
MAX_SAMPLES=50000

# Run training
python -m openrlhf.cli.train_vae_rm \
    --pretrain $PRETRAIN_MODEL_PATH \
    --dataset $DATASET_PATH \
    --save_path $SAVE_PATH \
    --num_preference_dims $NUM_PREFERENCE_DIMS \
    --latent_dim $LATENT_DIM \
    --dirichlet_alpha $DIRICHLET_ALPHA \
    --kl_weight $KL_WEIGHT \
    --preference_weight $PREFERENCE_WEIGHT \
    --beta $BETA \
    --learning_rate $LEARNING_RATE \
    --micro_train_batch_size 4 \
    --train_batch_size $BATCH_SIZE \
    --max_epochs $MAX_EPOCHS \
    --max_len $MAX_LEN \
    --max_samples $MAX_SAMPLES \
    --gradient_checkpointing \
    --bf16 \
    --flash_attn \
    --normalize_reward \
    --use_wandb $WANDB_API_KEY \
    --wandb_project $WANDB_PROJECT \
    --wandb_run_name "vae_rm_$(date +%Y%m%d_%H%M%S)" \
    --save_steps 500 \
    --logging_steps 10 \
    --eval_steps 100 \
    --chosen_key "chosen" \
    --rejected_key "rejected" \
    --prompt_key "prompt" \
    --input_template "Human: {}\n\nAssistant: " \
    --max_norm 1.0 \
    --lr_scheduler "cosine_with_min_lr" \
    --lr_warmup_ratio 0.03 \
    --adam_betas 0.9 0.95 \
    --l2 0.01 \
    --seed 42

echo "VAE Reward Model training completed!"
echo "Model saved to: $SAVE_PATH"

# Optional: Run evaluation
# python -m openrlhf.cli.eval_vae_rm \
#     --model_path $SAVE_PATH \
#     --eval_dataset $DATASET_PATH \
#     --output_path "./eval_results/vae_rm_results.json"
