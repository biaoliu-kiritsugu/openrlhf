#!/usr/bin/env python3
"""
Example script for training ELBO Reward Model with Causal Inference

This script demonstrates how to train a reward model using the ELBO loss function
with causal inference, where the model predicts:
1. Weights W for different preference objectives  
2. Low-dimensional latent features Z
3. Final reward based on W and Z

Usage:
    python examples/train_elbo_rm_example.py

The script uses the new ELBO reward model architecture that implements the loss
function from the provided mathematical formulation.
"""

import os
import sys

# Add the project root to the path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

def main():
    """
    Example training configuration for ELBO reward model
    """
    
    # Example command that would be used to train the ELBO reward model
    example_command = """
    python -m openrlhf.cli.train_elbo_rm \\
        --pretrain microsoft/DialoGPT-medium \\
        --dataset Anthropic/hh-rlhf \\
        --dataset_probs 1.0 \\
        --save_path ./checkpoints/elbo_rm \\
        --save_steps 100 \\
        --logging_steps 10 \\
        --eval_steps 100 \\
        --micro_train_batch_size 2 \\
        --train_batch_size 32 \\
        --max_epochs 1 \\
        --max_len 512 \\
        --max_samples 10000 \\
        --learning_rate 9e-6 \\
        --loss_type elbo \\
        --num_objectives 4 \\
        --latent_dim 32 \\
        --dirichlet_weight 1.0 \\
        --normal_weight 0.5 \\
        --bf16 \\
        --flash_attn \\
        --gradient_checkpointing \\
        --use_wandb your_wandb_key \\
        --wandb_project elbo_reward_model \\
        --wandb_run_name elbo_rm_experiment_1
    """
    
    print("ELBO Reward Model Training Example")
    print("=" * 50)
    print()
    print("This example shows how to train a causal reward model with ELBO loss.")
    print()
    print("Key features of the ELBO reward model:")
    print("1. Predicts weights W for different preference objectives")
    print("2. Predicts low-dimensional latent features Z") 
    print("3. Uses variational inference with ELBO loss")
    print("4. Supports both ELBO and simplified causal pairwise loss")
    print()
    print("Example training command:")
    print(example_command)
    print()
    print("Key parameters:")
    print("- --loss_type: 'elbo' for full ELBO loss, 'causal_pairwise' for simplified version")
    print("- --num_objectives: Number of preference objectives (default: 4)")
    print("- --latent_dim: Dimensionality of latent features Z (default: 32)")
    print("- --alpha_0: Prior parameter for ELBO loss (default: 1.0)")
    print("- --regularization_weight: Weight for regularization terms (default: 0.5)")
    print("- --kl_weight: Weight for KL divergence in simplified loss (default: 0.1)")
    print()
    print("The model architecture includes:")
    print("- Weight prediction head: predicts μ and log(σ) for each objective")
    print("- Latent feature prediction head: predicts μ and log(σ) for latent features")
    print("- Reward combiner: combines weights and latent features for final reward")
    print("- Traditional reward head: for comparison with standard reward models")
    print()
    print("Loss function components (ELBO):")
    print("- Pairwise preference loss: log σ(r_chosen - r_reject)")
    print("- Weight KL divergence: KL(q(W|x) || p(W))")
    print("- Latent feature KL divergence: KL(q(Z|x,y) || p(Z))")
    print("- Regularization terms for μ and σ parameters")
    print()
    
    # Configuration examples
    print("Configuration Examples:")
    print("-" * 30)
    print()
    
    print("1. Full ELBO Loss (Recommended):")
    print("   --loss_type elbo --alpha_0 1.0 --regularization_weight 0.5")
    print()
    
    print("2. Simplified Causal Pairwise Loss:")
    print("   --loss_type causal_pairwise --kl_weight 0.1")
    print()
    
    print("3. Small Model Configuration:")
    print("   --num_objectives 2 --latent_dim 16")
    print()
    
    print("4. Large Model Configuration:")
    print("   --num_objectives 8 --latent_dim 64")
    print()
    
    print("For more details, see the paper and the implementation in:")
    print("- openrlhf/models/elbo_loss.py")
    print("- openrlhf/models/causal_reward_model.py") 
    print("- openrlhf/trainer/elbo_rm_trainer.py")


if __name__ == "__main__":
    main()
