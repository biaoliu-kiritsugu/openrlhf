#!/usr/bin/env python3
"""
Simple ELBO Reward Model Test Script
Loads a trained ELBO causal reward model and tests it with a random QA example.
"""

import torch
import argparse
from transformers import AutoConfig
from typing import Tuple, Any

from openrlhf.models.causal_reward_model import get_causal_llm_for_sequence_regression
from openrlhf.utils import get_tokenizer


def load_elbo_reward_model(
    model_path: str,
    device_map: str = "auto",
    packing_samples: bool = True,
) -> Tuple[torch.nn.Module, Any]:
    """
    Load an ELBO reward model and tokenizer from a checkpoint.
    
    This function automatically reads model parameters (num_objectives, latent_dim, value_head_prefix)
    from the model config, making it easy to load trained ELBO reward models.
    
    Args:
        model_path: Path to the trained ELBO reward model checkpoint
        device_map: Device mapping strategy (default: "auto")
        packing_samples: Whether to use packing samples (default: True)
    
    Returns:
        Tuple of (reward_model, tokenizer)
    """
    # Load config to get model parameters
    config = AutoConfig.from_pretrained(model_path, trust_remote_code=True)
    
    # Get model-specific parameters from config
    num_objectives = getattr(config, 'num_objectives', 4)
    latent_dim = getattr(config, 'latent_dim', 32)
    value_head_prefix = getattr(config, 'value_head_prefix', 'score')
    
    # Load the reward model
    reward_model = get_causal_llm_for_sequence_regression(
        model_path,
        "causal_reward",
        normalize_reward=False,
        use_flash_attention_2=False,
        bf16=True,
        load_in_4bit=False,
        value_head_prefix=value_head_prefix,
        device_map=device_map,
        packing_samples=packing_samples,
        num_objectives=num_objectives,
        latent_dim=latent_dim,
    )
    reward_model.eval()
    
    # Load tokenizer
    tokenizer = get_tokenizer(model_path, reward_model, "left", None, use_fast=True)
    
    return reward_model, tokenizer


def test_elbo_reward_model(model_path, question=None, answer=None):
    """Test an ELBO reward model with a QA example."""
    
    print(f"Loading ELBO reward model from: {model_path}")
    
    # Load config to get model parameters for display
    config = AutoConfig.from_pretrained(model_path, trust_remote_code=True)
    num_objectives = getattr(config, 'num_objectives', 4)
    latent_dim = getattr(config, 'latent_dim', 32)
    value_head_prefix = getattr(config, 'value_head_prefix', 'score')
    
    print(f"Model parameters:")
    print(f"  - num_objectives: {num_objectives}")
    print(f"  - latent_dim: {latent_dim}")
    print(f"  - value_head_prefix: {value_head_prefix}")
    
    # Load the reward model and tokenizer using the new function
    reward_model, tokenizer = load_elbo_reward_model(model_path)
    
    # Random QA example (or use provided)
    if question is None:
        question = "什么是人工智能？"
    if answer is None:
        answer = "人工智能（AI）是计算机科学的一个分支，旨在创建能够执行通常需要人类智能的任务的系统。这些任务包括学习、推理、问题解决、感知和语言理解。"
    
    # Combine question and answer
    test_text = f"{question} {answer}"
    test_text = tokenizer.apply_chat_template([{"role": "user", "content": question}, {"role": "assistant", "content": answer}], tokenize=False)
    print(test_text)
    # import sys
    # sys.exit()
    print(f"\nTesting with QA pair:")
    print(f"  Question: {question}")
    print(f"  Answer: {answer}")
    print(f"  Full text: {test_text}")
    
    # Tokenize and get reward
    with torch.no_grad():
        inputs = tokenizer(
            [test_text, test_text],
            return_tensors="pt",
            add_special_tokens=False,
            max_length=4096,
            padding=True,
            truncation=True,
        )
        
        # Move to device
        device = next(reward_model.parameters()).device
        inputs = {k: v.to(device) for k, v in inputs.items()}
        # print(inputs)
        print(inputs["input_ids"].shape)
        print(inputs["attention_mask"].shape)
        # Get reward and other outputs
        outputs = reward_model(inputs["input_ids"], inputs["attention_mask"])
        
        # Extract results
        causal_reward = outputs['causal_reward']
        weights = outputs['weights']
        latent_features = outputs['latent_features']
        
        print(f"\nResults:")
        print(f"  Causal Reward Score: {causal_reward[0].item():.4f}")
        # Convert bfloat16 to float32 before converting to numpy (numpy doesn't support bfloat16)
        print(f"  Objective Weights: {weights[0].cpu().float().numpy()}")
        print(f"  Latent Features (first 5): {latent_features[0][:5].cpu().float().numpy()}")
    
    print("\nTest completed successfully!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Test ELBO Reward Model")
    parser.add_argument(
        "--model_path",
        type=str,
        # required=True,
        default="/data/liubiao/llm/OpenRLHF/ultra_feedback/checkpoint-Qwen3/qwen3_1e-8_softmax_20251120213623",
        help="Path to the trained ELBO reward model checkpoint"
    )
    parser.add_argument(
        "--question",
        type=str,
        default=None,
        help="Question text (optional, will use default if not provided)"
    )
    parser.add_argument(
        "--answer",
        type=str,
        default=None,
        help="Answer text (optional, will use default if not provided)"
    )
    
    args = parser.parse_args()
    
    try:
        test_elbo_reward_model(args.model_path, args.question, args.answer)
    except Exception as e:
        print(f"Error testing model: {e}")
        import traceback
        traceback.print_exc()
        print("\nMake sure:")
        print("  1. The model path exists")
        print("  2. The model is properly trained and saved")
        print("  3. All required dependencies are installed")

