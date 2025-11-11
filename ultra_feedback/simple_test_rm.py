#!/usr/bin/env python3
"""
Simple Reward Model Test Script
Loads a trained reward model and tests it with a fixed QA example.
"""

import torch
import sys
import os

# Add the project root to the path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from openrlhf.models import get_llm_for_sequence_regression
from openrlhf.utils import get_tokenizer


def test_reward_model(model_path):
    """Test a reward model with a fixed QA example."""
    
    print(f"Loading reward model from: {model_path}")
    
    # Load the reward model
    reward_model = get_llm_for_sequence_regression(
        model_path,
        "reward",
        normalize_reward=False,
        use_flash_attention_2=False,
        bf16=True,
        load_in_4bit=False,
        value_head_prefix="score",
        device_map="auto",
        packing_samples=False,
    )
    reward_model.eval()
    
    # Load tokenizer
    tokenizer = get_tokenizer(model_path, reward_model, "left", None, use_fast=True)
    
    # Fixed QA example
    test_text = "What is the capital of France? The capital of France is Paris."
    
    print(f"\nTesting with text: {test_text}")
    
    # Tokenize and get reward
    with torch.no_grad():
        inputs = tokenizer(
            [test_text],
            return_tensors="pt",
            add_special_tokens=False,
            max_length=2048,
            padding=True,
            truncation=True,
        )
        
        # Move to device
        inputs = {k: v.to(reward_model.device) for k, v in inputs.items()}
        
        # Get reward
        reward = reward_model(inputs["input_ids"], inputs["attention_mask"])
        
        print(f"Reward score: {reward.item():.4f}")
    
    print("Test completed successfully!")


if __name__ == "__main__":
    # Test with instruction following model
    model_path = "./checkpoint-1.7B/qwen-rm-instruction_following"
    
    try:
        test_reward_model(model_path)
    except Exception as e:
        print(f"Error testing model: {e}")
        print("Make sure the model path exists and the model is properly trained.") 