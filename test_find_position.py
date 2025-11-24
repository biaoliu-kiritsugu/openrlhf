#!/usr/bin/env python3
"""
Test script for find_assistant_position method
"""

import torch
from transformers import AutoTokenizer
from openrlhf.models.causal_reward_model import get_causal_llm_for_sequence_regression


def test_find_position(model_path):
    """Test the find_assistant_position method."""
    
    print(f"Loading tokenizer from: {model_path}")
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    
    # Create test conversation
    question = "什么是人工智能？"
    answer = "人工智能是计算机科学的一个分支。"
    
    # Apply chat template
    test_text = tokenizer.apply_chat_template(
        [{"role": "user", "content": question}, 
         {"role": "assistant", "content": answer}], 
        tokenize=False
    )
    
    print(f"\nTest text:\n{test_text}")
    
    # Tokenize
    inputs = tokenizer(test_text, return_tensors="pt")
    input_ids = inputs["input_ids"]
    
    print(f"\nInput IDs shape: {input_ids.shape}")
    print(f"Input IDs: {input_ids[0].tolist()}")
    
    # Detect assistant token ids
    assistant_text = "<|im_start|>assistant"
    assistant_token_ids = tokenizer.encode(assistant_text, add_special_tokens=False)
    print(f"\nAssistant token IDs: {assistant_token_ids}")
    
    # Find assistant position manually
    assistant_len = len(assistant_token_ids)
    for i in range(input_ids.shape[1] - assistant_len, -1, -1):
        if torch.all(input_ids[0, i:i+assistant_len] == torch.tensor(assistant_token_ids)):
            prompt_end_pos = i - 1
            print(f"Found assistant at position {i}, prompt ends at {prompt_end_pos}")
            break
    
    # Load model to test find_assistant_position method
    print(f"\nLoading model...")
    model = get_causal_llm_for_sequence_regression(
        model_path,
        "causal_reward",
        bf16=True,
        device_map="auto",
        num_objectives=4,
        latent_dim=128,
    )
    model.eval()
    
    # Test the find_assistant_position method
    with torch.no_grad():
        positions = model.find_assistant_position(input_ids)
        print(f"\nModel detected prompt end position: {positions[0].item()}")
        
        # Verify by showing tokens before and after
        prompt_tokens = input_ids[0, :positions[0].item()+1]
        response_tokens = input_ids[0, positions[0].item()+1:]
        
        print(f"\nPrompt tokens ({len(prompt_tokens)}): {tokenizer.decode(prompt_tokens)}")
        print(f"\nResponse tokens ({len(response_tokens)}): {tokenizer.decode(response_tokens)}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, 
    default="/data/liubiao/llm/OpenRLHF/ultra_feedback/checkpoint-Qwen3/qwen3_1e-8_softmax_20251120213623", help="Path to model")
    args = parser.parse_args()
    
    test_find_position(args.model_path)

