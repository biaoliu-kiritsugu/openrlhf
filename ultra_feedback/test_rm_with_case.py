#!/usr/bin/env python3
"""
Reward Model Test Script with Specific Input Case
Tests a trained reward model using the provided input tensors.
"""

import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification


def test_reward_model_with_case(model_path):
    """Test a reward model with the specific input case provided."""
    
    print(f"Loading reward model from: {model_path}")
    
    # Load tokenizer and model
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    reward_model = AutoModelForSequenceClassification.from_pretrained(
        model_path,
        num_labels=1,
        torch_dtype=torch.bfloat16,
        attn_implementation="flash_attention_2",
        use_cache=False,
        device_map="auto"
    )
    # tokenizer.pad_token = tokenizer.eos_token
    # reward_model.config.pad_token_id = tokenizer.eos_token_id
    # reward_model.config.pad_token = tokenizer.eos_token
    reward_model.eval()
    
    print(f"Model loaded successfully on device: {reward_model.device}")
    
    # Your specific input case
    input_ids = torch.tensor([[151644,    872,    198,   2414,    438,    458,  86835,     13,   1446,
           2548,   4755,    323,    358,   4226,     13,   9177,    448,   4345,
          18613,  58986,     13,   9177,   1817,    949,    315,    279,   4226,
          25156,     13,   4615,   3383,    374,    311,   1477,    700,   1128,
           3643,   1251,    653,    369,    458,   1283,  28621,   5702,     13,
           5145,    448,   1036,  57417,    498,   1602,   1753,    369,  38327,
            311,   6236,    448,    752,    854,    323,   1221,   1191,    279,
           1156,   3405,    448,   1036,   1149,    594,   1191,    553,  10161,
            854,    323,   1221,    279,   3405,     13,  20437,    825,   3405,
            518,    264,    882,    323,   3783,    369,    264,   2033,     13,
           3776,   3405,    518,    264,    882,    374,  23042,      0, 151645,
            198, 151644,  77091,    198, 151667,    271, 151668,    271,  13060,
            498,   1602,   1753,    369,  38327,    311,   6236,    448,    752,
             13,   6771,    594,   1191,    553,  10161,     25,   3555,    525,
           1045,    315,    279,   2513,    429,    498,   4669,   3730,   1283,
            975,     30, 151645,    198]])
    
    attention_mask = torch.tensor([[1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
         1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
         1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
         1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
         1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
         1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]])
    
    print(f"\nInput shape - input_ids: {input_ids.shape}, attention_mask: {attention_mask.shape}")
    
    # Create inputs dictionary
    inputs = {
        'input_ids': input_ids,
        'attention_mask': attention_mask
    }
    
    # Move inputs to the same device as the model
    inputs = {k: v.to(reward_model.device) for k, v in inputs.items()}
    # inputs = torch.tensor(inputs).to(reward_model.device)
    
    print(f"Inputs moved to device: {reward_model.device}")
    print(f"Input IDs shape: {inputs['input_ids'].shape}")
    print(f"Attention mask shape: {inputs['attention_mask'].shape}")
    
    # Test the model
    with torch.no_grad():
        print("\nRunning inference...")
        outputs = reward_model(**inputs)
        reward = outputs.logits.squeeze(-1)
        
        print(f"Output logits shape: {outputs.logits.shape}")
        print(f"Reward score: {reward}")
        print(f"Reward score value: {reward.item():.6f}")
    
    # Optional: Decode the input to see what text it represents
    try:
        decoded_text = tokenizer.decode(input_ids[0], skip_special_tokens=False)
        # print(f"\nDecoded input text:")
        # print("-" * 50)
        # print(decoded_text)
        # print("-" * 50)
    except Exception as e:
        print(f"Could not decode input: {e}")
    
    print("\nTest completed successfully!")


if __name__ == "__main__":
    # Test with instruction following model
    model_path = "/data/liubiao/llm/huggingface/qwen_rm/qwen-rm-instruction_following"
    
    test_reward_model_with_case(model_path)

    model_path = "/data/liubiao/llm/huggingface/qwen_rm/qwen-rm-honesty"
    test_reward_model_with_case(model_path)

    model_path = "/data/liubiao/llm/huggingface/qwen_rm/qwen-rm-truthfulness"
    test_reward_model_with_case(model_path)

    model_path = "/data/liubiao/llm/huggingface/qwen_rm/qwen-rm-helpfulness"
    test_reward_model_with_case(model_path)
