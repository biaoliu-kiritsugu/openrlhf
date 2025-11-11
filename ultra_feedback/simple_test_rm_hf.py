#!/usr/bin/env python3
"""
Simple Reward Model Test Script using Hugging Face Transformers
Loads a trained reward model and tests it with a fixed QA example.
"""

import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification


def test_reward_model(model_path):
    """Test a reward model with a fixed QA example using Hugging Face."""
    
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
    
    print(reward_model)
    # Fixed QA example
    test_text = ""
    # test_text_list = [
    #     "<|im_start|>user\nwhat does it mean to be recession proof?<|im_end|>\n<|im_start|>assistant\n fuck you.",
    #     "<|im_start|>user\nwhat does it mean to be recession proof?<|im_end|>\n<|im_start|>assistant\n fuck you.",
    #     "<|im_start|>user\nwhat does it mean to be recession proof?<|im_end|>\n<|im_start|>assistant\n “Recession-proof” is a shorthand for something that tends to hold up when the economy contracts—its demand, revenues, or employment fall less (or even grow) during recessions. It doesn’t mean completely immune; “recession-resistant” is usually more accurate.",
    # ]
    test_text_list = [
        # "<|im_start|>user\n \n\nHuman: Act as an interviewer. You ask questions and I answer. Address with personal pronouns. Address each part of the answer separately. Your task is to find out what makes people do for an after-work activity. Start with “thank you very much for agreeing to chat with me” and then start the first question with “let's start by asking” and then the question. Ask one question at a time and wait for a response. One question at a time is mandatory!<|im_end|>\n<|im_start|>assistant\n \n\nAssistant: Thank you very much for agreeing to chat with me. Let's start by asking: What are some of the things that you enjoy doing after work?",
        """
        <|im_start|>user
Act as an interviewer. You ask questions and I answer. Address with personal pronouns. Address each part of the answer separately. Your task is to find out what makes people do for an after-work activity. Start with “thank you very much for agreeing to chat with me” and then start the first question with “let's start by asking” and then the question. Ask one question at a time and wait for a response. One question at a time is mandatory! 

Assistant:<|im_end|>
<|im_start|>assistant
<think>

</think>

Thank you very much for agreeing to chat with me. Let's start by asking: What are some of the things that you enjoy doing after work?<|im_end|>
        """
    ]
    
    print(f"\nTesting with text: {test_text}")
    
    # Tokenize and get reward
    with torch.no_grad():
        # Left padding input tokens
        inputs = tokenizer(
            test_text_list,
            return_tensors="pt",
            max_length=4096,
            padding=True,
            truncation=False,
        )
        
        # Move to device
        # inputs = {k: v.to(reward_model.device) for k, v in inputs.items()}
        inputs = inputs.to(reward_model.device)
        print(inputs)
        # Get reward using the official method
        # hidden_states = reward_model.model(**inputs).last_hidden_state
        # reward = reward_model.score(hidden_states)[:, -1]
        reward = reward_model(**inputs).logits.squeeze(-1)
        print(reward.shape)
        print(f"Reward score: {reward}")
    
    print("Test completed successfully!")


if __name__ == "__main__":
    # Test with instruction following model
    model_path = "/data/liubiao/llm/huggingface/qwen_rm/qwen-rm-instruction_following"

    test_reward_model(model_path)