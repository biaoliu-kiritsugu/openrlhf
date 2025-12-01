#!/usr/bin/env python3
"""
超简洁的ELBO Reward Model测试脚本
使用AutoModel风格的API: AutoELBORewardModel.from_pretrained()
"""

import torch
import argparse
from openrlhf.models.auto_elbo_reward import AutoELBORewardModel


def main():
    parser = argparse.ArgumentParser(description="ELBO Reward Model测试（AutoModel风格）")
    parser.add_argument(
        "--model_path",
        type=str,
        default="/data/liubiao/llm/OpenRLHF/ultra_feedback/checkpoint-Qwen3/qwen3_1e-8_softmax_20251120213623",
        help="模型checkpoint路径"
    )
    parser.add_argument("--question", type=str, default=None, help="测试问题")
    parser.add_argument("--answer", type=str, default=None, help="测试答案")
    args = parser.parse_args()
    
    # ========== 1. 简洁的加载方式 ==========
    print("=" * 60)
    print("加载ELBO Reward Model")
    print("=" * 60)
    
    # 查看模型信息
    info = AutoELBORewardModel.get_model_info(args.model_path)
    print(f"\n模型配置:")
    for key, value in info.items():
        if key != 'assistant_token_ids':
            print(f"  {key}: {value}")
    
    # 加载模型（只需一行！）
    print(f"\n从 {args.model_path} 加载模型...")
    model = AutoELBORewardModel.from_pretrained(args.model_path)
    
    # 加载tokenizer（只需一行！）
    tokenizer = AutoELBORewardModel.get_tokenizer(args.model_path)
    print("✅ 加载完成\n")
    
    # ========== 2. 准备测试数据 ==========
    question = args.question or "什么是人工智能？"
    answer = args.answer or "人工智能（AI）是计算机科学的一个分支，旨在创建能够执行通常需要人类智能的任务的系统。这些任务包括学习、推理、问题解决、感知和语言理解。"
    
    print("=" * 60)
    print("测试数据")
    print("=" * 60)
    print(f"问题: {question}")
    print(f"答案: {answer[:50]}...")
    
    # 格式化为chat模板
    messages = [
        {"role": "user", "content": question},
        {"role": "assistant", "content": answer}
    ]
    text = tokenizer.apply_chat_template(messages, tokenize=False)
    print(f"\n格式化文本:\n{text}\n")
    
    # ========== 3. 推理 ==========
    print("=" * 60)
    print("模型推理")
    print("=" * 60)
    
    with torch.no_grad():
        # Tokenize
        inputs = tokenizer(
            text,
            return_tensors="pt",
            add_special_tokens=False,
            max_length=4096,
            truncation=True,
        )
        
        # 移到模型设备
        device = next(model.parameters()).device
        inputs = {k: v.to(device) for k, v in inputs.items()}
        
        # 前向传播
        outputs = model(inputs["input_ids"], inputs["attention_mask"])
    
    # ========== 4. 显示结果 ==========
    print(f"\n输入shape: {inputs['input_ids'].shape}")
    print("\n" + "=" * 60)
    print("推理结果")
    print("=" * 60)
    print(f"因果奖励分数:    {outputs['causal_reward'][0].item():.4f}")
    print(f"目标权重:        {outputs['weights'][0].cpu().float().numpy()}")
    print(f"潜在特征(前5维): {outputs['latent_features'][0][:5].cpu().float().numpy()}")
    print("\n✅ 测试完成!")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"\n❌ 错误: {e}")
        import traceback
        traceback.print_exc()

