#!/usr/bin/env python3
"""
简化的ELBO Reward Model测试脚本
使用AutoModel风格的简单加载方式
"""

import torch
import argparse
from transformers import AutoTokenizer, AutoConfig, AutoModel


class ELBORewardModel:
    """
    ELBO Reward Model的简单封装类，提供类似AutoModel的加载接口
    """
    
    @classmethod
    def from_pretrained(cls, model_path, device_map="auto", **kwargs):
        """
        从预训练checkpoint加载ELBO reward model
        
        Args:
            model_path: 模型checkpoint路径
            device_map: 设备映射策略（默认: "auto"）
            **kwargs: 其他可选参数
        
        Returns:
            加载好的模型实例
        """
        # 从config读取模型参数
        config = AutoConfig.from_pretrained(model_path, trust_remote_code=True)
        
        # 获取ELBO特定参数
        num_objectives = getattr(config, 'num_objectives', 4)
        latent_dim = getattr(config, 'latent_dim', 32)
        value_head_prefix = getattr(config, 'value_head_prefix', 'score')
        packing_samples = kwargs.get('packing_samples', True)
        
        print(f"从配置加载参数:")
        print(f"  - num_objectives: {num_objectives}")
        print(f"  - latent_dim: {latent_dim}")
        print(f"  - value_head_prefix: {value_head_prefix}")
        
        # 动态构建CausalRewardModel类
        base_class = AutoModel._model_mapping[type(config)]
        base_pretrained_class = base_class.__base__
        
        # 获取assistant token ids
        assistant_token_ids = getattr(config, 'assistant_token_ids', None)
        
        # 导入构建函数
        from openrlhf.models.causal_reward_model import _get_causal_reward_model
        
        # 创建模型类
        model_class = _get_causal_reward_model(
            base_pretrained_class, 
            base_class, 
            value_head_prefix, 
            packing_samples,
            num_objectives, 
            latent_dim, 
            assistant_token_ids
        )
        
        # 加载模型权重
        bf16 = kwargs.get('bf16', True)
        model = model_class.from_pretrained(
            model_path,
            config=config,
            torch_dtype=torch.bfloat16 if bf16 else torch.float16,
            device_map=device_map,
            trust_remote_code=True,
        )
        
        model.eval()
        return model
    
    @staticmethod
    def get_tokenizer(model_path):
        """加载对应的tokenizer"""
        tokenizer = AutoTokenizer.from_pretrained(
            model_path, 
            trust_remote_code=True,
            use_fast=True
        )
        tokenizer.padding_side = "left"
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        return tokenizer


def test_simple(model_path, question=None, answer=None):
    """使用简化的API测试ELBO reward model"""
    
    print(f"加载模型: {model_path}\n")
    
    # 使用简单的API加载模型和tokenizer
    model = ELBORewardModel.from_pretrained(model_path)
    tokenizer = ELBORewardModel.get_tokenizer(model_path)
    
    # 准备测试数据
    if question is None:
        question = "什么是人工智能？"
    if answer is None:
        answer = "人工智能（AI）是计算机科学的一个分支，旨在创建能够执行通常需要人类智能的任务的系统。这些任务包括学习、推理、问题解决、感知和语言理解。"
    
    # 使用chat template格式化
    test_text = tokenizer.apply_chat_template(
        [{"role": "user", "content": question}, 
         {"role": "assistant", "content": answer}], 
        tokenize=False
    )
    
    print(f"测试问答对:")
    print(f"  问题: {question}")
    print(f"  回答: {answer[:50]}...")
    print(f"\n格式化后的文本:\n{test_text}\n")
    
    # 推理
    with torch.no_grad():
        # Tokenize
        inputs = tokenizer(
            test_text,
            return_tensors="pt",
            add_special_tokens=False,
            max_length=4096,
            padding=True,
            truncation=True,
        )
        
        # 移到模型设备
        device = next(model.parameters()).device
        inputs = {k: v.to(device) for k, v in inputs.items()}
        
        print(f"输入shape: {inputs['input_ids'].shape}")
        
        # 前向传播
        outputs = model(inputs["input_ids"], inputs["attention_mask"])
        
        # 提取结果
        causal_reward = outputs['causal_reward']
        weights = outputs['weights']
        latent_features = outputs['latent_features']
        
        print(f"\n=== 模型输出 ===")
        print(f"因果奖励分数: {causal_reward[0].item():.4f}")
        print(f"目标权重: {weights[0].cpu().float().numpy()}")
        print(f"潜在特征 (前5维): {latent_features[0][:5].cpu().float().numpy()}")
    
    print("\n✅ 测试完成!")
    return model, tokenizer


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="简化的ELBO Reward Model测试脚本")
    parser.add_argument(
        "--model_path",
        type=str,
        default="/data/liubiao/llm/OpenRLHF/ultra_feedback/checkpoint-Qwen3/qwen3_1e-3_mae_20251125142037",
        help="ELBO reward model checkpoint路径"
    )
    parser.add_argument(
        "--question",
        type=str,
        default=None,
        help="测试问题（可选）"
    )
    parser.add_argument(
        "--answer",
        type=str,
        default=None,
        help="测试答案（可选）"
    )
    
    args = parser.parse_args()
    
    try:
        test_simple(args.model_path, args.question, args.answer)
    except Exception as e:
        print(f"\n❌ 错误: {e}")
        import traceback
        traceback.print_exc()
        print("\n请检查:")
        print("  1. 模型路径是否正确")
        print("  2. 模型是否已正确训练和保存")
        print("  3. 依赖是否已安装")

