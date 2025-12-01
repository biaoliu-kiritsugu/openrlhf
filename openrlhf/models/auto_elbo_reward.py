"""
AutoModel风格的ELBO Reward Model加载器
提供简洁的from_pretrained接口
"""

import torch
import torch.nn as nn
from transformers import AutoTokenizer, AutoConfig, AutoModel
from typing import Optional, Dict, Any


class AutoELBORewardModel:
    """
    AutoModel风格的ELBO Reward Model加载器
    
    使用方式:
        from openrlhf.models.auto_elbo_reward import AutoELBORewardModel
        
        # 加载模型
        model = AutoELBORewardModel.from_pretrained("path/to/checkpoint")
        
        # 加载tokenizer
        tokenizer = AutoELBORewardModel.get_tokenizer("path/to/checkpoint")
    """
    
    @classmethod
    def from_pretrained(
        cls,
        model_path: str,
        device_map: str = "auto",
        bf16: bool = True,
        load_in_4bit: bool = False,
        packing_samples: bool = True,
        trust_remote_code: bool = True,
        **kwargs
    ) -> nn.Module:
        """
        从预训练checkpoint加载ELBO reward model
        
        Args:
            model_path: 模型checkpoint路径
            device_map: 设备映射策略（默认: "auto"）
            bf16: 是否使用bfloat16精度（默认: True）
            load_in_4bit: 是否使用4bit量化加载（默认: False）
            packing_samples: 是否使用样本打包（默认: False）
            trust_remote_code: 是否信任远程代码（默认: True）
            **kwargs: 其他传递给from_pretrained的参数
        
        Returns:
            加载好的模型实例
            
        示例:
            >>> model = AutoELBORewardModel.from_pretrained("path/to/checkpoint")
            >>> model.eval()
        """
        # 从config读取模型参数
        config = AutoConfig.from_pretrained(model_path, trust_remote_code=trust_remote_code)
        
        # 获取ELBO特定参数
        num_objectives = getattr(config, 'num_objectives', 4)
        latent_dim = getattr(config, 'latent_dim', 32)
        value_head_prefix = getattr(config, 'value_head_prefix', 'score')
        assistant_token_ids = getattr(config, 'assistant_token_ids', None)
        
        # 动态构建CausalRewardModel类
        base_class = AutoModel._model_mapping[type(config)]
        base_pretrained_class = base_class.__base__
        
        # 导入构建函数
        from .causal_reward_model import _get_causal_reward_model
        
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
        
        # 处理量化配置
        quantization_config = None
        if load_in_4bit:
            from transformers import BitsAndBytesConfig
            quantization_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.bfloat16,
            )
        
        # 加载模型权重
        model = model_class.from_pretrained(
            model_path,
            config=config,
            torch_dtype=torch.bfloat16 if bf16 else torch.float16,
            device_map=device_map,
            trust_remote_code=trust_remote_code,
            quantization_config=quantization_config,
            **kwargs
        )
        
        model.eval()
        return model
    
    @staticmethod
    def get_tokenizer(model_path: str, padding_side: str = "left", **kwargs) -> AutoTokenizer:
        """
        加载对应的tokenizer
        
        Args:
            model_path: 模型checkpoint路径
            padding_side: padding方向（默认: "left"）
            **kwargs: 其他传递给AutoTokenizer的参数
        
        Returns:
            配置好的tokenizer
            
        示例:
            >>> tokenizer = AutoELBORewardModel.get_tokenizer("path/to/checkpoint")
        """
        tokenizer = AutoTokenizer.from_pretrained(
            model_path, 
            trust_remote_code=True,
            use_fast=True,
            **kwargs
        )
        tokenizer.padding_side = padding_side
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        return tokenizer
    
    @staticmethod
    def get_model_info(model_path: str) -> Dict[str, Any]:
        """
        获取模型的配置信息
        
        Args:
            model_path: 模型checkpoint路径
        
        Returns:
            包含模型配置信息的字典
            
        示例:
            >>> info = AutoELBORewardModel.get_model_info("path/to/checkpoint")
            >>> print(f"Objectives: {info['num_objectives']}")
        """
        config = AutoConfig.from_pretrained(model_path, trust_remote_code=True)
        return {
            'num_objectives': getattr(config, 'num_objectives', 4),
            'latent_dim': getattr(config, 'latent_dim', 32),
            'value_head_prefix': getattr(config, 'value_head_prefix', 'score'),
            'assistant_token_ids': getattr(config, 'assistant_token_ids', None),
            'normalize_reward': getattr(config, 'normalize_reward', False),
            'hidden_size': config.hidden_size,
            'model_type': config.model_type,
        }


def load_elbo_reward_model(model_path: str, **kwargs) -> tuple:
    """
    便捷函数: 同时加载模型和tokenizer
    
    Args:
        model_path: 模型checkpoint路径
        **kwargs: 传递给from_pretrained的参数
    
    Returns:
        (model, tokenizer)元组
        
    示例:
        >>> from openrlhf.models.auto_elbo_reward import load_elbo_reward_model
        >>> model, tokenizer = load_elbo_reward_model("path/to/checkpoint")
    """
    model = AutoELBORewardModel.from_pretrained(model_path, **kwargs)
    tokenizer = AutoELBORewardModel.get_tokenizer(model_path)
    return model, tokenizer

