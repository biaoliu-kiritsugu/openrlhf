#!/usr/bin/env python3
"""
批处理版权重生成脚本 - Accelerate多卡版本
"""

import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from datasets import load_dataset, Dataset
import os
from tqdm import tqdm
import numpy as np
from accelerate import Accelerator
from accelerate.utils import gather_object
from torch.utils.data import DataLoader

# 配置
# HG_PATH = '/data/liubiao/llm/huggingface/'
HG_PATH = '/data/liubiao/local_huggingface/'
MODELS = {
    'helpfulness': 'qwen_rm/qwen-rm-helpfulness',
    'honesty': 'qwen_rm/qwen-rm-honesty', 
    'instruction_following': 'qwen_rm/qwen-rm-instruction_following',
    'truthfulness': 'qwen_rm/qwen-rm-truthfulness'
}

class BatchRewardEvaluator:
    def __init__(self, hg_path, models_dict, batch_size=8, accelerator=None):
        self.accelerator = accelerator
        self.batch_size = batch_size
        self.models = {}
        self.tokenizers = {}
        
        for name, path in models_dict.items():
            full_path = os.path.join(hg_path, path)
            if self.accelerator.is_main_process:
                print(f"Loading {name}...")
            
            tokenizer = AutoTokenizer.from_pretrained(full_path)
            if tokenizer.pad_token is None:
                tokenizer.pad_token = tokenizer.eos_token
            
            model = AutoModelForSequenceClassification.from_pretrained(
                full_path, num_labels=1, torch_dtype=torch.bfloat16,
                attn_implementation="flash_attention_2", use_cache=False
            )
            
            model.config.pad_token = tokenizer.eos_token
            model.config.pad_token_id = tokenizer.eos_token_id

            # 使用accelerator准备模型
            model = self.accelerator.prepare(model)
            model.eval()
            
            self.tokenizers[name] = tokenizer
            self.models[name] = model
    
    def evaluate_batch(self, texts, model_name):
        """批量评估文本"""
        tokenizer = self.tokenizers[model_name]
        model = self.models[model_name]
        
        # 批量tokenize
        inputs = tokenizer(
            texts, return_tensors="pt", max_length=4096,
            truncation=True, padding=True, padding_side="left"
        ).to(self.accelerator.device)
        
        with torch.no_grad():
            # outputs = model.module(**inputs)
            # print(outputs)
            # rewards = model.module.score(outputs.last_hidden_state)[:, -1]
            rewards = model(**inputs).logits.squeeze(-1)
            return rewards.float().cpu().numpy()
    
    def process_dataset(self, dataset):
        """处理整个数据集"""
        # 准备所有文本 - 使用chat template格式化chosen
        texts = []
        # 使用第一个tokenizer的chat template
        tokenizer = list(self.tokenizers.values())[0]
        
        for example in dataset:
            chosen = example['chosen']
            formatted_text = tokenizer.apply_chat_template(
                chosen, tokenize=False, add_generation_prompt=False
            )
            texts.append(formatted_text)
        
        # 创建数据集和数据加载器用于分布式处理
        text_dataset = Dataset.from_dict({"text": texts, "idx": list(range(len(texts)))})
        dataloader = DataLoader(text_dataset, batch_size=self.batch_size, shuffle=False)
        
        # 使用accelerator准备数据加载器
        dataloader = self.accelerator.prepare(dataloader)
        
        # 为每个模型批量处理
        all_scores = {}
        for model_name in self.models.keys():
            if self.accelerator.is_main_process:
                print(f"Processing with {model_name}...")
            
            local_scores = []
            local_indices = []
            
            for batch in tqdm(dataloader, disable=not self.accelerator.is_local_main_process):
                batch_texts = batch['text']
                batch_indices = batch['idx']
                
                batch_scores = self.evaluate_batch(batch_texts, model_name)
                local_scores.extend(batch_scores)
                local_indices.extend(batch_indices.cpu().numpy())
            
            # 收集所有进程的结果
            gathered_scores = gather_object(local_scores)
            gathered_indices = gather_object(local_indices)
            
            # 只在主进程中整理结果
            if self.accelerator.is_main_process:
                # 将scores按照原始索引排序
                scores_dict = dict(zip(gathered_indices, gathered_scores))
                sorted_scores = [scores_dict[i] for i in range(len(texts))]
                all_scores[model_name] = sorted_scores
        
        # 只在主进程中进行后续处理
        if self.accelerator.is_main_process:
            # 将所有分数转换为numpy数组进行归一化
            weights_matrix = np.array([
                all_scores['helpfulness'],
                all_scores['honesty'], 
                all_scores['instruction_following'],
                all_scores['truthfulness']
            ]).T  # 转置，使得每一行是一个样本
            
            print(f"Original weights statistics:")
            print(f"Shape: {weights_matrix.shape}")
            print(f"Mean: {np.mean(weights_matrix, axis=0)}")
            print(f"Std: {np.std(weights_matrix, axis=0)}")
            
            # 对每种奖励分数进行均值方差归一化 (z-score normalization)
            normalized_weights = np.zeros_like(weights_matrix)
            for i in range(weights_matrix.shape[1]):  # 对每一列（每种奖励）进行归一化
                mean = np.mean(weights_matrix[:, i])
                std = np.std(weights_matrix[:, i])
                if std > 0:  # 避免除零
                    normalized_weights[:, i] = (weights_matrix[:, i] - mean) / std
                else:
                    normalized_weights[:, i] = weights_matrix[:, i] - mean
            
            print(f"Normalized weights statistics:")
            print(f"Mean: {np.mean(normalized_weights, axis=0)}")
            print(f"Std: {np.std(normalized_weights, axis=0)}")
            
            # 组合结果
            results = []
            for i, example in enumerate(dataset):
                weights = normalized_weights[i].tolist()
                result = {**example, 'weights': weights}
                results.append(result)
            
            return results
        else:
            return None

def main():
    # 初始化accelerator
    accelerator = Accelerator()
    
    if accelerator.is_main_process:
        print("Starting batch weight generation with Accelerate...")
        print(f"Number of processes: {accelerator.num_processes}")
    
    # 加载数据集
    dataset = load_dataset("HuggingFaceH4/ultrafeedback_binarized", split="test_prefs")
    
    # 测试模式：只处理前500个样本
    test_mode = False
    if test_mode:
        dataset = dataset.select(range(50))
        if accelerator.is_main_process:
            print(f"Test mode: processing {len(dataset)} samples")
    
    # 初始化评估器
    evaluator = BatchRewardEvaluator(HG_PATH, MODELS, batch_size=256, accelerator=accelerator)
    
    # 处理数据集
    results = evaluator.process_dataset(dataset)
    
    # 只在主进程中保存结果
    if accelerator.is_main_process and results is not None:
        # 保存结果
        output_path = "./ultra_feedback/datasets/ultrafeedback_with_weights_batch_test"
        if test_mode:
            output_path += "_test"
        
        weighted_dataset = Dataset.from_list(results)
        weighted_dataset.save_to_disk(output_path)
        
        print(f"Dataset saved to {output_path}")
        
        # 统计信息
        weights_array = np.array([r['weights'] for r in results])
        print(f"\nFinal normalized weight statistics:")
        print(f"Shape: {weights_array.shape}")
        print(f"Mean: {np.mean(weights_array, axis=0)}")
        print(f"Std: {np.std(weights_array, axis=0)}")
        print(f"Min: {np.min(weights_array, axis=0)}")
        print(f"Max: {np.max(weights_array, axis=0)}")
        
        # 显示样本
        print(f"\nFirst 3 examples (normalized weights):")
        for i in range(min(3, len(results))):
            weights_formatted = [f"{w:.4f}" for w in results[i]['weights']]
            print(f"Example {i+1} weights: {weights_formatted}")

if __name__ == "__main__":
    main()
