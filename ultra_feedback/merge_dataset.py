#!/usr/bin/env python3
"""
合并train和test数据集，创建可以通过load_dataset加载的数据集
"""

from datasets import Dataset, DatasetDict, load_from_disk
import os

def merge_datasets(train_path, test_path, output_path):
    """
    合并train和test数据集
    
    Args:
        train_path: 训练集路径
        test_path: 测试集路径
        output_path: 输出路径
    """
    print("Loading datasets...")
    
    # 加载两个数据集
    train_dataset = load_from_disk(train_path)
    test_dataset = load_from_disk(test_path)
    
    print(f"Train dataset size: {len(train_dataset)}")
    print(f"Test dataset size: {len(test_dataset)}")
    
    # 创建DatasetDict，包含train和test split
    dataset_dict = DatasetDict({
        'train_prefs': train_dataset,
        'test_prefs': test_dataset
    })
    
    # 保存为可以通过load_dataset加载的格式
    print(f"Saving merged dataset to {output_path}...")
    dataset_dict.save_to_disk(output_path)
    
    # 验证数据集
    print("\nVerifying dataset...")
    print(f"Dataset splits: {list(dataset_dict.keys())}")
    print(f"Train size: {len(dataset_dict['train_prefs'])}")
    print(f"Test size: {len(dataset_dict['test_prefs'])}")
    
    # 显示数据集信息
    print("\nDataset info:")
    print(dataset_dict)
    
    # 显示样本
    print("\nSample from train split:")
    sample = dataset_dict['train_prefs'][0]
    print(f"Keys: {list(sample.keys())}")
    if 'weights' in sample:
        print(f"Weights: {sample['weights']}")
    
    return dataset_dict

def push_to_hub(dataset_dict, repo_name, private=True):
    """
    将数据集推送到Hugging Face Hub
    
    Args:
        dataset_dict: DatasetDict对象
        repo_name: 仓库名称，例如 "username/dataset-name"
        private: 是否设为私有仓库
    """
    print(f"\nPushing dataset to Hugging Face Hub: {repo_name}")
    dataset_dict.push_to_hub(repo_name, private=private)
    print("Done!")

def create_loadable_dataset(dataset_dict, output_path):
    """
    创建可以通过 load_dataset 加载的数据集格式
    """
    import os
    
    # 为每个 split 创建单独的目录
    for split_name, dataset in dataset_dict.items():
        split_path = os.path.join(output_path, split_name)
        os.makedirs(split_path, exist_ok=True)
        
        # 保存为 parquet 格式
        dataset.to_parquet(os.path.join(split_path, "data.parquet"))
    
    # 创建数据集配置文件
    import json
    config = {
        "splits": list(dataset_dict.keys()),
        "format": "parquet"
    }
    
    with open(os.path.join(output_path, "dataset_info.json"), "w") as f:
        json.dump(config, f)


def main():
    # 设置路径
    train_path = "./ultra_feedback/datasets/ultrafeedback_with_weights_batch"  # 修改为你的实际路径
    test_path = "./ultra_feedback/datasets/ultrafeedback_with_weights_batch_test"    # 修改为你的实际路径
    output_path = "./ultra_feedback/datasets/ultrafeedback_with_weights"
    
    # 合并数据集
    # dataset_dict = merge_datasets(train_path, test_path, output_path)

    # 测试加载
    print("\nTesting load_dataset...")
    from datasets import load_dataset
    # train_dataset = load_dataset(output_path, split="train_prefs")
    # test_dataset = load_dataset(output_path, split="test_prefs")
    data_set = load_from_disk(output_path)
    train_dataset = data_set['train_prefs']
    test_dataset = data_set['test_prefs']
    
    print(data_set)
    print(train_dataset)
    print(f"\nLoaded train size: {len(train_dataset)}")
    print(f"Loaded test size: {len(test_dataset)}")
    
    # 如果要推送到Hugging Face Hub（可选）
    # push_to_hub(dataset_dict, "your-username/ultrafeedback-with-weights", private=True)

if __name__ == "__main__":
    main()
