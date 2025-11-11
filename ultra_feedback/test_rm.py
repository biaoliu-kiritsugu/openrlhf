#!/usr/bin/env python3
"""
Reward Model Test Script

This script provides comprehensive testing for trained reward models.
It includes functionality for:
1. Single text reward scoring
2. Batch reward scoring
3. Comparison between chosen and rejected responses
4. Model statistics analysis
5. Interactive testing mode
"""

import argparse
import json
import os
import sys
from typing import List, Dict, Any, Optional
import torch
import numpy as np
from tqdm import tqdm

# Add the project root to the path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from openrlhf.models import get_llm_for_sequence_regression
from openrlhf.utils import get_tokenizer
from openrlhf.utils.logging_utils import init_logger

logger = init_logger(__name__)


class RewardModelTester:
    def __init__(self, args):
        """Initialize the reward model tester."""
        self.args = args
        
        # Load the reward model
        logger.info(f"Loading reward model from: {args.model_path}")
        self.reward_model = get_llm_for_sequence_regression(
            args.model_path,
            "reward",
            normalize_reward=args.normalize_reward,
            use_flash_attention_2=args.flash_attn,
            bf16=args.bf16,
            load_in_4bit=args.load_in_4bit,
            value_head_prefix=args.value_head_prefix,
            device_map="auto",
            packing_samples=args.packing_samples,
        )
        self.reward_model.eval()
        
        # Load tokenizer
        self.tokenizer = get_tokenizer(
            args.model_path, 
            self.reward_model, 
            "left", 
            None, 
            use_fast=not args.disable_fast_tokenizer
        )
        
        self.max_length = args.max_len
        self.batch_size = args.batch_size
        
        logger.info(f"Model loaded successfully. Max length: {self.max_length}, Batch size: {self.batch_size}")
        
        # Print model statistics if available
        if hasattr(self.reward_model, 'mean') and hasattr(self.reward_model, 'std'):
            logger.info(f"Model normalization - Mean: {self.reward_model.mean}, Std: {self.reward_model.std}")
    
    def tokenize_texts(self, texts: List[str], device: str = None) -> Dict[str, torch.Tensor]:
        """Tokenize a list of texts."""
        if device is None:
            device = self.reward_model.device
            
        batch = self.tokenizer(
            texts,
            return_tensors="pt",
            add_special_tokens=False,
            max_length=self.max_length,
            padding=True,
            truncation=True,
        )
        return {k: v.to(device) for k, v in batch.items()}
    
    def get_rewards(self, texts: List[str]) -> List[float]:
        """Get rewards for a list of texts."""
        if not texts:
            return []
            
        rewards = []
        with torch.no_grad():
            for i in range(0, len(texts), self.batch_size):
                batch_texts = texts[i:i + self.batch_size]
                inputs = self.tokenize_texts(batch_texts)
                
                # Get rewards
                batch_rewards = self.reward_model(inputs["input_ids"], inputs["attention_mask"])
                rewards.extend(batch_rewards.tolist())
                
        return rewards
    
    def test_single_text(self, text: str) -> float:
        """Test a single text and return its reward score."""
        rewards = self.get_rewards([text])
        return rewards[0] if rewards else 0.0
    
    def test_comparison(self, prompt: str, chosen: str, rejected: str) -> Dict[str, Any]:
        """Compare chosen and rejected responses for a given prompt."""
        chosen_text = f"{prompt}\n{chosen}"
        rejected_text = f"{prompt}\n{rejected}"
        
        chosen_reward = self.test_single_text(chosen_text)
        rejected_reward = self.test_single_text(rejected_text)
        
        return {
            "prompt": prompt,
            "chosen": chosen,
            "rejected": rejected,
            "chosen_reward": chosen_reward,
            "rejected_reward": rejected_reward,
            "reward_diff": chosen_reward - rejected_reward,
            "correct_ranking": chosen_reward > rejected_reward
        }
    
    def test_batch_from_file(self, file_path: str) -> List[Dict[str, Any]]:
        """Test a batch of examples from a JSONL file."""
        results = []
        
        with open(file_path, 'r', encoding='utf-8') as f:
            lines = f.readlines()
        
        logger.info(f"Testing {len(lines)} examples from {file_path}")
        
        for i, line in enumerate(tqdm(lines, desc="Processing examples")):
            try:
                data = json.loads(line.strip())
                
                # Handle different data formats
                if 'chosen' in data and 'rejected' in data:
                    # UltraFeedback format
                    prompt = data.get('prompt', '')
                    chosen = data['chosen']
                    rejected = data['rejected']
                    result = self.test_comparison(prompt, chosen, rejected)
                    result['line_number'] = i + 1
                    results.append(result)
                elif 'input' in data and 'output' in data:
                    # Single text format
                    text = f"{data['input']}\n{data['output']}"
                    reward = self.test_single_text(text)
                    result = {
                        'input': data['input'],
                        'output': data['output'],
                        'reward': reward,
                        'line_number': i + 1
                    }
                    results.append(result)
                else:
                    logger.warning(f"Unknown data format at line {i + 1}: {data}")
                    
            except json.JSONDecodeError as e:
                logger.error(f"JSON decode error at line {i + 1}: {e}")
            except Exception as e:
                logger.error(f"Error processing line {i + 1}: {e}")
        
        return results
    
    def analyze_results(self, results: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Analyze test results and compute statistics."""
        if not results:
            return {}
        
        # Extract rewards for analysis
        rewards = []
        reward_diffs = []
        correct_rankings = []
        
        for result in results:
            if 'reward' in result:
                rewards.append(result['reward'])
            elif 'chosen_reward' in result and 'rejected_reward' in result:
                rewards.extend([result['chosen_reward'], result['rejected_reward']])
                reward_diffs.append(result['reward_diff'])
                correct_rankings.append(result['correct_ranking'])
        
        analysis = {
            'total_examples': len(results),
            'reward_stats': {
                'mean': np.mean(rewards) if rewards else 0,
                'std': np.std(rewards) if rewards else 0,
                'min': np.min(rewards) if rewards else 0,
                'max': np.max(rewards) if rewards else 0,
            }
        }
        
        if reward_diffs:
            analysis['comparison_stats'] = {
                'mean_diff': np.mean(reward_diffs),
                'std_diff': np.std(reward_diffs),
                'correct_ranking_rate': np.mean(correct_rankings),
                'total_comparisons': len(reward_diffs)
            }
        
        return analysis
    
    def interactive_mode(self):
        """Run interactive testing mode."""
        print("\n=== Interactive Reward Model Testing ===")
        print("Enter 'quit' to exit, 'help' for commands")
        
        while True:
            try:
                command = input("\nEnter command (help/quit/single/compare): ").strip().lower()
                
                if command == 'quit':
                    break
                elif command == 'help':
                    print("Commands:")
                    print("  single <text> - Test a single text")
                    print("  compare <prompt> | <chosen> | <rejected> - Compare two responses")
                    print("  quit - Exit the program")
                elif command == 'single':
                    text = input("Enter text to test: ").strip()
                    if text:
                        reward = self.test_single_text(text)
                        print(f"Reward: {reward:.4f}")
                elif command == 'compare':
                    prompt = input("Enter prompt: ").strip()
                    chosen = input("Enter chosen response: ").strip()
                    rejected = input("Enter rejected response: ").strip()
                    
                    if prompt and chosen and rejected:
                        result = self.test_comparison(prompt, chosen, rejected)
                        print(f"Chosen reward: {result['chosen_reward']:.4f}")
                        print(f"Rejected reward: {result['rejected_reward']:.4f}")
                        print(f"Difference: {result['reward_diff']:.4f}")
                        print(f"Correct ranking: {result['correct_ranking']}")
                else:
                    print("Unknown command. Type 'help' for available commands.")
                    
            except KeyboardInterrupt:
                print("\nExiting...")
                break
            except Exception as e:
                print(f"Error: {e}")


def main():
    parser = argparse.ArgumentParser(description="Test trained reward model")
    
    # Model parameters
    parser.add_argument("--model_path", type=str, required=True, help="Path to the trained reward model")
    parser.add_argument("--normalize_reward", action="store_true", default=False, help="Enable reward normalization")
    parser.add_argument("--value_head_prefix", type=str, default="score", help="Value head prefix")
    parser.add_argument("--max_len", type=int, default=2048, help="Maximum sequence length")
    
    # Performance parameters
    parser.add_argument("--load_in_4bit", action="store_true", default=False, help="Load model in 4-bit precision")
    parser.add_argument("--bf16", action="store_true", default=False, help="Enable bfloat16")
    parser.add_argument("--flash_attn", action="store_true", default=False, help="Enable FlashAttention2")
    parser.add_argument("--disable_fast_tokenizer", action="store_true", default=False, help="Disable fast tokenizer")
    parser.add_argument("--packing_samples", action="store_true", default=False, help="Enable packing samples")
    parser.add_argument("--batch_size", type=int, default=8, help="Batch size for inference")
    
    # Testing parameters
    parser.add_argument("--test_file", type=str, help="Path to test file (JSONL format)")
    parser.add_argument("--output_file", type=str, help="Path to save test results")
    parser.add_argument("--interactive", action="store_true", default=False, help="Run in interactive mode")
    parser.add_argument("--single_test", type=str, help="Test a single text")
    
    args = parser.parse_args()
    
    # Initialize tester
    tester = RewardModelTester(args)
    
    # Run tests based on arguments
    if args.interactive:
        tester.interactive_mode()
    elif args.single_test:
        reward = tester.test_single_text(args.single_test)
        print(f"Reward for text: {reward:.4f}")
    elif args.test_file:
        results = tester.test_batch_from_file(args.test_file)
        analysis = tester.analyze_results(results)
        
        # Print analysis
        print("\n=== Test Results Analysis ===")
        print(f"Total examples: {analysis.get('total_examples', 0)}")
        
        reward_stats = analysis.get('reward_stats', {})
        print(f"Reward statistics:")
        print(f"  Mean: {reward_stats.get('mean', 0):.4f}")
        print(f"  Std: {reward_stats.get('std', 0):.4f}")
        print(f"  Min: {reward_stats.get('min', 0):.4f}")
        print(f"  Max: {reward_stats.get('max', 0):.4f}")
        
        comparison_stats = analysis.get('comparison_stats', {})
        if comparison_stats:
            print(f"Comparison statistics:")
            print(f"  Mean difference: {comparison_stats.get('mean_diff', 0):.4f}")
            print(f"  Correct ranking rate: {comparison_stats.get('correct_ranking_rate', 0):.2%}")
            print(f"  Total comparisons: {comparison_stats.get('total_comparisons', 0)}")
        
        # Save results if output file specified
        if args.output_file:
            with open(args.output_file, 'w', encoding='utf-8') as f:
                json.dump({
                    'results': results,
                    'analysis': analysis
                }, f, indent=2, ensure_ascii=False)
            print(f"\nResults saved to: {args.output_file}")
    else:
        print("No test specified. Use --interactive, --single_test, or --test_file")
        print("Use --help for more information")


if __name__ == "__main__":
    main() 