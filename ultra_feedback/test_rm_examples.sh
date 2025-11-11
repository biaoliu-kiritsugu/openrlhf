#!/bin/bash

# Reward Model Testing Examples
# This script demonstrates how to use the test_rm.py script for various testing scenarios

set -x

# Set environment variables
export HF_HOME=/ssd/liubiao/huggingface
export HF_ENDPOINT=https://hf-mirror.com
export CUDA_VISIBLE_DEVICES=4,5,6,7

# Example 1: Interactive testing mode
echo "=== Example 1: Interactive Testing Mode ==="
echo "This will start an interactive session where you can test texts manually"
echo "python ultra_feedback/test_rm.py --model_path ./checkpoint-1.7B/qwen-rm-instruction_following --interactive"
echo ""

# Example 2: Test a single text
echo "=== Example 2: Single Text Testing ==="
echo "Testing a single text with the reward model"
python ultra_feedback/test_rm.py \
    --model_path ./checkpoint-1.7B/qwen-rm-instruction_following \
    --single_test "Please explain quantum computing in simple terms. Quantum computing is a revolutionary technology that uses quantum mechanical phenomena to process information in ways that classical computers cannot." \
    --bf16 \
    --max_len 4096
echo ""

# Example 3: Test with a sample dataset
echo "=== Example 3: Batch Testing with Dataset ==="
echo "Creating a sample test dataset..."

# Create a sample test file
cat > sample_test.jsonl << 'EOF'
{"prompt": "What is the capital of France?", "chosen": "The capital of France is Paris.", "rejected": "I don't know the capital of France."}
{"prompt": "Explain photosynthesis.", "chosen": "Photosynthesis is the process by which plants convert sunlight into energy.", "rejected": "Photosynthesis is when plants eat dirt."}
{"prompt": "How do you make coffee?", "chosen": "To make coffee, you need to grind coffee beans and brew them with hot water.", "rejected": "You just add water to instant coffee powder."}
EOF

echo "Testing with sample dataset..."
python ultra_feedback/test_rm.py \
    --model_path ./checkpoint-1.7B/qwen-rm-instruction_following \
    --test_file sample_test.jsonl \
    --output_file test_results.json \
    --bf16 \
    --max_len 4096
echo ""

# Example 4: Test with actual UltraFeedback dataset
echo "=== Example 4: Testing with UltraFeedback Dataset ==="
echo "Testing with actual instruction following pairs..."

# Check if the dataset exists
if [ -f "/ssd/liubiao/ric/ultrafeedback/datasets/instruction_following_pairs.jsonl" ]; then
    echo "Testing with instruction following pairs dataset..."
    python ultra_feedback/test_rm.py \
        --model_path ./checkpoint-1.7B/qwen-rm-instruction_following \
        --test_file /ssd/liubiao/ric/ultrafeedback/datasets/instruction_following_pairs.jsonl \
        --output_file instruction_following_test_results.json \
        --bf16 \
        --max_len 4096 \
        --batch_size 16
else
    echo "Dataset not found at /ssd/liubiao/ric/ultrafeedback/datasets/instruction_following_pairs.jsonl"
fi
echo ""

# Example 5: Test with different model configurations
echo "=== Example 5: Testing with Different Configurations ==="
echo "Testing with 4-bit quantization..."
python ultra_feedback/test_rm.py \
    --model_path ./checkpoint-1.7B/qwen-rm-instruction_following \
    --single_test "Write a short poem about spring." \
    --load_in_4bit \
    --max_len 2048
echo ""

# Example 6: Compare different reward models
echo "=== Example 6: Comparing Different Reward Models ==="

# Test with instruction following model
echo "Testing with instruction following model..."
python ultra_feedback/test_rm.py \
    --model_path ./checkpoint-1.7B/qwen-rm-instruction_following \
    --single_test "Explain the theory of relativity." \
    --bf16 \
    --max_len 4096

# Test with honesty model
echo "Testing with honesty model..."
python ultra_feedback/test_rm.py \
    --model_path ./checkpoint-1.7B/qwen-rm-honesty \
    --single_test "Explain the theory of relativity." \
    --bf16 \
    --max_len 4096

# Test with truthfulness model
echo "Testing with truthfulness model..."
python ultra_feedback/test_rm.py \
    --model_path ./checkpoint-1.7B/qwen-rm-truthfulness \
    --single_test "Explain the theory of relativity." \
    --bf16 \
    --max_len 4096

# Test with helpfulness model
echo "Testing with helpfulness model..."
python ultra_feedback/test_rm.py \
    --model_path ./checkpoint-1.7B/qwen-rm-helpfulness \
    --single_test "Explain the theory of relativity." \
    --bf16 \
    --max_len 4096
echo ""

# Example 7: Performance testing
echo "=== Example 7: Performance Testing ==="
echo "Testing with different batch sizes..."

for batch_size in 1 4 8 16; do
    echo "Testing with batch size: $batch_size"
    python ultra_feedback/test_rm.py \
        --model_path ./checkpoint-1.7B/qwen-rm-instruction_following \
        --test_file sample_test.jsonl \
        --batch_size $batch_size \
        --bf16 \
        --max_len 4096
done
echo ""

# Clean up
echo "=== Cleaning up ==="
rm -f sample_test.jsonl
echo "Sample test file removed."
echo ""

echo "=== Testing Examples Completed ==="
echo "Check the output files for detailed results:"
echo "- test_results.json"
echo "- instruction_following_test_results.json"
echo ""
echo "You can also run the interactive mode for manual testing:"
echo "python ultra_feedback/test_rm.py --model_path ./checkpoint-1.7B/qwen-rm-instruction_following --interactive" 