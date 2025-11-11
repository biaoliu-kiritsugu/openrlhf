# Reward Model Testing Scripts

This directory contains scripts for testing trained reward models in the OpenRLHF framework.

## Files

- `test_rm.py`: Main testing script for reward models
- `test_rm_examples.sh`: Example usage script with various testing scenarios
- `train_rm.sh`: Training script for reward models (reference)

## Quick Start

### 1. Interactive Testing

Test your reward model interactively:

```bash
python ultra_feedback/test_rm.py \
    --model_path ./checkpoint-1.7B/qwen-rm-instruction_following \
    --interactive
```

### 2. Single Text Testing

Test a single text:

```bash
python ultra_feedback/test_rm.py \
    --model_path ./checkpoint-1.7B/qwen-rm-instruction_following \
    --single_test "Your text here" \
    --bf16 \
    --max_len 4096
```

### 3. Batch Testing

Test with a JSONL file:

```bash
python ultra_feedback/test_rm.py \
    --model_path ./checkpoint-1.7B/qwen-rm-instruction_following \
    --test_file your_test_data.jsonl \
    --output_file results.json \
    --bf16 \
    --max_len 4096
```

## Supported Data Formats

### UltraFeedback Format
```json
{"prompt": "What is the capital of France?", "chosen": "The capital of France is Paris.", "rejected": "I don't know."}
```

### Single Text Format
```json
{"input": "What is the capital of France?", "output": "The capital of France is Paris."}
```

## Command Line Arguments

### Model Parameters
- `--model_path`: Path to the trained reward model (required)
- `--normalize_reward`: Enable reward normalization
- `--value_head_prefix`: Value head prefix (default: "score")
- `--max_len`: Maximum sequence length (default: 2048)

### Performance Parameters
- `--load_in_4bit`: Load model in 4-bit precision
- `--bf16`: Enable bfloat16
- `--flash_attn`: Enable FlashAttention2
- `--disable_fast_tokenizer`: Disable fast tokenizer
- `--packing_samples`: Enable packing samples
- `--batch_size`: Batch size for inference (default: 8)

### Testing Parameters
- `--test_file`: Path to test file (JSONL format)
- `--output_file`: Path to save test results
- `--interactive`: Run in interactive mode
- `--single_test`: Test a single text

## Example Usage

### Run All Examples
```bash
bash ultra_feedback/test_rm_examples.sh
```

### Test Different Models
```bash
# Instruction following model
python ultra_feedback/test_rm.py \
    --model_path ./checkpoint-1.7B/qwen-rm-instruction_following \
    --single_test "Explain quantum computing" \
    --bf16

# Honesty model
python ultra_feedback/test_rm.py \
    --model_path ./checkpoint-1.7B/qwen-rm-honesty \
    --single_test "Explain quantum computing" \
    --bf16

# Truthfulness model
python ultra_feedback/test_rm.py \
    --model_path ./checkpoint-1.7B/qwen-rm-truthfulness \
    --single_test "Explain quantum computing" \
    --bf16

# Helpfulness model
python ultra_feedback/test_rm.py \
    --model_path ./checkpoint-1.7B/qwen-rm-helpfulness \
    --single_test "Explain quantum computing" \
    --bf16
```

## Output Analysis

The script provides comprehensive analysis including:

- **Reward Statistics**: Mean, standard deviation, min, max
- **Comparison Statistics**: Mean difference, correct ranking rate
- **Detailed Results**: Individual scores for each example

### Sample Output
```
=== Test Results Analysis ===
Total examples: 100
Reward statistics:
  Mean: 0.2345
  Std: 0.1234
  Min: -0.5678
  Max: 0.8901
Comparison statistics:
  Mean difference: 0.3456
  Correct ranking rate: 85.00%
  Total comparisons: 50
```

## Interactive Mode Commands

When running in interactive mode, you can use these commands:

- `help`: Show available commands
- `single`: Test a single text
- `compare`: Compare chosen and rejected responses
- `quit`: Exit the program

## Troubleshooting

### Common Issues

1. **CUDA Out of Memory**: Reduce batch size or use `--load_in_4bit`
2. **Model Loading Error**: Check if model path is correct
3. **Tokenization Error**: Check if `--max_len` is appropriate

### Performance Tips

- Use `--bf16` for faster inference
- Use `--load_in_4bit` to reduce memory usage
- Adjust `--batch_size` based on your GPU memory
- Use `--flash_attn` if available for faster attention computation

## Model Paths

Based on your training script, the models should be located at:

- `./checkpoint-1.7B/qwen-rm-instruction_following`
- `./checkpoint-1.7B/qwen-rm-honesty`
- `./checkpoint-1.7B/qwen-rm-truthfulness`
- `./checkpoint-1.7B/qwen-rm-helpfulness`

Make sure these paths exist before running the tests. 