export HF_ENDPOINT=https://hf-mirror.com
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7


deepspeed --module openrlhf.cli.train_sft \
    --max_len 2048 \
    --max_samples 60000 \
    --dataset trl-lib/ultrafeedback_binarized \
    --input_key chosen \
    --apply_chat_template \
    --train_batch_size 16 \
    --micro_train_batch_size 2 \
    --pretrain Qwen/Qwen3-8B \
    --save_path ./checkpoint/ultra-sft_200epochs\
    --save_steps -1 \
    --logging_steps 1 \
    --eval_steps -1 \
    --zero_stage 0 \
    --max_epochs 200 \
    --bf16 \
    --gradient_checkpointing \
    --flash_attn \
    --learning_rate 1.4e-4 \
    --lora_rank 128 \
    --lora_alpha 128 \
    --lora_dropout 0.05 \
    --packing_samples


# python -m openrlhf.cli.lora_combiner \
#    --model_path Qwen/Qwen3-8B \
#    --lora_path ./checkpoint/ultra-sft \
#    --output_path ./checkpoint/ultra-sft-merged