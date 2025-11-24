set -x

# export HF_HOME=/ssd/liubiao/huggingface
export HF_ENDPOINT=https://hf-mirror.com

# base_model=OpenRLHF/Llama-3-8b-rm-mixture
# save_path=checkpoint-llama3-1-8b
# base_model=Qwen/Qwen2.5-0.5B
# save_path=checkpoint-Qwen2_5

base_model=Qwen/Qwen3-4B-Instruct-2507
save_path=checkpoint-Qwen3
timestamp=$(date +%Y%m%d%H%M%S)

deepspeed --module openrlhf.cli.train_rm \
  --save_path ./$save_path/qwen3-rm \
  --save_steps -1 \
  --logging_steps 1 \
  --eval_steps 10 \
  --train_batch_size 256 \
  --micro_train_batch_size 32 \
  --pretrain $base_model \
  --bf16 \
  --max_epochs 10 \
  --max_len 4096 \
  --zero_stage 0 \
  --learning_rate 1e-6 \
  --dataset HuggingFaceH4/ultrafeedback_binarized \
  --apply_chat_template \
  --chosen_key chosen \
  --rejected_key rejected \
  --load_checkpoint \
  --packing_samples \
  --gradient_checkpointing \
  --dataset_split train_prefs \
  --eval_split test_prefs \
  --use_wandb true \
  --wandb_run_name qwen3-traditional-rm-${timestamp} \
  # --value_prefix_head score

# deepspeed --module openrlhf.cli.train_rm \
#   --save_path ./$save_path/qwen-rm-instruction_following \
#   --save_steps -1 \
#   --logging_steps 1 \
#   --eval_steps -1 \
#   --train_batch_size 256 \
#   --micro_train_batch_size 32 \
#   --pretrain $base_model \
#   --bf16 \
#   --max_epochs 1 \
#   --max_len 4096 \
#   --zero_stage 0 \
#   --learning_rate 9e-6 \
#   --dataset /ssd/liubiao/ric/ultrafeedback/datasets/instruction_following_pairs.jsonl \
#   --apply_chat_template \
#   --chosen_key chosen \
#   --rejected_key rejected \
#   --load_checkpoint \
#   --packing_samples \
#   --gradient_checkpointing \
#   # --value_prefix_head score

# deepspeed --module openrlhf.cli.train_rm \
#   --save_path ./$save_path/qwen-rm-honesty \
#   --save_steps -1 \
#   --logging_steps 1 \
#   --eval_steps -1 \
#   --train_batch_size 256 \
#   --micro_train_batch_size 32 \
#   --pretrain $base_model \
#   --bf16 \
#   --max_epochs 1 \
#   --max_len 4096 \
#   --zero_stage 0 \
#   --learning_rate 9e-6 \
#   --dataset /ssd/liubiao/ric/ultrafeedback/datasets/honesty_pairs.jsonl \
#   --apply_chat_template \
#   --chosen_key chosen \
#   --rejected_key rejected \
#   --load_checkpoint \
#   --packing_samples \
#   --gradient_checkpointing \
#   # --value_prefix_head score

# deepspeed --module openrlhf.cli.train_rm \
#   --save_path ./$save_path/qwen-rm-truthfulness \
#   --save_steps -1 \
#   --logging_steps 1 \
#   --eval_steps -1 \
#   --train_batch_size 256 \
#   --micro_train_batch_size 32 \
#   --pretrain $base_model \
#   --bf16 \
#   --max_epochs 1 \
#   --max_len 4096 \
#   --zero_stage 0 \
#   --learning_rate 9e-6 \
#   --dataset  /ssd/liubiao/ric/ultrafeedback/datasets/truthfulness_pairs.jsonl \
#   --apply_chat_template \
#   --chosen_key chosen \
#   --rejected_key rejected \
#   --load_checkpoint \
#   --packing_samples \
#   --gradient_checkpointing \
#   # --value_prefix_head score

# deepspeed --module openrlhf.cli.train_rm \
#   --save_path ./$save_path/qwen-rm-helpfulness \
#   --save_steps -1 \
#   --logging_steps 1 \
#   --eval_steps -1 \
#   --train_batch_size 256 \
#   --micro_train_batch_size 32 \
#   --pretrain $base_model \
#   --bf16 \
#   --max_epochs 1 \
#   --max_len 4096 \
#   --zero_stage 0 \
#   --learning_rate 9e-6 \
#   --dataset /ssd/liubiao/ric/ultrafeedback/datasets/helpfulness_pairs.jsonl \
#   --apply_chat_template \
#   --chosen_key chosen \
#   --rejected_key rejected \
#   --load_checkpoint \
#   --packing_samples \
#   --gradient_checkpointing \
#   # --value_prefix_head score