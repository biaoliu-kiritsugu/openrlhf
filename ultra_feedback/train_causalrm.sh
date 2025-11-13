# export HF_HOME=/ssd/liubiao/huggingface
export HF_ENDPOINT=https://hf-mirror.com
export CUDA_VISIBLE_DEVICES=0,1,2,3

base_model=Qwen/Qwen2.5-0.5B
save_path=checkpoint-Qwen2_5

deepspeed --module openrlhf.cli.train_elbo_rm \
  --save_path ./$save_path/qwen_rm_causal_test \
  --save_steps -1 \
  --logging_steps 1 \
  --eval_steps -1 \
  --train_batch_size 256 \
  --micro_train_batch_size 32 \
  --pretrain $base_model \
  --bf16 \
  --max_epochs 3 \
  --max_len 4096 \
  --zero_stage 0 \
  --learning_rate 9e-6 \
  --dataset HuggingFaceH4/ultrafeedback_binarized \
  --apply_chat_template \
  --chosen_key chosen \
  --rejected_key rejected \
  --load_checkpoint \
  --packing_samples \
  --gradient_checkpointing \
  --dataset_split train_prefs \
  --eval_split test_prefs \
  --loss_type sigmoid \
  --num_objectives 4 \
  --latent_dim 32 \
  --dirichlet_weight 1.0 \
  --normal_weight 0.5 \
#   --value_prefix_head score