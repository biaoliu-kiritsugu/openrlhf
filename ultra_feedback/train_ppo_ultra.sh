set -x 

ray job submit --address="127.0.0.1:6666" \
   --runtime-env-json='{"setup_commands": ["pip install openrlhf[vllm]"]}' \
   -- python3 -m openrlhf.cli.train_ppo_ray \
   --ref_num_nodes 1 \
   --ref_num_gpus_per_node 4 \
   --reward_num_nodes 1 \
   --reward_num_gpus_per_node 4 \
   --critic_num_nodes 1 \
   --critic_num_gpus_per_node 4 \
   --actor_num_nodes 1 \
   --actor_num_gpus_per_node 4 \
   --vllm_num_engines 4 \
   --vllm_tensor_parallel_size 4 \
   --colocate_critic_reward \
   --colocate_actor_ref \
   --pretrain Qwen/Qwen3-8B \
   --reward_pretrain ./checkpoint/qwen-rm-helpfulness \
   --save_path ./ultra_feedback/checkpoint/ultra-ppo \
   --micro_train_batch_size 16 \
   --train_batch_size 128 \
   --micro_rollout_batch_size 32 \
   --rollout_batch_size 1024 \
   --max_samples 30000 \
   --max_epochs 1 \
   --prompt_max_len 2048 \
   --generate_max_len 2048 \
   --zero_stage 0 \
   --bf16 \
   --actor_learning_rate 5e-7 \
   --critic_learning_rate 9e-6 \
   --init_kl_coef 0.01 \
   --prompt_data trl-lib/ultrafeedback_binarized \
   --input_key chosen \
   --apply_chat_template \
   --normalize_reward \
   --packing_samples \
   --flash_attn \
   --lora_rank 64 \
   --lora_alpha 128 \
   --lora_dropout 0.05 \

# --runtime-env-json='{"setup_commands": ["pip install openrlhf[vllm]"]}' [Install deps]
# --ref_reward_offload [Offload to CPU]
# --remote_rm_url http://localhost:5000/get_reward

