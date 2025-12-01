# export HF_HOME=/ssd/liubiao/huggingface
export HF_ENDPOINT=https://hf-mirror.com
# export CUDA_VISIBLE_DEVICES=0,1,2,3
# export CUDA_VISIBLE_DEVICES=4,5,6,7
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7

# base_model=Qwen/Qwen2.5-0.5B
# save_path=checkpoint-Qwen2_5

# deepspeed --module openrlhf.cli.train_elbo_rm \
#   --save_path ./$save_path/qwen_rm_causal_test \
#   --save_steps -1 \
#   --logging_steps 1 \
#   --eval_steps 10 \
#   --train_batch_size 1024 \
#   --micro_train_batch_size 256 \
#   --pretrain $base_model \
#   --bf16 \
#   --max_epochs 3 \
#   --max_len 4096 \
#   --zero_stage 0 \
#   --learning_rate 1e-4 \
#   --dataset HuggingFaceH4/ultrafeedback_binarized \
#   --apply_chat_template \
#   --chosen_key chosen \
#   --rejected_key rejected \
#   --load_checkpoint \
#   --packing_samples \
#   --gradient_checkpointing \
#   --dataset_split train_prefs \
#   --eval_split test_prefs \
#   --loss_type sigmoid \
#   --num_objectives 4 \
#   --latent_dim 32 \
#   --dirichlet_weight 1e-3 \
#   --normal_weight 1e-3 \
#   --use_wandb true \
# #   --value_prefix_head score

# base_model=Qwen/Qwen3-4B-Instruct-2507
# save_path=checkpoint-Qwen3
# # base_model=Qwen/Qwen2.5-0.5B
# # save_path=checkpoint-Qwen2_5

# # hyperparameters
# latent_dim = 64
# dirichlet_weight = 1e-4
# normal_weight = 1e-4
# weight_supervision_weight = 0
# weight_supervision_type = kl
# wandb_run_name = 

# # our causal rm with weights supervision
# deepspeed --module openrlhf.cli.train_elbo_rm \
#   --save_path ./$save_path/qwen3_rm_causal_kl_0 \
#   --save_steps -1 \
#   --logging_steps 1 \
#   --eval_steps 10 \
#   --train_batch_size 256 \
#   --micro_train_batch_size 32 \
#   --pretrain $base_model \
#   --bf16 \
#   --max_epochs 10 \
#   --max_len 4096 \
#   --zero_stage 0 \
#   --learning_rate 1e-4 \
#   --dataset HuggingFaceH4/ultrafeedback_binarized \
#   --dataset_split train_prefs \
#   --eval_split test_prefs \
#   --apply_chat_template \
#   --chosen_key chosen \
#   --rejected_key rejected \
#   --load_checkpoint \
#   --packing_samples \
#   --gradient_checkpointing \
#   --loss_type sigmoid \
#   --num_objectives 4 \
#   --latent_dim 64 \
#   --dirichlet_weight 1e-4 \
#   --normal_weight 1e-4 \
#   --weight_supervision_weight 0 \
#   --weight_supervision_type kl \
#   --use_wandb true \

# deepspeed --module openrlhf.cli.train_elbo_rm \
#   --save_path ./$save_path/qwen3_rm_causal_kl_1e-1 \
#   --save_steps -1 \
#   --logging_steps 1 \
#   --eval_steps 10 \
#   --train_batch_size 256 \
#   --micro_train_batch_size 32 \
#   --pretrain $base_model \
#   --bf16 \
#   --max_epochs 10 \
#   --max_len 4096 \
#   --zero_stage 0 \
#   --learning_rate 1e-4 \
#   --dataset /data/liubiao/llm/OpenRLHF/ultra_feedback/datasets/ultrafeedback_with_weights/train_prefs \
#   --eval_dataset /data/liubiao/llm/OpenRLHF/ultra_feedback/datasets/ultrafeedback_with_weights/test_prefs \
#   --apply_chat_template \
#   --chosen_key chosen \
#   --rejected_key rejected \
#   --load_checkpoint \
#   --packing_samples \
#   --gradient_checkpointing \
#   --loss_type sigmoid \
#   --num_objectives 4 \
#   --latent_dim 64 \
#   --dirichlet_weight 1e-4 \
#   --normal_weight 1e-4 \
#   --weight_supervision_weight 1e-1 \
#   --weight_supervision_type kl \
#   --use_wandb true \
  # --max_samples 1000 \

# deepspeed --module openrlhf.cli.train_elbo_rm \
#   --save_path ./$save_path/qwen3_rm_causal_softmax_1e-3_detach \
#   --save_steps -1 \
#   --logging_steps 1 \
#   --eval_steps 10 \
#   --train_batch_size 256 \
#   --micro_train_batch_size 32 \
#   --pretrain $base_model \
#   --bf16 \
#   --max_epochs 10 \
#   --max_len 4096 \
#   --zero_stage 0 \
#   --learning_rate 1e-4 \
#   --dataset /data/liubiao/llm/OpenRLHF/ultra_feedback/datasets/ultrafeedback_with_weights/train_prefs \
#   --eval_dataset /data/liubiao/llm/OpenRLHF/ultra_feedback/datasets/ultrafeedback_with_weights/test_prefs \
#   --apply_chat_template \
#   --chosen_key chosen \
#   --rejected_key rejected \
#   --load_checkpoint \
#   --packing_samples \
#   --gradient_checkpointing \
#   --loss_type sigmoid \
#   --num_objectives 4 \
#   --latent_dim 64 \
#   --dirichlet_weight 1e-4 \
#   --normal_weight 1e-4 \
#   --weight_supervision_weight 1e-3 \
#   --weight_supervision_type softmax \
#   --use_wandb true \

# deepspeed --module openrlhf.cli.train_elbo_rm \
#   --save_path ./$save_path/qwen3_rm_causal_softmax_1e-4_detach \
#   --save_steps -1 \
#   --logging_steps 1 \
#   --eval_steps 10 \
#   --train_batch_size 256 \
#   --micro_train_batch_size 32 \
#   --pretrain $base_model \
#   --bf16 \
#   --max_epochs 10 \
#   --max_len 4096 \
#   --zero_stage 0 \
#   --learning_rate 1e-4 \
#   --dataset /data/liubiao/llm/OpenRLHF/ultra_feedback/datasets/ultrafeedback_with_weights/train_prefs \
#   --eval_dataset /data/liubiao/llm/OpenRLHF/ultra_feedback/datasets/ultrafeedback_with_weights/test_prefs \
#   --apply_chat_template \
#   --chosen_key chosen \
#   --rejected_key rejected \
#   --load_checkpoint \
#   --packing_samples \
#   --gradient_checkpointing \
#   --loss_type sigmoid \
#   --num_objectives 4 \
#   --latent_dim 64 \
#   --dirichlet_weight 1e-4 \
#   --normal_weight 1e-4 \
#   --weight_supervision_weight 1e-4 \
#   --weight_supervision_type softmax \
#   --use_wandb true \

# deepspeed --module openrlhf.cli.train_elbo_rm \
#   --save_path ./$save_path/qwen3_rm_causal_softmax_1e-1_detach \
#   --save_steps -1 \
#   --logging_steps 1 \
#   --eval_steps 10 \
#   --train_batch_size 256 \
#   --micro_train_batch_size 32 \
#   --pretrain $base_model \
#   --bf16 \
#   --max_epochs 10 \
#   --max_len 4096 \
#   --zero_stage 0 \
#   --learning_rate 1e-4 \
#   --dataset /data/liubiao/llm/OpenRLHF/ultra_feedback/datasets/ultrafeedback_with_weights/train_prefs \
#   --eval_dataset /data/liubiao/llm/OpenRLHF/ultra_feedback/datasets/ultrafeedback_with_weights/test_prefs \
#   --apply_chat_template \
#   --chosen_key chosen \
#   --rejected_key rejected \
#   --load_checkpoint \
#   --packing_samples \
#   --gradient_checkpointing \
#   --loss_type sigmoid \
#   --num_objectives 4 \
#   --latent_dim 64 \
#   --dirichlet_weight 1e-4 \
#   --normal_weight 1e-4 \
#   --weight_supervision_weight 1e-1 \
#   --weight_supervision_type softmax \
#   --use_wandb true \

# deepspeed --module openrlhf.cli.train_elbo_rm \
#   --save_path ./$save_path/qwen3_rm_causal_kl_1e-2 \
#   --save_steps -1 \
#   --logging_steps 1 \
#   --eval_steps 10 \
#   --train_batch_size 256 \
#   --micro_train_batch_size 32 \
#   --pretrain $base_model \
#   --bf16 \
#   --max_epochs 10 \
#   --max_len 4096 \
#   --zero_stage 0 \
#   --learning_rate 1e-4 \
#   --dataset /data/liubiao/llm/OpenRLHF/ultra_feedback/datasets/ultrafeedback_with_weights/train_prefs \
#   --eval_dataset /data/liubiao/llm/OpenRLHF/ultra_feedback/datasets/ultrafeedback_with_weights/test_prefs \
#   --apply_chat_template \
#   --chosen_key chosen \
#   --rejected_key rejected \
#   --load_checkpoint \
#   --packing_samples \
#   --gradient_checkpointing \
#   --loss_type sigmoid \
#   --num_objectives 4 \
#   --latent_dim 64 \
#   --dirichlet_weight 1e-4 \
#   --normal_weight 1e-4 \
#   --weight_supervision_weight 1e-2 \
#   --weight_supervision_type kl \
#   --use_wandb true \
  # --max_samples 1000 \

# deepspeed --module openrlhf.cli.train_elbo_rm \
#   --save_path ./$save_path/qwen3_rm_causal_softmax_1e-2_detach \
#   --save_steps -1 \
#   --logging_steps 1 \
#   --eval_steps 10 \
#   --train_batch_size 256 \
#   --micro_train_batch_size 32 \
#   --pretrain $base_model \
#   --bf16 \
#   --max_epochs 10 \
#   --max_len 4096 \
#   --zero_stage 0 \
#   --learning_rate 1e-4 \
#   --dataset /data/liubiao/llm/OpenRLHF/ultra_feedback/datasets/ultrafeedback_with_weights/train_prefs \
#   --eval_dataset /data/liubiao/llm/OpenRLHF/ultra_feedback/datasets/ultrafeedback_with_weights/test_prefs \
#   --apply_chat_template \
#   --chosen_key chosen \
#   --rejected_key rejected \
#   --load_checkpoint \
#   --packing_samples \
#   --gradient_checkpointing \
#   --loss_type sigmoid \
#   --num_objectives 4 \
#   --latent_dim 64 \
#   --dirichlet_weight 1e-4 \
#   --normal_weight 1e-4 \
#   --weight_supervision_weight 1e-2 \
#   --weight_supervision_type softmax \
#   --use_wandb true \

# our causal rm
# deepspeed --module openrlhf.cli.train_elbo_rm \
#   --save_path ./$save_path/qwen3_rm_causal \
#   --save_steps -1 \
#   --logging_steps 1 \
#   --eval_steps 10 \
#   --train_batch_size 256 \
#   --micro_train_batch_size 32 \
#   --pretrain $base_model \
#   --bf16 \
#   --max_epochs 10 \
#   --max_len 4096 \
#   --zero_stage 0 \
#   --learning_rate 1e-4 \
#   --dataset HuggingFaceH4/ultrafeedback_binarized \
#   --apply_chat_template \
#   --chosen_key chosen \
#   --rejected_key rejected \
#   --load_checkpoint \
#   --packing_samples \
#   --gradient_checkpointing \
#   --dataset_split train_prefs \
#   --eval_split test_prefs \
#   --loss_type sigmoid \
#   --num_objectives 4 \
#   --latent_dim 64 \
#   --dirichlet_weight 1e-4 \
#   --normal_weight 1e-4 \
#   --use_wandb true \
#   --value_prefix_head score

# traditional rm
# deepspeed --module openrlhf.cli.train_rm \
#   --save_path ./$save_path/qwen3-rm \
#   --save_steps -1 \
#   --logging_steps 1 \
#   --eval_steps -1 \
#   --train_batch_size 256 \
#   --micro_train_batch_size 32 \
#   --pretrain $base_model \
#   --bf16 \
#   --max_epochs 3 \
#   --max_len 4096 \
#   --zero_stage 0 \
#   --learning_rate 9e-6 \
#   --dataset HuggingFaceH4/ultrafeedback_binarized \
#   --apply_chat_template \
#   --chosen_key chosen \
#   --rejected_key rejected \
#   --load_checkpoint \
#   --packing_samples \
#   --gradient_checkpointing \
#   --dataset_split train_prefs \
#   --eval_split test_prefs \


#!/bin/bash

# Base models
base_models=("Qwen/Qwen3-4B-Instruct-2507")
save_paths=("checkpoint-Qwen3")

# Hyperparameters (支持多个值)
latent_dims=(2048)
dirichlet_weights=(1e-4)
normal_weights=(1e-4)
# weight_supervision_weights=(0)
# weight_supervision_types=("kl")
weight_supervision_weights=(1e-5 1e-7)
weight_supervision_types=("mae" "rank" "kl")

# 遍历所有参数组合
for i in "${!base_models[@]}"; do
    base_model="${base_models[$i]}"
    base_save_path="${save_paths[$i]}"
    
    for latent_dim in "${latent_dims[@]}"; do
        for dirichlet_weight in "${dirichlet_weights[@]}"; do
            for normal_weight in "${normal_weights[@]}"; do
                for weight_supervision_weight in "${weight_supervision_weights[@]}"; do
                    for weight_supervision_type in "${weight_supervision_types[@]}"; do
                        
                        # 构建save_path和wandb_run_name
                        # 提取模型名称的简短版本
                        if [[ $base_model == *"Qwen3"* ]]; then
                            model_short="qwen3"
                        elif [[ $base_model == *"Qwen2.5"* ]]; then
                            model_short="qwen2.5"
                        else
                            model_short="unknown"
                        fi
                        
                        timestamp=$(date +%Y%m%d%H%M%S)
                        save_suffix="${model_short}_${weight_supervision_weight}_${weight_supervision_type}_${timestamp}"
                        wandb_name="${model_short}_${weight_supervision_weight}_${weight_supervision_type}_${timestamp}"
                        
                        echo "Running with parameters:"
                        echo "  Base model: $base_model"
                        echo "  Latent dim: $latent_dim"
                        echo "  Dirichlet weight: $dirichlet_weight"
                        echo "  Normal weight: $normal_weight"
                        echo "  Weight supervision weight: $weight_supervision_weight"
                        echo "  Weight supervision type: $weight_supervision_type"
                        echo "  Save path: ./${base_save_path}/${save_suffix}"
                        echo "  WandB run name: $wandb_name"
                        echo "----------------------------------------"
                        
                        # 运行训练命令
                        deepspeed --master_port=29502 --module openrlhf.cli.train_elbo_rm \
                            --save_path ./${base_save_path}/${save_suffix} \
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
                            --learning_rate 1e-4 \
                            --dataset /data/liubiao/llm/OpenRLHF/ultra_feedback/datasets/ultrafeedback_with_weights/train_prefs \
                            --apply_chat_template \
                            --chosen_key chosen \
                            --rejected_key rejected \
                            --load_checkpoint \
                            --packing_samples \
                            --gradient_checkpointing \
                            --loss_type sigmoid \
                            --num_objectives 4 \
                            --latent_dim $latent_dim \
                            --dirichlet_weight $dirichlet_weight \
                            --normal_weight $normal_weight \
                            --weight_supervision_weight $weight_supervision_weight \
                            --weight_supervision_type $weight_supervision_type \
                            --use_wandb true \
                            --wandb_run_name $wandb_name
                        
                        echo "Completed run with $wandb_name"
                        echo "========================================"
                        echo ""
                    done
                done
            done
        done
    done
done

                            # --dataset HuggingFaceH4/ultrafeedback_binarized \
                            # --dataset_split train_prefs \
                            # --eval_split test_prefs \