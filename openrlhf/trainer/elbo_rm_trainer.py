import os
from abc import ABC
from typing import Dict, Any

import torch
from torch.optim import Optimizer
from tqdm import tqdm

from openrlhf.models.elbo_loss import ELBOLoss
from openrlhf.utils.distributed_sampler import DistributedSampler


class ELBORewardModelTrainer(ABC):
    """
    Trainer for training a causal reward model with ELBO loss.
    
    This trainer implements the causal inference approach where:
    1. The model predicts weights W for different preference objectives
    2. The model predicts low-dimensional latent features Z
    3. The final reward is computed using both W and Z
    4. The loss includes variational inference terms (ELBO)
    
    Args:
        model (torch.nn.Module): The causal reward model to be trained.
        strategy (Strategy): The training strategy to apply.
        optim (Optimizer): The optimizer to use during training.
        train_dataloader (DataLoader): The dataloader for the training dataset.
        eval_dataloader (DataLoader): The dataloader for the evaluation dataset.
        scheduler (Scheduler): The learning rate scheduler for dynamic adjustments during training.
        tokenizer (Tokenizer): The tokenizer for processing input text data.
        max_norm (float, defaults to 0.5): Maximum gradient norm for gradient clipping.
        max_epochs (int, defaults to 2): Maximum number of training epochs.
        loss_type (str, defaults to "elbo"): The loss function type, "elbo" or "causal_pairwise".
        alpha_0 (float, defaults to 1.0): Prior parameter for ELBO loss.
        regularization_weight (float, defaults to 0.5): Weight for regularization terms.
        kl_weight (float, defaults to 0.1): Weight for KL divergence terms in simplified loss.
    """
    
    def __init__(
        self,
        model,
        strategy,
        optim: Optimizer,
        train_dataloader,
        eval_dataloader,
        scheduler,
        tokenizer,
        max_norm=0.5,
        max_epochs: int = 2,
        loss_type="sigmoid",
        dirichlet_weight=1.0,
        normal_weight=0.5,
        weight_supervision_weight=1.0,
        weight_supervision_type="kl",
        disable_ds_ckpt=False,
        save_hf_ckpt=False,
    ) -> None:
        super().__init__()
        self.strategy = strategy
        self.epochs = max_epochs
        self.max_norm = max_norm
        self.model = model
        self.train_dataloader = train_dataloader
        self.eval_dataloader = eval_dataloader
        self.scheduler = scheduler
        self.optimizer = optim
        self.tokenizer = tokenizer
        self.args = strategy.args
        self.disable_ds_ckpt = disable_ds_ckpt
        self.save_hf_ckpt = save_hf_ckpt
        
        # Initialize loss function
        self.loss_fn = ELBOLoss(
            dirichlet_weight=dirichlet_weight,
            normal_weight=normal_weight,
            margin_loss=self.strategy.args.margin_loss,
            weight_supervision_weight=weight_supervision_weight,
            weight_supervision_type=weight_supervision_type
        )
        self.strategy.print("ELBO Loss with Variational Inference")
        
        self.loss_type = loss_type
        
        # Mixtral 8*7b
        self.aux_loss = self.args.aux_loss_coef > 1e-8
        
        # packing samples
        self.packing_samples = strategy.args.packing_samples
        
        self.margin_loss = self.strategy.args.margin_loss
        self.compute_fp32_loss = self.strategy.args.compute_fp32_loss
        
        # wandb/tensorboard setting
        self._wandb = None
        self._tensorboard = None
        if self.strategy.args.use_wandb and self.strategy.is_rank_0():
            import swanlab as wandb
            
            self._wandb = wandb
            wandb.init(
                entity=strategy.args.wandb_org,
                project=strategy.args.wandb_project,
                group=strategy.args.wandb_group,
                name=strategy.args.wandb_run_name,
                config=strategy.args.__dict__,
                reinit=True,
            )
            
            # wandb.define_metric("train/global_step")
            # wandb.define_metric("train/*", step_metric="train/global_step", step_sync=True)
            # wandb.define_metric("eval/global_step")
            # wandb.define_metric("eval/*", step_metric="eval/global_step", step_sync=True)
        
        # Initialize TensorBoard writer if wandb is not available
        if self.strategy.args.use_tensorboard and self._wandb is None and self.strategy.is_rank_0():
            from torch.utils.tensorboard import SummaryWriter
            
            os.makedirs(self.strategy.args.use_tensorboard, exist_ok=True)
            log_dir = os.path.join(self.strategy.args.use_tensorboard, strategy.args.wandb_run_name)
            self._tensorboard = SummaryWriter(log_dir=log_dir)
    
    def fit(self, args, consumed_samples=0, num_update_steps_per_epoch=None):
        # get eval and save steps
        if args.eval_steps == -1:
            args.eval_steps = num_update_steps_per_epoch  # Evaluate once per epoch
        if args.save_steps == -1:
            args.save_steps = float("inf")  # do not save ckpt
        self.num_update_steps_per_epoch = num_update_steps_per_epoch
        
        # Restore step and start_epoch
        step = consumed_samples // args.train_batch_size * self.strategy.accumulated_gradient + 1
        start_epoch = consumed_samples // args.train_batch_size // num_update_steps_per_epoch
        consumed_samples = consumed_samples % (num_update_steps_per_epoch * args.train_batch_size)
        
        epoch_bar = tqdm(range(start_epoch, self.epochs), desc="Train epoch", disable=not self.strategy.is_rank_0())
        acc_sum = 0
        loss_sum = 0
        
        for epoch in range(start_epoch, self.epochs):
            if isinstance(self.train_dataloader.sampler, DistributedSampler):
                self.train_dataloader.sampler.set_epoch(
                    epoch, consumed_samples=0 if epoch > start_epoch else consumed_samples
                )
            
            #  train
            step_bar = tqdm(
                range(self.train_dataloader.__len__()),
                desc="Train step of epoch %d" % epoch,
                disable=not self.strategy.is_rank_0(),
            )
            
            self.model.train()
            for data in self.train_dataloader:
                chosen_ids, c_mask, reject_ids, r_mask, margin, weights = data
                chosen_ids = chosen_ids.squeeze(1).to(torch.cuda.current_device())
                c_mask = c_mask.squeeze(1).to(torch.cuda.current_device())
                reject_ids = reject_ids.squeeze(1).to(torch.cuda.current_device())
                r_mask = r_mask.squeeze(1).to(torch.cuda.current_device())
                
                # Handle weights - convert to tensor if needed
                if weights is not None and len(weights) > 0 and weights[0] is not None:
                    if isinstance(weights[0], list):
                        weights = torch.tensor(weights, dtype=torch.float32).to(torch.cuda.current_device())
                    elif isinstance(weights, list):
                        weights = torch.tensor(weights, dtype=torch.float32).to(torch.cuda.current_device())
                    else:
                        weights = weights.to(torch.cuda.current_device()) if hasattr(weights, 'to') else None
                else:
                    weights = None
                
                # Forward pass with causal components
                chosen_results, reject_results, aux_loss = self.concatenated_forward(
                    self.model, chosen_ids, c_mask, reject_ids, r_mask
                )
                
                if self.margin_loss:
                    margin = torch.tensor(margin).to(torch.cuda.current_device())
                else:
                    margin = None
                
                # Compute loss based on loss type
                loss, loss_dict = self.compute_elbo_loss(chosen_results, reject_results, margin, weights)
                
                # Add auxiliary loss (for Mixtral)
                if not self.aux_loss:
                    aux_loss = 0
                
                total_loss = loss + aux_loss * self.args.aux_loss_coef
                self.strategy.backward(total_loss, self.model, self.optimizer)
                self.strategy.optimizer_step(self.optimizer, self.model, self.scheduler)
                
                # Compute accuracy
                chosen_reward = chosen_results['causal_reward']
                reject_reward = reject_results['causal_reward']
                acc = (chosen_reward > reject_reward).float().mean().item()
                acc_sum += acc
                loss_sum += loss.item()
                
                # Prepare logs
                logs_dict = {
                    "total_loss": loss.item(),
                    "preference_loss": loss_dict['preference_loss'],
                    "weight_kl": loss_dict['weight_kl'],
                    "z_kl_chosen": loss_dict['z_kl_chosen'],
                    "z_kl_reject": loss_dict['z_kl_reject'],
                    "weight_supervision_loss": loss_dict['weight_supervision_loss'],
                    "acc": acc,
                    "chosen_reward": chosen_reward.mean().item(),
                    "reject_reward": reject_reward.mean().item(),
                    "lr": self.scheduler.get_last_lr()[0],
                }
                
                if self.aux_loss:
                    logs_dict["aux_loss"] = aux_loss.item()
                
                # step bar
                logs_dict = self.strategy.all_reduce(logs_dict)
                step_bar.set_postfix(logs_dict)
                step_bar.update()
                
                # logs/checkpoints/evaluation
                if step % self.strategy.accumulated_gradient == 0:
                    logs_dict["loss_mean"] = loss_sum / self.strategy.accumulated_gradient
                    logs_dict["acc_mean"] = acc_sum / self.strategy.accumulated_gradient
                    loss_sum = 0
                    acc_sum = 0
                    global_step = step // self.strategy.accumulated_gradient
                    client_states = {"consumed_samples": global_step * args.train_batch_size}
                    self.save_logs_and_checkpoints(args, global_step, step_bar, logs_dict, client_states)
                
                step += 1
            epoch_bar.update()
        
        if self._wandb is not None and self.strategy.is_rank_0():
            self._wandb.finish()
        if self._tensorboard is not None and self.strategy.is_rank_0():
            self._tensorboard.close()
    
    def compute_elbo_loss(self, chosen_results: Dict[str, torch.Tensor], 
                         reject_results: Dict[str, torch.Tensor], 
                         margin: torch.Tensor = None,
                         target_weights: torch.Tensor = None):
        """Compute ELBO loss with all variational inference terms"""
        chosen_reward = chosen_results['causal_reward']
        reject_reward = reject_results['causal_reward']
        
        if self.compute_fp32_loss:
            chosen_reward = chosen_reward.float()
            reject_reward = reject_reward.float()
        
        return self.loss_fn(
            chosen_reward=chosen_reward,
            reject_reward=reject_reward,
            weight_params=chosen_results['weight_params'],  # Use chosen for weight params
            z_params_chosen=chosen_results['latent_params'],
            z_params_reject=reject_results['latent_params'],
            margin=margin,
            loss_type=self.loss_type,
            target_weights=target_weights
        )
    
    def concatenated_forward(self, model, chosen_ids, c_mask, reject_ids, r_mask):
        """Run the model on concatenated chosen and rejected inputs with causal components."""
        input_ids, att_masks = self.concatenated_inputs(chosen_ids, c_mask, reject_ids, r_mask)
        
        # Forward pass with causal components
        results = model(input_ids, attention_mask=att_masks, return_output=True)
        
        batch_size = chosen_ids.shape[0]
        
        # Split results for chosen and rejected
        chosen_results = {
            'causal_reward': results['causal_reward'][:batch_size],
            'weight_params': results['weight_params'][:batch_size],
            'latent_params': results['latent_params'][:batch_size],
            'weights': results['weights'][:batch_size],
            'latent_features': results['latent_features'][:batch_size]
        }
        
        reject_results = {
            'causal_reward': results['causal_reward'][batch_size:],
            'weight_params': results['weight_params'][batch_size:],
            'latent_params': results['latent_params'][batch_size:],
            'weights': results['weights'][batch_size:],
            'latent_features': results['latent_features'][batch_size:]
        }
        
        aux_loss = results['outputs'].aux_loss if "aux_loss" in results['outputs'] else []
        
        return chosen_results, reject_results, aux_loss
    
    def concatenated_inputs(self, chosen_ids, c_mask, reject_ids, r_mask):
        """Concatenate the chosen and rejected inputs into a single tensor."""
        
        def pad_to_length(tensor, length, pad_value, dim=-1):
            if tensor.size(dim) >= length:
                return tensor
            else:
                pad_size = list(tensor.shape)
                pad_size[dim] = length - tensor.size(dim)
                return torch.cat(
                    [pad_value * torch.ones(*pad_size, dtype=tensor.dtype, device=tensor.device), tensor], dim=dim
                )
        
        max_length = max(chosen_ids.shape[1], reject_ids.shape[1])
        inputs_ids = torch.cat(
            (
                pad_to_length(chosen_ids, max_length, self.tokenizer.pad_token_id),
                pad_to_length(reject_ids, max_length, self.tokenizer.pad_token_id),
            ),
            dim=0,
        )
        max_length = max(c_mask.shape[1], r_mask.shape[1])
        att_masks = torch.cat((pad_to_length(c_mask, max_length, 0), pad_to_length(r_mask, max_length, 0)), dim=0)
        return inputs_ids, att_masks
    
    # logs/checkpoints/evaluate
    def save_logs_and_checkpoints(self, args, global_step, step_bar, logs_dict={}, client_states={}):
        if global_step % args.logging_steps == 0:
            # wandb
            if self._wandb is not None and self.strategy.is_rank_0():
                logs = {"train/%s" % k: v for k, v in {**logs_dict, "global_step": global_step}.items()}
                self._wandb.log(logs)
            # TensorBoard
            elif self._tensorboard is not None and self.strategy.is_rank_0():
                for k, v in logs_dict.items():
                    self._tensorboard.add_scalar(f"train/{k}", v, global_step)
        
        # eval
        if (
            global_step % args.eval_steps == 0 or global_step % self.num_update_steps_per_epoch == 0
        ) and self.eval_dataloader is not None:
            if len(self.eval_dataloader) > 0:
                self.evaluate(self.eval_dataloader, global_step)
        
        # save ckpt
        if global_step % args.save_steps == 0:
            tag = f"global_step{global_step}"
            if not self.disable_ds_ckpt:
                self.strategy.save_ckpt(
                    self.model, args.ckpt_path, tag, args.max_ckpt_num, args.max_ckpt_mem, client_states
                )
            if self.save_hf_ckpt:
                save_path = os.path.join(args.ckpt_path, f"{tag}_hf")
                self.strategy.save_model(self.model, self.tokenizer, save_path)
    
    def evaluate(self, eval_dataloader, steps=0):
        step_bar = tqdm(
            range(eval_dataloader.__len__()),
            desc="Eval stage of steps %d" % steps,
            disable=not self.strategy.is_rank_0(),
        )
        self.model.eval()
        with torch.no_grad():
            acc = 0
            causal_rewards = []
            traditional_rewards = []
            loss_sum = 0
            
            for data in eval_dataloader:
                chosen_ids, c_mask, reject_ids, r_mask, margin, weights = data
                chosen_ids = chosen_ids.squeeze(1).to(torch.cuda.current_device())
                c_mask = c_mask.squeeze(1).to(torch.cuda.current_device())
                reject_ids = reject_ids.squeeze(1).to(torch.cuda.current_device())
                r_mask = r_mask.squeeze(1).to(torch.cuda.current_device())
                
                # Handle weights - convert to tensor if needed
                if weights is not None and len(weights) > 0 and weights[0] is not None:
                    if isinstance(weights[0], list):
                        weights = torch.tensor(weights, dtype=torch.float32).to(torch.cuda.current_device())
                    elif isinstance(weights, list):
                        weights = torch.tensor(weights, dtype=torch.float32).to(torch.cuda.current_device())
                    else:
                        weights = weights.to(torch.cuda.current_device()) if hasattr(weights, 'to') else None
                else:
                    weights = None
                
                chosen_results, reject_results, _ = self.concatenated_forward(
                    self.model, chosen_ids, c_mask, reject_ids, r_mask
                )
                
                if self.margin_loss:
                    margin = torch.tensor(margin).to(torch.cuda.current_device())
                else:
                    margin = None
                    
                loss, _ = self.compute_elbo_loss(chosen_results, reject_results, margin, weights)
                
                chosen_causal_reward = chosen_results['causal_reward']
                reject_causal_reward = reject_results['causal_reward']
                
                causal_rewards += [chosen_causal_reward.flatten(), reject_causal_reward.flatten()]
                acc += (chosen_causal_reward > reject_causal_reward).float().mean().item()
                loss_sum += loss.item()
                step_bar.update()
            
            acc_mean = acc / eval_dataloader.__len__()
            loss_mean = loss_sum / eval_dataloader.__len__()
            
            causal_rewards = torch.cat(causal_rewards).float()
            causal_rewards = self.strategy.all_gather(causal_rewards)
            
            causal_reward_mean = torch.mean(causal_rewards)
            causal_reward_std = torch.std(causal_rewards).clamp(min=1e-8)
            
            # save mean std for causal rewards
            self.strategy.print("Set causal reward mean std")
            unwrap_model = self.strategy._unwrap_model(self.model)
            unwrap_model.config.mean = causal_reward_mean.item()
            unwrap_model.config.std = causal_reward_std.item()
            
            bar_dict = {
                "eval_loss": loss_mean,
                "acc_mean": acc_mean,
                "causal_reward_mean": causal_reward_mean.item(),
                "causal_reward_std": causal_reward_std.item(),
            }
            logs = self.strategy.all_reduce(bar_dict)
            step_bar.set_postfix(logs)
            
            if self.strategy.is_rank_0():
                if self._wandb is not None:
                    logs = {"eval/%s" % k: v for k, v in {**logs, "global_step": steps}.items()}
                    self._wandb.log(logs)
                elif self._tensorboard is not None:
                    for k, v in logs.items():
                        self._tensorboard.add_scalar(f"eval/{k}", v, steps)
        
        self.model.train()  # reset model state
