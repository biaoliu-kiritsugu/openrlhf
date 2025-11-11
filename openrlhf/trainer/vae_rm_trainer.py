import os
from abc import ABC
from typing import Optional, Dict, Any

import torch
from torch.optim import Optimizer
from torch.utils.data import DataLoader
from tqdm import tqdm

from openrlhf.models.vae_loss import VAERewardLoss, VAEPreferenceLoss
from openrlhf.utils.distributed_sampler import DistributedSampler


class VAERewardModelTrainer(ABC):
    """
    Trainer for training a VAE-based reward model with causal structure.
    
    Implements the training loop for the model described in the causal diagram:
    X -> W (preference weights)
    X, Y -> Z (latent features) 
    W, Z -> L (preference)
    
    Args:
        model: The VAE reward model to be trained
        strategy: The training strategy to apply
        optim: The optimizer to use during training
        train_dataloader: The dataloader for the training dataset
        eval_dataloader: The dataloader for the evaluation dataset
        scheduler: The learning rate scheduler
        tokenizer: The tokenizer for processing input text data
        max_norm: Maximum gradient norm for gradient clipping
        max_epochs: Maximum number of training epochs
        kl_weight: Weight for KL divergence terms in ELBO
        preference_weight: Weight for preference loss term
        beta: Temperature parameter for preference sigmoid
    """
    
    def __init__(
        self,
        model,
        strategy,
        optim: Optimizer,
        train_dataloader: DataLoader,
        eval_dataloader: DataLoader,
        scheduler,
        tokenizer,
        max_norm: float = 0.5,
        max_epochs: int = 2,
        kl_weight: float = 1.0,
        preference_weight: float = 1.0,
        beta: float = 1.0,
        use_margin: bool = False,
        disable_ds_ckpt: bool = False,
        save_hf_ckpt: bool = False,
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
        
        # Loss function
        self.loss_fn = VAEPreferenceLoss(kl_weight=kl_weight, beta=beta)
        self.use_margin = use_margin
        
        # Logging
        self.strategy.print(f"VAE Reward Model Training with KL weight: {kl_weight}, Beta: {beta}")
        
        # Auxiliary loss for MoE models
        self.aux_loss = self.args.aux_loss_coef > 1e-8
        
        # Packing samples
        self.packing_samples = strategy.args.packing_samples
        
        # Wandb/tensorboard setup
        self._wandb = None
        self._tensorboard = None
        if self.strategy.args.use_wandb and self.strategy.is_rank_0():
            import wandb
            self._wandb = wandb
            if not wandb.api.api_key:
                wandb.login(key=self.strategy.args.use_wandb)
            wandb.init(
                project=self.strategy.args.wandb_project,
                group=self.strategy.args.wandb_group,
                name=self.strategy.args.wandb_run_name,
                config=self.strategy.args.__dict__,
                reinit=True,
            )
            
        if self.strategy.args.use_tensorboard and self.strategy.is_rank_0():
            from torch.utils.tensorboard import SummaryWriter
            log_dir = self.strategy.args.use_tensorboard
            os.makedirs(log_dir, exist_ok=True)
            self._tensorboard = SummaryWriter(log_dir=log_dir)
    
    def fit(self, args, consumed_samples: int = 0, num_update_steps_per_epoch: Optional[int] = None):
        """
        Main training loop for VAE reward model
        """
        if consumed_samples > 0:
            self.strategy.print(f"Resuming training from {consumed_samples} samples")
            
        start_epoch = consumed_samples // len(self.train_dataloader.dataset) if consumed_samples > 0 else 0
        
        for epoch in range(start_epoch, self.epochs):
            if isinstance(self.train_dataloader.sampler, DistributedSampler):
                self.train_dataloader.sampler.set_epoch(
                    epoch, consumed_samples=0 if epoch > start_epoch else consumed_samples
                )
            
            # Training epoch
            train_metrics = self._train_epoch(epoch)
            
            # Evaluation
            if self.eval_dataloader is not None:
                eval_metrics = self._eval_epoch(epoch)
                
                # Update normalization statistics
                if hasattr(self.model, 'mean') and hasattr(self.model, 'std'):
                    self._update_reward_stats()
            
            # Save checkpoint
            if args.save_steps > 0 and (epoch + 1) % args.save_steps == 0:
                self.save(args.ckpt_path, epoch)
                
        # Final save
        if args.save_steps > 0:
            self.save(args.ckpt_path, self.epochs - 1)
    
    def _train_epoch(self, epoch: int) -> Dict[str, float]:
        """Train for one epoch"""
        self.model.train()
        
        step_bar = tqdm(
            range(len(self.train_dataloader)),
            desc=f"Train epoch {epoch}",
            disable=not self.strategy.is_rank_0(),
        )
        
        epoch_metrics = {
            'loss': 0.0,
            'preference_likelihood': 0.0,
            'kl_w': 0.0,
            'kl_z_chosen': 0.0,
            'kl_z_rejected': 0.0,
            'accuracy': 0.0,
            'reward_margin': 0.0,
        }
        
        for step, data in enumerate(self.train_dataloader):
            # Unpack data - expecting (prompt_ids, prompt_mask, chosen_ids, chosen_mask, rejected_ids, rejected_mask, margin)
            if len(data) == 7:
                prompt_ids, prompt_mask, chosen_ids, chosen_mask, rejected_ids, rejected_mask, margin = data
            else:
                prompt_ids, prompt_mask, chosen_ids, chosen_mask, rejected_ids, rejected_mask = data
                margin = None
                
            # Move to device
            device = torch.cuda.current_device()
            prompt_ids = prompt_ids.to(device)
            prompt_mask = prompt_mask.to(device)
            chosen_ids = chosen_ids.to(device)
            chosen_mask = chosen_mask.to(device)
            rejected_ids = rejected_ids.to(device)
            rejected_mask = rejected_mask.to(device)
            
            if margin is not None:
                margin = margin.to(device)
            
            # Forward pass
            reward_chosen, reward_rejected, (kl_w, kl_z_chosen, kl_z_rejected) = self.model(
                input_ids_x=prompt_ids,
                attention_mask_x=prompt_mask,
                input_ids_y=chosen_ids,
                attention_mask_y=chosen_mask,
                input_ids_y_prime=rejected_ids,
                attention_mask_y_prime=rejected_mask,
            )
            
            # Compute loss
            loss, metrics = self.loss_fn(
                rewards_chosen=reward_chosen,
                rewards_rejected=reward_rejected,
                kl_w=kl_w,
                kl_z_chosen=kl_z_chosen,
                kl_z_rejected=kl_z_rejected,
            )
            
            # Add auxiliary loss if applicable
            if self.aux_loss and hasattr(self.model, 'aux_loss'):
                aux_loss_val = self.model.aux_loss
                loss = loss + self.args.aux_loss_coef * aux_loss_val
                metrics['aux_loss'] = aux_loss_val.item()
            
            # Backward pass
            self.strategy.backward(loss, self.model, self.optimizer)
            
            # Gradient clipping
            self.strategy.optimizer_step(self.optimizer, self.model, self.scheduler, max_norm=self.max_norm)
            
            # Update metrics
            for key, value in metrics.items():
                if key in epoch_metrics:
                    epoch_metrics[key] += value
                    
            # Logging
            if step % self.args.logging_steps == 0:
                global_step = epoch * len(self.train_dataloader) + step
                self._log_metrics(metrics, global_step, prefix='train/')
                
            step_bar.update()
            step_bar.set_postfix({
                'loss': metrics['loss'],
                'acc': metrics['accuracy'],
                'kl_w': metrics['kl_w'],
            })
            
        step_bar.close()
        
        # Average metrics
        num_steps = len(self.train_dataloader)
        for key in epoch_metrics:
            epoch_metrics[key] /= num_steps
            
        return epoch_metrics
    
    def _eval_epoch(self, epoch: int) -> Dict[str, float]:
        """Evaluate for one epoch"""
        self.model.eval()
        
        eval_metrics = {
            'loss': 0.0,
            'preference_likelihood': 0.0,
            'kl_w': 0.0,
            'kl_z_chosen': 0.0,
            'kl_z_rejected': 0.0,
            'accuracy': 0.0,
            'reward_margin': 0.0,
        }
        
        all_rewards_chosen = []
        all_rewards_rejected = []
        
        with torch.no_grad():
            for data in tqdm(self.eval_dataloader, desc=f"Eval epoch {epoch}", disable=not self.strategy.is_rank_0()):
                # Unpack data
                if len(data) == 7:
                    prompt_ids, prompt_mask, chosen_ids, chosen_mask, rejected_ids, rejected_mask, margin = data
                else:
                    prompt_ids, prompt_mask, chosen_ids, chosen_mask, rejected_ids, rejected_mask = data
                    margin = None
                    
                # Move to device
                device = torch.cuda.current_device()
                prompt_ids = prompt_ids.to(device)
                prompt_mask = prompt_mask.to(device)
                chosen_ids = chosen_ids.to(device)
                chosen_mask = chosen_mask.to(device)
                rejected_ids = rejected_ids.to(device)
                rejected_mask = rejected_mask.to(device)
                
                # Forward pass
                reward_chosen, reward_rejected, (kl_w, kl_z_chosen, kl_z_rejected) = self.model(
                    input_ids_x=prompt_ids,
                    attention_mask_x=prompt_mask,
                    input_ids_y=chosen_ids,
                    attention_mask_y=chosen_mask,
                    input_ids_y_prime=rejected_ids,
                    attention_mask_y_prime=rejected_mask,
                )
                
                # Compute loss
                loss, metrics = self.loss_fn(
                    rewards_chosen=reward_chosen,
                    rewards_rejected=reward_rejected,
                    kl_w=kl_w,
                    kl_z_chosen=kl_z_chosen,
                    kl_z_rejected=kl_z_rejected,
                )
                
                # Update metrics
                for key, value in metrics.items():
                    if key in eval_metrics:
                        eval_metrics[key] += value
                        
                # Collect rewards for statistics
                all_rewards_chosen.extend(reward_chosen.cpu().tolist())
                all_rewards_rejected.extend(reward_rejected.cpu().tolist())
        
        # Average metrics
        num_steps = len(self.eval_dataloader)
        for key in eval_metrics:
            eval_metrics[key] /= num_steps
            
        # Log eval metrics
        global_step = (epoch + 1) * len(self.train_dataloader)
        self._log_metrics(eval_metrics, global_step, prefix='eval/')
        
        return eval_metrics
    
    def _update_reward_stats(self):
        """Update reward normalization statistics"""
        all_rewards = []
        
        with torch.no_grad():
            for data in self.eval_dataloader:
                # Process a subset for efficiency
                if len(all_rewards) > 1000:
                    break
                    
                # Unpack data
                if len(data) == 7:
                    prompt_ids, prompt_mask, chosen_ids, chosen_mask, rejected_ids, rejected_mask, _ = data
                else:
                    prompt_ids, prompt_mask, chosen_ids, chosen_mask, rejected_ids, rejected_mask = data
                    
                # Move to device
                device = torch.cuda.current_device()
                prompt_ids = prompt_ids.to(device)
                prompt_mask = prompt_mask.to(device)
                chosen_ids = chosen_ids.to(device)
                chosen_mask = chosen_mask.to(device)
                
                # Get rewards for chosen responses only
                reward_chosen = self.model(
                    input_ids_x=prompt_ids,
                    attention_mask_x=prompt_mask,
                    input_ids_y=chosen_ids,
                    attention_mask_y=chosen_mask,
                )
                
                all_rewards.extend(reward_chosen.cpu().tolist())
        
        # Update model statistics
        if all_rewards:
            rewards_tensor = torch.tensor(all_rewards)
            self.model.mean[0] = rewards_tensor.mean()
            self.model.std[0] = rewards_tensor.std()
            
            self.strategy.print(f"Updated reward stats - Mean: {self.model.mean[0]:.4f}, Std: {self.model.std[0]:.4f}")
    
    def _log_metrics(self, metrics: Dict[str, float], step: int, prefix: str = ''):
        """Log metrics to wandb/tensorboard"""
        if self._wandb and self.strategy.is_rank_0():
            log_dict = {f"{prefix}{k}": v for k, v in metrics.items()}
            self._wandb.log(log_dict, step=step)
            
        if self._tensorboard and self.strategy.is_rank_0():
            for key, value in metrics.items():
                self._tensorboard.add_scalar(f"{prefix}{key}", value, step)
    
    def save(self, path: str, epoch: int):
        """Save model checkpoint"""
        if self.strategy.is_rank_0():
            os.makedirs(path, exist_ok=True)
            
            # Save model state
            if self.save_hf_ckpt:
                model_path = os.path.join(path, f"vae_rm_epoch_{epoch}")
                self.model.save_pretrained(model_path)
                self.tokenizer.save_pretrained(model_path)
            
            # Save training state
            if not self.disable_ds_ckpt:
                state_dict = {
                    'epoch': epoch,
                    'model_state_dict': self.model.state_dict(),
                    'optimizer_state_dict': self.optimizer.state_dict(),
                    'scheduler_state_dict': self.scheduler.state_dict() if self.scheduler else None,
                    'consumed_samples': (epoch + 1) * len(self.train_dataloader.dataset),
                    'reward_mean': self.model.mean.item(),
                    'reward_std': self.model.std.item(),
                }
                torch.save(state_dict, os.path.join(path, f"checkpoint_epoch_{epoch}.pt"))
                
            self.strategy.print(f"Saved checkpoint for epoch {epoch} to {path}")
