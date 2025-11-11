import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Dirichlet, Normal
from transformers import AutoConfig, AutoModel
import numpy as np
from typing import Optional, Tuple


class VAERewardModel(nn.Module):
    """
    VAE-based Reward Model implementing the causal structure:
    X -> W (preference weights)
    X, Y -> Z (latent features)
    W, Z -> L (preference prediction)
    
    with ELBO loss including Dirichlet-Dirichlet and Gaussian-Gaussian KL terms
    """
    
    def __init__(
        self, 
        config: AutoConfig,
        base_model_prefix: str = "model",
        num_preference_dims: int = 10,  # K in the formula
        latent_dim: int = 64,  # dimension of Z
        dirichlet_alpha: float = 1.0,  # prior parameter for Dirichlet
    ):
        super().__init__()
        self.config = config
        self.base_model_prefix = base_model_prefix
        self.num_preference_dims = num_preference_dims
        self.latent_dim = latent_dim
        
        # Base transformer model
        self.base_model = AutoModel.from_config(config)
        
        # Networks for predicting W from X
        self.w_encoder = nn.Sequential(
            nn.Linear(config.hidden_size, config.hidden_size // 2),
            nn.ReLU(),
            nn.Linear(config.hidden_size // 2, num_preference_dims)
        )
        
        # Networks for predicting Z from X and Y
        self.z_encoder_mean = nn.Sequential(
            nn.Linear(config.hidden_size * 2, config.hidden_size),
            nn.ReLU(),
            nn.Linear(config.hidden_size, latent_dim)
        )
        
        self.z_encoder_logvar = nn.Sequential(
            nn.Linear(config.hidden_size * 2, config.hidden_size),
            nn.ReLU(),
            nn.Linear(config.hidden_size, latent_dim)
        )
        
        # Network for predicting preference from W and Z
        self.preference_head = nn.Sequential(
            nn.Linear(num_preference_dims + latent_dim, config.hidden_size // 2),
            nn.ReLU(),
            nn.Linear(config.hidden_size // 2, 1)
        )
        
        # Prior parameters
        self.register_buffer('dirichlet_alpha', torch.full((num_preference_dims,), dirichlet_alpha))
        
        # For reward normalization
        self.register_buffer("mean", torch.zeros(1), persistent=False)
        self.register_buffer("std", torch.ones(1), persistent=False)
        
    def encode_text(self, input_ids, attention_mask):
        """Encode text input using the base model"""
        outputs = self.base_model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=True
        )
        # Use pooled output or last hidden state
        if hasattr(outputs, 'pooler_output') and outputs.pooler_output is not None:
            return outputs.pooler_output
        else:
            # Mean pooling over sequence length
            hidden_states = outputs.last_hidden_state
            mask_expanded = attention_mask.unsqueeze(-1).expand(hidden_states.size()).float()
            sum_embeddings = torch.sum(hidden_states * mask_expanded, 1)
            sum_mask = torch.clamp(mask_expanded.sum(1), min=1e-9)
            return sum_embeddings / sum_mask
    
    def predict_w(self, x_encoded):
        """Predict preference weights W from input X"""
        # Get raw logits
        w_logits = self.w_encoder(x_encoded)
        # Apply softplus to ensure positive values, then normalize
        w_params = F.softplus(w_logits) + 1e-6
        return w_params
    
    def predict_z(self, x_encoded, y_encoded):
        """Predict latent features Z from X and Y"""
        # Concatenate X and Y representations
        xy_concat = torch.cat([x_encoded, y_encoded], dim=-1)
        
        # Predict mean and log variance
        z_mean = self.z_encoder_mean(xy_concat)
        z_logvar = self.z_encoder_logvar(xy_concat)
        
        return z_mean, z_logvar
    
    def reparameterize(self, mean, logvar):
        """Reparameterization trick for Gaussian"""
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mean + eps * std
    
    def forward(
        self,
        input_ids_x: torch.LongTensor,
        attention_mask_x: torch.Tensor,
        input_ids_y: torch.LongTensor,
        attention_mask_y: torch.Tensor,
        input_ids_y_prime: Optional[torch.LongTensor] = None,
        attention_mask_y_prime: Optional[torch.Tensor] = None,
        return_components: bool = False,
    ):
        """
        Forward pass for VAE reward model
        
        Args:
            input_ids_x: Input token ids for X (prompt)
            attention_mask_x: Attention mask for X
            input_ids_y: Input token ids for Y (chosen response)
            attention_mask_y: Attention mask for Y
            input_ids_y_prime: Input token ids for Y' (rejected response)
            attention_mask_y_prime: Attention mask for Y'
            return_components: Whether to return intermediate components
            
        Returns:
            If training (with Y'): tuple of (reward_y, reward_y_prime, elbo_loss, components)
            If inference: reward_y
        """
        # Encode inputs
        x_encoded = self.encode_text(input_ids_x, attention_mask_x)
        y_encoded = self.encode_text(input_ids_y, attention_mask_y)
        
        # Predict W from X
        w_params = self.predict_w(x_encoded)
        
        # Sample W from Dirichlet during training
        if self.training:
            w_dist = Dirichlet(w_params)
            w_samples = w_dist.rsample()
        else:
            # Use mean for inference
            w_samples = w_params / w_params.sum(dim=-1, keepdim=True)
        
        # Predict Z from X and Y
        z_mean_y, z_logvar_y = self.predict_z(x_encoded, y_encoded)
        
        # Sample Z
        if self.training:
            z_samples_y = self.reparameterize(z_mean_y, z_logvar_y)
        else:
            z_samples_y = z_mean_y
        
        # Predict preference for Y
        wz_concat_y = torch.cat([w_samples, z_samples_y], dim=-1)
        reward_y = self.preference_head(wz_concat_y).squeeze(-1)
        
        # If Y' is provided (training mode)
        if input_ids_y_prime is not None:
            y_prime_encoded = self.encode_text(input_ids_y_prime, attention_mask_y_prime)
            
            # Predict Z from X and Y'
            z_mean_y_prime, z_logvar_y_prime = self.predict_z(x_encoded, y_prime_encoded)
            
            if self.training:
                z_samples_y_prime = self.reparameterize(z_mean_y_prime, z_logvar_y_prime)
            else:
                z_samples_y_prime = z_mean_y_prime
            
            # Predict preference for Y'
            wz_concat_y_prime = torch.cat([w_samples, z_samples_y_prime], dim=-1)
            reward_y_prime = self.preference_head(wz_concat_y_prime).squeeze(-1)
            
            # Calculate ELBO loss components
            # KL divergence for W (Dirichlet-Dirichlet)
            kl_w = self.compute_dirichlet_kl(w_params, self.dirichlet_alpha)
            
            # KL divergence for Z (Gaussian-Gaussian)
            kl_z_y = self.compute_gaussian_kl(z_mean_y, z_logvar_y)
            kl_z_y_prime = self.compute_gaussian_kl(z_mean_y_prime, z_logvar_y_prime)
            
            if return_components:
                components = {
                    'w_params': w_params,
                    'w_samples': w_samples,
                    'z_mean_y': z_mean_y,
                    'z_logvar_y': z_logvar_y,
                    'z_samples_y': z_samples_y,
                    'z_mean_y_prime': z_mean_y_prime,
                    'z_logvar_y_prime': z_logvar_y_prime,
                    'z_samples_y_prime': z_samples_y_prime,
                    'kl_w': kl_w,
                    'kl_z_y': kl_z_y,
                    'kl_z_y_prime': kl_z_y_prime,
                }
                return reward_y, reward_y_prime, (kl_w, kl_z_y, kl_z_y_prime), components
            
            return reward_y, reward_y_prime, (kl_w, kl_z_y, kl_z_y_prime)
        
        # Inference mode - normalize reward if needed
        if not self.training and hasattr(self.config, 'normalize_reward') and self.config.normalize_reward:
            reward_y = (reward_y - self.mean) / self.std
            
        return reward_y
    
    def compute_dirichlet_kl(self, q_alpha, p_alpha):
        """
        Compute KL divergence between two Dirichlet distributions
        KL[q||p] = log Γ(α̂₀) - Σ log Γ(α̂ᵢ) - log Γ(α₀) + Σ log Γ(αᵢ)
                   + Σ (α̂ᵢ - αᵢ)[ψ(α̂ᵢ) - ψ(α̂₀)]
        """
        q_alpha0 = q_alpha.sum(dim=-1)
        p_alpha0 = p_alpha.sum(dim=-1)
        
        # Log gamma terms
        kl = torch.lgamma(q_alpha0) - torch.lgamma(q_alpha).sum(dim=-1)
        kl = kl - torch.lgamma(p_alpha0) + torch.lgamma(p_alpha).sum(dim=-1)
        
        # Digamma terms
        kl = kl + ((q_alpha - p_alpha) * (torch.digamma(q_alpha) - torch.digamma(q_alpha0).unsqueeze(-1))).sum(dim=-1)
        
        return kl.mean()
    
    def compute_gaussian_kl(self, mean, logvar):
        """
        Compute KL divergence from N(mean, var) to N(0, I)
        KL = 0.5 * Σ(μ² + σ² - log σ² - 1)
        """
        kl = 0.5 * (mean.pow(2) + logvar.exp() - logvar - 1).sum(dim=-1)
        return kl.mean()


def get_vae_reward_model(
    pretrain_path: str,
    num_preference_dims: int = 10,
    latent_dim: int = 64,
    dirichlet_alpha: float = 1.0,
    normalize_reward: bool = False,
    use_flash_attention_2: bool = False,
    bf16: bool = True,
    load_in_4bit: bool = False,
    device_map=None,
    **kwargs
):
    """Factory function to create VAE reward model"""
    from transformers import AutoConfig
    
    config = AutoConfig.from_pretrained(pretrain_path, trust_remote_code=True)
    config.normalize_reward = normalize_reward
    
    # Configure model dtype and attention
    if bf16:
        config.torch_dtype = torch.bfloat16
    if use_flash_attention_2:
        config._attn_implementation = "flash_attention_2"
        
    model = VAERewardModel(
        config,
        num_preference_dims=num_preference_dims,
        latent_dim=latent_dim,
        dirichlet_alpha=dirichlet_alpha,
    )
    
    # Initialize base model weights from pretrained
    if pretrain_path:
        from transformers import AutoModel
        pretrained_model = AutoModel.from_pretrained(
            pretrain_path,
            config=config,
            device_map=device_map,
            trust_remote_code=True,
        )
        model.base_model = pretrained_model
    
    return model
