import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Optional


class VAERewardLoss(nn.Module):
    """
    ELBO Loss for VAE Reward Model
    
    Implements the loss function from the provided formula:
    L_ELBO = E_q[log p(Y|X) + log p(L|W,Z)] 
             - KL[q(W|X)||p(W)] - KL[q(Z|X,Y)||p(Z)]
    
    For preference data, we have:
    - Reward modeling term: log σ(r(x,y;W,Z) - r(x,y';W,Z'))
    - KL terms for regularization
    """
    
    def __init__(
        self, 
        kl_weight: float = 1.0,
        preference_weight: float = 1.0,
        use_margin: bool = False,
    ):
        super().__init__()
        self.kl_weight = kl_weight
        self.preference_weight = preference_weight
        self.use_margin = use_margin
        
    def forward(
        self,
        reward_chosen: torch.Tensor,
        reward_rejected: torch.Tensor,
        kl_w: torch.Tensor,
        kl_z_chosen: torch.Tensor,
        kl_z_rejected: torch.Tensor,
        margin: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, dict]:
        """
        Compute ELBO loss for VAE reward model
        
        Args:
            reward_chosen: Reward predictions for chosen responses
            reward_rejected: Reward predictions for rejected responses
            kl_w: KL divergence for W (Dirichlet)
            kl_z_chosen: KL divergence for Z given chosen response
            kl_z_rejected: KL divergence for Z given rejected response
            margin: Optional margin for each sample
            
        Returns:
            loss: Total ELBO loss
            metrics: Dictionary of loss components for logging
        """
        # Preference loss (negative log likelihood)
        # Using log-sigmoid for numerical stability
        if self.use_margin and margin is not None:
            preference_loss = -F.logsigmoid(reward_chosen - reward_rejected - margin).mean()
        else:
            preference_loss = -F.logsigmoid(reward_chosen - reward_rejected).mean()
        
        # Total KL divergence
        # Average KL for Z since we have two samples (chosen and rejected)
        kl_z = 0.5 * (kl_z_chosen + kl_z_rejected)
        total_kl = kl_w + kl_z
        
        # Total ELBO loss (maximize ELBO = minimize negative ELBO)
        loss = self.preference_weight * preference_loss + self.kl_weight * total_kl
        
        # Metrics for logging
        metrics = {
            'loss': loss.item(),
            'preference_loss': preference_loss.item(),
            'kl_w': kl_w.item(),
            'kl_z_chosen': kl_z_chosen.item(),
            'kl_z_rejected': kl_z_rejected.item(),
            'kl_total': total_kl.item(),
            'reward_chosen_mean': reward_chosen.mean().item(),
            'reward_rejected_mean': reward_rejected.mean().item(),
            'reward_diff_mean': (reward_chosen - reward_rejected).mean().item(),
            'accuracy': (reward_chosen > reward_rejected).float().mean().item(),
        }
        
        return loss, metrics


class VAERewardDatasetLoss(nn.Module):
    """
    Dataset-level ELBO loss implementation based on the formulas in the image
    
    For standard preference dataset:
    L_ELBO(D) ≈ Σ[l_i log π_i + (1-l_i)log(1-π_i)] - KL_terms
    
    Where π_i is the Bernoulli parameter for preference prediction
    """
    
    def __init__(
        self,
        kl_weight: float = 1.0,
        num_preference_dims: int = 10,
        dirichlet_alpha: float = 1.0,
    ):
        super().__init__()
        self.kl_weight = kl_weight
        self.num_preference_dims = num_preference_dims
        self.register_buffer('dirichlet_alpha', torch.full((num_preference_dims,), dirichlet_alpha))
        
    def compute_dataset_elbo(
        self,
        preferences: torch.Tensor,  # Binary labels (N,)
        w_params_batch: torch.Tensor,  # Dirichlet parameters (N, K)
        z_means_batch: torch.Tensor,  # Gaussian means (N, latent_dim)
        z_logvars_batch: torch.Tensor,  # Gaussian log variances (N, latent_dim)
        reward_probs: torch.Tensor,  # Predicted probabilities π (N,)
    ) -> Tuple[torch.Tensor, dict]:
        """
        Compute dataset-level ELBO as shown in equation (8)
        """
        N = preferences.shape[0]
        
        # Preference likelihood term
        # E_q[log p(L|W,Z)] ≈ Σ[l_i log π_i + (1-l_i)log(1-π_i)]
        eps = 1e-8  # for numerical stability
        likelihood = (preferences * torch.log(reward_probs + eps) + 
                     (1 - preferences) * torch.log(1 - reward_probs + eps)).sum()
        
        # KL divergence for W (Dirichlet-Dirichlet)
        # Aggregate Dirichlet parameters across dataset
        alpha_hat = w_params_batch.mean(dim=0)  # Average parameters
        alpha_hat_0 = alpha_hat.sum()
        alpha_0 = self.dirichlet_alpha.sum()
        
        # Compute aggregated KL
        kl_w_dataset = torch.lgamma(alpha_hat_0) - torch.lgamma(alpha_hat).sum()
        kl_w_dataset = kl_w_dataset - torch.lgamma(alpha_0) + torch.lgamma(self.dirichlet_alpha).sum()
        kl_w_dataset = kl_w_dataset + ((alpha_hat - self.dirichlet_alpha) * 
                                       (torch.digamma(alpha_hat) - torch.digamma(alpha_hat_0))).sum()
        
        # KL divergence for Z (Gaussian-Gaussian)
        # Sum over all samples and dimensions
        kl_z_dataset = 0.5 * (z_means_batch.pow(2) + z_logvars_batch.exp() - z_logvars_batch - 1).sum()
        
        # Total ELBO
        elbo = likelihood - self.kl_weight * (kl_w_dataset + kl_z_dataset)
        
        # Normalize by dataset size
        elbo_normalized = elbo / N
        
        metrics = {
            'elbo': elbo.item(),
            'elbo_normalized': elbo_normalized.item(),
            'likelihood': likelihood.item() / N,
            'kl_w_dataset': kl_w_dataset.item(),
            'kl_z_dataset': kl_z_dataset.item() / N,
        }
        
        return -elbo_normalized, metrics  # Return negative ELBO for minimization


class VAEPreferenceLoss(nn.Module):
    """
    Preference-based ELBO loss as shown in equation (9)
    
    For preference pairs (x_i, y_i, y'_i) where y_i is preferred over y'_i:
    L_ELBO^pref(D) ≈ Σ[log σ(r(x_i,y_i;W_i,Z_i,y) - r(x_i,y'_i;W_i,Z_i,y'))] - KL_terms
    """
    
    def __init__(
        self,
        kl_weight: float = 1.0,
        beta: float = 1.0,  # Temperature parameter for sigmoid
    ):
        super().__init__()
        self.kl_weight = kl_weight
        self.beta = beta
        
    def forward(
        self,
        rewards_chosen: torch.Tensor,  # r(x,y;W,Z)
        rewards_rejected: torch.Tensor,  # r(x,y';W,Z')
        kl_w: torch.Tensor,  # KL[q(W|X)||p(W)]
        kl_z_chosen: torch.Tensor,  # KL[q(Z|X,Y)||p(Z)]
        kl_z_rejected: torch.Tensor,  # KL[q(Z|X,Y')||p(Z)]
    ) -> Tuple[torch.Tensor, dict]:
        """
        Compute preference-based ELBO loss
        """
        batch_size = rewards_chosen.shape[0]
        
        # Preference likelihood: log σ(r_chosen - r_rejected)
        preference_likelihood = F.logsigmoid(self.beta * (rewards_chosen - rewards_rejected)).mean()
        
        # Total KL (average over chosen and rejected)
        kl_z_total = 0.5 * (kl_z_chosen + kl_z_rejected)
        kl_total = kl_w + kl_z_total
        
        # ELBO = likelihood - KL
        elbo = preference_likelihood - self.kl_weight * kl_total
        
        # Loss is negative ELBO
        loss = -elbo
        
        metrics = {
            'loss': loss.item(),
            'elbo': elbo.item(),
            'preference_likelihood': preference_likelihood.item(),
            'kl_w': kl_w.item(),
            'kl_z_chosen': kl_z_chosen.item(), 
            'kl_z_rejected': kl_z_rejected.item(),
            'kl_total': kl_total.item(),
            'accuracy': (rewards_chosen > rewards_rejected).float().mean().item(),
            'reward_margin': (rewards_chosen - rewards_rejected).mean().item(),
        }
        
        return loss, metrics
