import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Optional
import math

from openrlhf.models.loss import LogExpLoss, PairWiseLoss

def dirichlet_kl_divergence(alpha: torch.Tensor, beta: torch.Tensor) -> torch.Tensor:
    """
    Compute the KL divergence between two Dirichlet distributions
    \mathrm{KL}[P \| Q] = \ln \frac{\Gamma\left(\sum_{i=1}^{k} \alpha_{1i}\right)}{\Gamma\left(\sum_{i=1}^{k} \alpha_{2i}\right)} + \sum_{i=1}^{k} \ln \frac{\Gamma(\alpha_{2i})}{\Gamma(\alpha_{1i})} + \sum_{i=1}^{k}(\alpha_{1i} - \alpha_{2i}) \cdot \left[\psi(\alpha_{1i}) - \psi\left(\sum_{i=1}^{k} \alpha_{1i}\right)\right]

    Args:
        alpha: Parameters for Dirichlet distribution [batch_size, num_objectives]
        beta: Parameters for Dirichlet distribution [batch_size, num_objectives]

    Returns:
        KL divergence between two Dirichlet distributions [batch_size]
        torch.log(torch.gamma()) -> torch.lgamma()
    """
    # return torch.log(torch.gamma(torch.sum(alpha, dim=-1, keepdim=True)) / torch.gamma(torch.sum(beta, dim=-1, keepdim=True))) + torch.sum(torch.log(torch.gamma(beta) / torch.gamma(alpha)), dim=-1) + torch.sum((alpha - beta) * (torch.digamma(alpha) - torch.digamma(torch.sum(alpha, dim=-1, keepdim=True))), dim=-1)
    return torch.lgamma(torch.sum(alpha, dim=-1, keepdim=True)) - torch.lgamma(torch.sum(beta, dim=-1, keepdim=True)) + torch.sum(torch.lgamma(beta) - torch.lgamma(alpha), dim=-1) + torch.sum((alpha - beta) * (torch.digamma(alpha) - torch.digamma(torch.sum(alpha, dim=-1, keepdim=True))), dim=-1)

def normal_kl_divergence(mu: torch.Tensor, log_sigma: torch.Tensor) -> torch.Tensor:
    """
    Compute the KL divergence between two normal distributions
    """
    return 0.5 * torch.sum(mu**2 + torch.exp(2 * log_sigma) - 2 * log_sigma - 1, dim=-1)


class ELBOLoss(nn.Module):
    """
    ELBO Loss for Causal Reward Model with Variational Inference
    
    This implements the loss function from equation (9) in the provided image:
    - Pairwise preference loss: log σ(r(x_i, y_i; W_i, Z_{i,y}) - r(x_i, y_i'; W_i, Z_{i,y'}))
    - Variational inference terms for latent variables
    - Regularization terms for μ and σ parameters
    """
    
    def __init__(self, 
                 dirichlet_weight: float = 1.0,
                 normal_weight: float = 0.5,
                 margin_loss: bool = False):
        super().__init__()
        self.dirichlet_weight = dirichlet_weight
        self.normal_weight = normal_weight
        self.margin_loss = margin_loss
        
    def forward(self, 
                chosen_reward: torch.Tensor,
                reject_reward: torch.Tensor,
                weight_params: torch.Tensor,  # [batch_size, num_objectives]
                z_params_chosen: torch.Tensor,  # [batch_size, latent_dim, 2] (mu, log_sigma)
                z_params_reject: torch.Tensor,  # [batch_size, latent_dim, 2] (mu, log_sigma)
                loss_type: str = "sigmoid",
                margin: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, dict]:
        """
        Forward pass for ELBO loss
        
        Args:
            chosen_reward: Reward for chosen response [batch_size]
            reject_reward: Reward for rejected response [batch_size]
            weight_params: Parameters for weight distribution [batch_size, num_objectives, 2]
            z_params_chosen: Parameters for Z distribution (chosen) [batch_size, latent_dim, 2]
            z_params_reject: Parameters for Z distribution (reject) [batch_size, latent_dim, 2]
            loss_type: Type of pairwise loss function
            margin: Optional margin for preference loss
            
        Returns:
            loss: Total ELBO loss
            loss_dict: Dictionary with individual loss components
        """
        batch_size = chosen_reward.size(0)
        if loss_type == "sigmoid":
            preference_loss_fn = PairWiseLoss()
        else:
            preference_loss_fn = LogExpLoss()

        # 1. Pairwise preference loss: log σ(r_chosen - r_reject)
        if margin is not None and self.margin_loss:
            preference_loss = preference_loss_fn(chosen_reward, reject_reward, margin)
        else:
            preference_loss = preference_loss_fn(chosen_reward, reject_reward)
        # preference_loss = preference_loss.mean()
        
        # 2. Variational inference terms for weights W: the distribution of weight is a Dirichlet distribution with prior alpha = 1/num_objectives
        weight_alpha = weight_params
        prior_alpha = torch.ones(weight_alpha.size(1)).to(weight_alpha.device) / weight_alpha.size(1)
        weight_kl = dirichlet_kl_divergence(weight_alpha, prior_alpha)
        weight_kl = weight_kl.mean()
        
        # 3. Variational inference terms for latent features Z
        # For chosen responses
        z_mu_chosen = z_params_chosen[..., 0]  # [batch_size, latent_dim]
        z_log_sigma_chosen = z_params_chosen[..., 1]
        z_kl_chosen = normal_kl_divergence(z_mu_chosen, z_log_sigma_chosen)
        z_kl_chosen = z_kl_chosen.mean()
        
        
        # For rejected responses
        z_mu_reject = z_params_reject[..., 0]  # [batch_size, latent_dim]
        z_log_sigma_reject = z_params_reject[..., 1]
        z_kl_reject = normal_kl_divergence(z_mu_reject, z_log_sigma_reject)
        z_kl_reject = z_kl_reject.mean()


        
        # Total ELBO loss
        total_loss = (preference_loss + 
                     self.dirichlet_weight * weight_kl + 
                     self.normal_weight * (z_kl_chosen + z_kl_reject)
                     )
        
        loss_dict = {
            'preference_loss': preference_loss.item(),
            'weight_kl': weight_kl.item(),
            'z_kl_chosen': z_kl_chosen.item(),
            'z_kl_reject': z_kl_reject.item(),
            'total_loss': total_loss.item()
        }
        
        return total_loss, loss_dict
