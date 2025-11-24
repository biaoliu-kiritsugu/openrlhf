import torch
import torch.nn as nn
from typing import Optional, Tuple
from transformers import AutoConfig, AutoModel
from .ring_attn_utils import gather_and_pad_tensor, unpad_and_slice_tensor
import sys


def _get_causal_reward_model(base_pretrained_model, base_llm_model, 
                           value_head_prefix="score", 
                           packing_samples=False,
                           num_objectives=4,
                           latent_dim=32,
                           assistant_token_ids=None):
    """
    Create a causal reward model that predicts:
    1. Weights W for different preference objectives (based on prompt only)
    2. Low-dimensional latent features Z (based on full sequence)
    3. Final reward based on W and Z
    """
    
    class CausalRewardModel(base_pretrained_model):
        supports_gradient_checkpointing = True
        
        def __init__(self, config: AutoConfig):
            super().__init__(config)
            setattr(self, self.base_model_prefix, base_llm_model(config))
            
            self.value_head_prefix = value_head_prefix
            self.num_objectives = getattr(config, 'num_objectives', num_objectives)
            self.latent_dim = getattr(config, 'latent_dim', latent_dim)
            self.packing_samples = packing_samples
            
            # Get assistant token ids from config (e.g., for "<|im_start|>assistant")
            assistant_ids = getattr(config, 'assistant_token_ids', assistant_token_ids)
            if assistant_ids is not None:
                self.register_buffer("assistant_token_ids", torch.tensor(assistant_ids, dtype=torch.long), persistent=False)
            else:
                self.assistant_token_ids = None
            
            # Weight prediction head: predicts μ and log(σ) for each objective
            self.dirichlet_scale_param = 1000
            # self.weight_head = nn.Linear(config.hidden_size, self.num_objectives, bias=False)
            self.weight_head = nn.Sequential(
                nn.Linear(config.hidden_size, config.hidden_size),
                nn.ReLU(),
                nn.Linear(config.hidden_size, self.num_objectives),
            )
            self.weight_head_transform = nn.Sequential(
                nn.Linear(self.num_objectives, self.latent_dim),
                nn.ReLU(),
                nn.Linear(self.latent_dim, self.latent_dim),
            )

            # Latent feature prediction head: predicts μ and log(σ) for latent features
            self.latent_head = nn.Linear(config.hidden_size, self.latent_dim * 2, bias=False)
            
            # Final reward prediction: combines weights and latent features
            # Input: [weights (num_objectives) + latent_features (latent_dim)]
            self.reward_combiner = nn.Sequential(
                nn.Linear(self.latent_dim + self.latent_dim, config.hidden_size // 2),
                nn.ReLU(),
                nn.Linear(config.hidden_size // 2, 1, bias=False)
            )
            
            # Alternative: Direct reward head (for comparison)
            setattr(self, value_head_prefix, nn.Linear(config.hidden_size, 1, bias=False))
            
            # Normalization parameters
            self.normalize_reward = getattr(config, 'normalize_reward', False)
            self.register_buffer("mean", torch.zeros(1), persistent=False)
            self.register_buffer("std", torch.ones(1), persistent=False)
            
            # Load mean/std from config if available
            if hasattr(config, "mean"):
                self.mean[0] = config.mean
                self.std[0] = config.std
                
            # Initialize heads
            self._init_heads()
            
        def _init_heads(self):
            """Initialize the prediction heads"""
            # Initialize weight head with small values
            # nn.init.normal_(self.weight_head.weight, mean=0.0, std=0.01)
            for layer in self.weight_head:
                if isinstance(layer, nn.Linear):
                    nn.init.normal_(layer.weight, mean=0.0, std=0.01)
                    if layer.bias is not None:
                        nn.init.zeros_(layer.bias)
            
            # Initialize latent head with small values
            nn.init.normal_(self.latent_head.weight, mean=0.0, std=0.01)
            
            # Initialize reward combiner
            for layer in self.reward_combiner:
                if isinstance(layer, nn.Linear):
                    nn.init.normal_(layer.weight, mean=0.0, std=0.02)
                    if layer.bias is not None:
                        nn.init.zeros_(layer.bias)
        
        def reparameterize(self, mu: torch.Tensor, log_sigma: torch.Tensor) -> torch.Tensor:
            """
            Reparameterization trick for variational inference
            """
            if self.training:
                std = torch.exp(0.5 * log_sigma)
                eps = torch.randn_like(std)
                return mu + eps * std
            else:
                return mu
        
        def find_assistant_position(self, input_ids: torch.Tensor) -> torch.Tensor:
            """
            Find the position of assistant token sequence (e.g., "<|im_start|>assistant")
            from the end of each sequence. Returns the position before the assistant tokens.
            """
            batch_size, seq_len = input_ids.shape
            assistant_len = len(self.assistant_token_ids)
            
            # Move assistant_token_ids to the same device as input_ids
            assistant_ids = self.assistant_token_ids.to(input_ids.device)
            
            # Create positions tensor with default values (last position)
            positions = torch.full((batch_size,), seq_len - 1, dtype=torch.long, device=input_ids.device)
            
            # Vectorized search: for single token
            if assistant_len == 1:
                # Find all occurrences of the assistant token
                matches = (input_ids == assistant_ids[0])
                # For each batch, find the last occurrence
                for i in range(batch_size):
                    match_indices = torch.where(matches[i])[0]
                    if len(match_indices) > 0:
                        positions[i] = match_indices[-1].item() - 1
            else:
                # For multi-token sequence, check each position
                for i in range(batch_size):
                    # Search backwards
                    for j in range(seq_len - assistant_len, -1, -1):
                        if torch.all(input_ids[i, j:j+assistant_len] == assistant_ids):
                            positions[i] = j - 1
                            break
            
            return positions.unsqueeze(1)
        
        def forward(self,
                   input_ids: torch.LongTensor = None,
                   attention_mask: Optional[torch.Tensor] = None,
                   return_output=False,
                   ring_attn_group=None,
                   pad_sequence=False,
                   packed_seq_lens=None) -> torch.Tensor:
            
            original_input_ids = input_ids.clone()
            batch, seqlen = input_ids.size()
            eos_indices = attention_mask.size(1) - 1 - attention_mask.long().fliplr().argmax(dim=1, keepdim=True)
            forward_attention_mask = attention_mask
            
            if self.packing_samples:
                input_ids, position_ids, _, ring_attn_pad_len, indices = unpad_and_slice_tensor(
                    input_ids, attention_mask, ring_attn_group
                )
                forward_attention_mask = None
            else:
                position_ids = attention_mask.long().cumsum(-1) - 1
                position_ids.masked_fill_(attention_mask == 0, 1)
            
            # Get base model outputs
            outputs = getattr(self, self.base_model_prefix)(
                input_ids, attention_mask=forward_attention_mask, position_ids=position_ids
            )
            last_hidden_states = outputs["last_hidden_state"]
            # print(last_hidden_states.shape)
            if self.packing_samples:
                last_hidden_states = gather_and_pad_tensor(
                    last_hidden_states, ring_attn_group, ring_attn_pad_len, indices, batch, seqlen
                )
            
            # Get the final token representation for each sequence
            final_hidden = last_hidden_states.gather(
                dim=1, 
                index=eos_indices.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, 1, last_hidden_states.size(-1))
            ).squeeze(1).squeeze(1)  # [batch_size, hidden_size]
            
            # Find assistant token position to extract prompt-only hidden states
            # print("input_ids.shape:", input_ids.shape)
            # sys.exit()
            assistant_positions = self.find_assistant_position(original_input_ids)
            # print("assistant_positions.shape:", assistant_positions.shape)
            if assistant_positions is not None:
                # Get hidden state at the position before assistant tokens for weight prediction
                prompt_hidden = last_hidden_states.gather(
                    dim=1,
                    index=assistant_positions.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, 1, last_hidden_states.size(-1))
                ).squeeze(1).squeeze(1)  # [batch_size, hidden_size]
                # print("prompt_hidden.shape:", prompt_hidden.shape)
            else:
                # Fallback to using final hidden state if no assistant tokens found
                prompt_hidden = final_hidden
            
            # sys.exit()
            # Predict weight parameters for each objective (based on prompt only)
            weight_params = self.weight_head(prompt_hidden.clone().detach())  # [batch_size, num_objectives]
            # weight_params = torch.relu(weight_params)
            weight_params = torch.softmax(weight_params, dim=-1) 
            weight_distribution = torch.distributions.dirichlet.Dirichlet(weight_params * self.dirichlet_scale_param)
            weights = weight_distribution.sample()
            # print("weights.shape:", weights.shape)
            # weights = weights.squeeze(1)
            # print("weights.shape after squeeze:", weights.shape)
            
            # Predict latent feature parameters (μ, log_σ)
            latent_params = self.latent_head(final_hidden)  # [batch_size, latent_dim * 2]
            latent_params = latent_params.view(batch, self.latent_dim, 2)
            latent_mu, latent_log_sigma = latent_params[..., 0], latent_params[..., 1]
            latent_features = self.reparameterize(latent_mu, latent_log_sigma)  # [batch_size, latent_dim]
            # print("latent_features.shape:", latent_features.shape)
            
            # print(weights.shape)
            # print(latent_features.shape)
            # Combine weights and latent features to predict final reward
            combined_features = torch.cat([self.weight_head_transform(weights.clone().detach()), latent_features], dim=-1)  # [batch_size, num_objectives + latent_dim]
            causal_reward = self.reward_combiner(combined_features).squeeze(-1)  # [batch_size]
            
            if not self.training and self.normalize_reward:
                causal_reward = (causal_reward - self.mean) / self.std
            
            result = {
                'causal_reward': causal_reward,
                'weight_params': weight_params,
                'latent_params': latent_params,
                'weights': weights,
                'latent_features': latent_features
            }
            
            if return_output:
                result['outputs'] = outputs
                
            return result
    
    return CausalRewardModel


def get_causal_llm_for_sequence_regression(
    model_name_or_path: str,
    model_type: str = "causal_reward",
    *,
    bf16=True,
    load_in_4bit=False,
    lora_rank=0,
    lora_alpha=16,
    target_modules=None,
    lora_dropout=0,
    normalize_reward=False,
    use_flash_attention_2=False,
    ds_config: dict = None,
    init_value_head: bool = False,
    value_head_prefix="score",
    device_map=None,
    packing_samples=False,
    num_objectives=4,
    latent_dim=32,
    **kwargs,
) -> nn.Module:
    """
    Create a causal reward model with weight and latent feature prediction
    """
    from transformers import AutoConfig, AutoModel, AutoTokenizer
    from transformers.integrations.deepspeed import HfDeepSpeedConfig
    from peft import LoraConfig, get_peft_model
    import torch
    
    config = AutoConfig.from_pretrained(model_name_or_path, trust_remote_code=True)
    config.normalize_reward = normalize_reward
    config.num_objectives = num_objectives
    config.latent_dim = latent_dim
    config._attn_implementation = "flash_attention_2" if use_flash_attention_2 else "eager"
    
    # Auto-detect assistant token ids for prompt separation
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_name_or_path, trust_remote_code=True)
        # For Qwen3 and similar models, detect "<|im_start|>assistant"
        assistant_text = "<|im_start|>assistant"
        assistant_token_ids = tokenizer.encode(assistant_text, add_special_tokens=False)
        if len(assistant_token_ids) > 0:
            config.assistant_token_ids = assistant_token_ids
        else:
            config.assistant_token_ids = None
    except Exception as e:
        print(f"Warning: Failed to load tokenizer or detect assistant tokens: {e}")
        config.assistant_token_ids = None
    
    value_head_prefix = getattr(config, "value_head_prefix", value_head_prefix)
    
    base_class = AutoModel._model_mapping[type(config)]
    base_pretrained_class = base_class.__base__
    assistant_token_ids = getattr(config, 'assistant_token_ids', None)
    cls_class = _get_causal_reward_model(
        base_pretrained_class, base_class, value_head_prefix, packing_samples, num_objectives, latent_dim, assistant_token_ids
    )
    
    # DeepSpeed configuration
    if ds_config is not None and ds_config["zero_optimization"]["stage"] == 3:
        dschf = HfDeepSpeedConfig(ds_config)
    else:
        dschf = None
    
    # 4-bit quantization
    if load_in_4bit:
        from transformers import BitsAndBytesConfig
        assert bf16, "we only support bnb_4bit_compute_dtype = bf16"
        nf4_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
    else:
        nf4_config = None
    
    model = cls_class.from_pretrained(
        model_name_or_path,
        config=config,
        torch_dtype=torch.bfloat16 if bf16 else torch.float16,
        quantization_config=nf4_config,
        device_map=device_map,
        trust_remote_code=True,
        **kwargs,
    )
    
    # LoRA configuration
    if lora_rank > 0:
        lora_config = LoraConfig(
            r=lora_rank,
            lora_alpha=lora_alpha,
            target_modules=target_modules,
            lora_dropout=lora_dropout,
            bias="none",
            task_type="FEATURE_EXTRACTION",
        )
        model = get_peft_model(model, lora_config)
        
        if load_in_4bit:
            from peft.tuners.lora import LoraLayer
            for name, module in model.named_modules():
                if isinstance(module, LoraLayer):
                    module = module.to(torch.bfloat16 if bf16 else torch.float16)
                if "norm" in name:
                    module = module.to(torch.float32)
                if any(x in name for x in ["lm_head", "embed_tokens", "wte", "wpe"]):
                    if hasattr(module, "weight"):
                        module = module.to(torch.bfloat16 if bf16 else torch.float16)
    
    return model
