from typing import Callable, Optional, Tuple
import torch
from torch.utils.data import Dataset

from openrlhf.datasets.utils import exist_and_not_none
from openrlhf.utils.utils import zero_pad_sequences


def preprocess_vae_data(
    data,
    input_template=None,
    prompt_key=None,
    chosen_key="chosen",
    rejected_key="rejected",
    apply_chat_template=None,
) -> Tuple[str, str, str, Optional[float]]:
    """
    Preprocess data for VAE reward model training
    Returns: (prompt, chosen, rejected, margin)
    """
    if apply_chat_template:
        if prompt_key:
            prompt = apply_chat_template(data[prompt_key], tokenize=False, add_generation_prompt=True)
            chosen = apply_chat_template(data[prompt_key] + data[chosen_key], tokenize=False)[len(prompt):]
            rejected = apply_chat_template(data[prompt_key] + data[rejected_key], tokenize=False)[len(prompt):]
        else:
            prompt = ""
            chosen = apply_chat_template(data[chosen_key], tokenize=False)
            rejected = apply_chat_template(data[rejected_key], tokenize=False)
    else:
        if prompt_key:
            prompt = data[prompt_key]
            if input_template:
                prompt = input_template.format(prompt)
        else:
            prompt = ""
        chosen = data[chosen_key]
        rejected = data[rejected_key]

    # Extract margin if available
    margin = data.get("margin", None)
    if margin is not None and isinstance(margin, (int, float)):
        margin = float(margin)

    return prompt, chosen, rejected, margin


class VAERewardDataset(Dataset):
    """
    Dataset for VAE reward model training
    
    Handles triplet inputs (X, Y, Y') where:
    - X is the prompt/input
    - Y is the chosen/preferred response  
    - Y' is the rejected/less preferred response
    
    Args:
        dataset: HuggingFace dataset containing preference pairs
        tokenizer: Tokenizer for encoding text
        max_length: Maximum sequence length
        strategy: Training strategy containing args
        input_template: Optional template for formatting prompts
        num_processors: Number of processes for parallel data processing
    """
    
    def __init__(
        self,
        dataset,
        tokenizer: Callable,
        max_length: int,
        strategy,
        input_template: Optional[str] = None,
        num_processors: int = 8,
    ) -> None:
        super().__init__()
        self.tokenizer = tokenizer
        self.strategy = strategy
        self.max_length = max_length
        
        # Configuration from strategy args
        self.input_template = input_template
        self.prompt_key = getattr(self.strategy.args, "prompt_key", None)
        self.chosen_key = getattr(self.strategy.args, "chosen_key", "chosen")
        self.rejected_key = getattr(self.strategy.args, "rejected_key", "rejected")
        self.apply_chat_template = getattr(self.strategy.args, "apply_chat_template", False)
        
        if self.apply_chat_template:
            self.apply_chat_template = self.tokenizer.apply_chat_template
            tokenizer_chat_template = getattr(self.strategy.args, "tokenizer_chat_template", None)
            if tokenizer_chat_template:
                self.tokenizer.chat_template = tokenizer_chat_template
        
        # Process dataset in parallel
        processed_dataset = dataset.map(
            self.process_data,
            remove_columns=dataset.column_names,
            num_proc=num_processors
        )
        
        # Filter out None values
        processed_dataset = processed_dataset.filter(lambda x: x["prompt"] is not None)
        
        # Store processed data
        self.prompts = processed_dataset["prompt"]
        self.chosens = processed_dataset["chosen"]
        self.rejects = processed_dataset["reject"]
        self.margins = processed_dataset["margin"]
        
    def process_data(self, data):
        """Process a single data sample"""
        prompt, chosen, reject, margin = preprocess_vae_data(
            data,
            self.input_template,
            self.prompt_key,
            self.chosen_key,
            self.rejected_key,
            self.apply_chat_template,
        )
        
        # Check if prompt is too long
        if prompt:
            prompt_token = self.tokenizer(
                prompt,
                max_length=self.max_length,
                padding=False,
                truncation=True,
                return_tensors="pt",
                add_special_tokens=False,
            )
            prompt_ids_len = prompt_token["attention_mask"].int().sum().item()
            
            # Filter samples that are too long (leave space for responses)
            if prompt_ids_len >= self.max_length - 10:
                prompt = None
        
        return {
            "prompt": prompt,
            "chosen": chosen,
            "reject": reject,
            "margin": margin,
        }
    
    def __len__(self):
        return len(self.prompts)
    
    def __getitem__(self, idx):
        prompt = self.prompts[idx]
        chosen = self.chosens[idx]
        reject = self.rejects[idx]
        margin = self.margins[idx]
        
        return prompt, chosen, reject, margin
    
    def collate_fn(self, batch):
        """
        Collate function for batching samples
        
        Returns:
            Tuple of (prompt_ids, prompt_mask, chosen_ids, chosen_mask, 
                     rejected_ids, rejected_mask, margins)
        """
        prompts, chosens, rejects, margins = zip(*batch)
        
        # Tokenize prompts
        prompt_tokens = self.tokenizer(
            list(prompts),
            max_length=self.max_length,
            padding=True,
            truncation=True,
            return_tensors="pt",
        )
        
        # Tokenize chosen responses
        chosen_tokens = self.tokenizer(
            list(chosens),
            max_length=self.max_length,
            padding=True,
            truncation=True,
            return_tensors="pt",
        )
        
        # Tokenize rejected responses
        reject_tokens = self.tokenizer(
            list(rejects),
            max_length=self.max_length,
            padding=True,
            truncation=True,
            return_tensors="pt",
        )
        
        # Handle margins
        margin_tensor = None
        if any(m is not None for m in margins):
            margin_values = [m if m is not None else 0.0 for m in margins]
            margin_tensor = torch.tensor(margin_values, dtype=torch.float32)
        
        if margin_tensor is not None:
            return (
                prompt_tokens["input_ids"],
                prompt_tokens["attention_mask"],
                chosen_tokens["input_ids"],
                chosen_tokens["attention_mask"],
                reject_tokens["input_ids"],
                reject_tokens["attention_mask"],
                margin_tensor,
            )
        else:
            return (
                prompt_tokens["input_ids"],
                prompt_tokens["attention_mask"],
                chosen_tokens["input_ids"],
                chosen_tokens["attention_mask"],
                reject_tokens["input_ids"],
                reject_tokens["attention_mask"],
            )


class VAERewardInferenceDataset(Dataset):
    """
    Dataset for VAE reward model inference
    
    Handles pairs (X, Y) for single response evaluation
    """
    
    def __init__(
        self,
        dataset,
        tokenizer: Callable,
        max_length: int,
        strategy,
        input_template: Optional[str] = None,
        response_key: str = "response",
        num_processors: int = 8,
    ) -> None:
        super().__init__()
        self.tokenizer = tokenizer
        self.strategy = strategy
        self.max_length = max_length
        self.response_key = response_key
        
        # Configuration from strategy args
        self.input_template = input_template
        self.prompt_key = getattr(self.strategy.args, "prompt_key", None)
        self.apply_chat_template = getattr(self.strategy.args, "apply_chat_template", False)
        
        if self.apply_chat_template:
            self.apply_chat_template = self.tokenizer.apply_chat_template
            tokenizer_chat_template = getattr(self.strategy.args, "tokenizer_chat_template", None)
            if tokenizer_chat_template:
                self.tokenizer.chat_template = tokenizer_chat_template
        
        # Process dataset
        processed_dataset = dataset.map(
            self.process_data,
            remove_columns=dataset.column_names,
            num_proc=num_processors
        )
        
        # Filter out None values
        processed_dataset = processed_dataset.filter(lambda x: x["prompt"] is not None)
        
        # Store processed data
        self.prompts = processed_dataset["prompt"]
        self.responses = processed_dataset["response"]
        
    def process_data(self, data):
        """Process a single data sample for inference"""
        if self.apply_chat_template:
            if self.prompt_key:
                prompt = self.apply_chat_template(data[self.prompt_key], tokenize=False, add_generation_prompt=True)
                response = self.apply_chat_template(data[self.prompt_key] + data[self.response_key], tokenize=False)[len(prompt):]
            else:
                prompt = ""
                response = self.apply_chat_template(data[self.response_key], tokenize=False)
        else:
            if self.prompt_key:
                prompt = data[self.prompt_key]
                if self.input_template:
                    prompt = self.input_template.format(prompt)
            else:
                prompt = ""
            response = data[self.response_key]
        
        # Check prompt length
        if prompt:
            prompt_token = self.tokenizer(
                prompt,
                max_length=self.max_length,
                padding=False,
                truncation=True,
                return_tensors="pt",
                add_special_tokens=False,
            )
            prompt_ids_len = prompt_token["attention_mask"].int().sum().item()
            
            if prompt_ids_len >= self.max_length - 10:
                prompt = None
        
        return {
            "prompt": prompt,
            "response": response,
        }
    
    def __len__(self):
        return len(self.prompts)
    
    def __getitem__(self, idx):
        return self.prompts[idx], self.responses[idx]
    
    def collate_fn(self, batch):
        """Collate function for inference batching"""
        prompts, responses = zip(*batch)
        
        # Tokenize prompts
        prompt_tokens = self.tokenizer(
            list(prompts),
            max_length=self.max_length,
            padding=True,
            truncation=True,
            return_tensors="pt",
        )
        
        # Tokenize responses
        response_tokens = self.tokenizer(
            list(responses),
            max_length=self.max_length,
            padding=True,
            truncation=True,
            return_tensors="pt",
        )
        
        return (
            prompt_tokens["input_ids"],
            prompt_tokens["attention_mask"],
            response_tokens["input_ids"],
            response_tokens["attention_mask"],
        )