from dataclasses import dataclass
from typing import Optional
import os

@dataclass
class DialoGPTConfig:
    # Model configuration
    model_name: str = "microsoft/DialoGPT-medium"
    model_max_length: int = 2048
    
    # Output directories
    output_dir: str = "./dialogpt_outputs"
    lora_output_dir: str = "./dialogpt_lora_adapter"
    merged_model_dir: str = "./dialogpt_merged_model"
    
    # Training parameters
    num_train_epochs: int = 3
    per_device_train_batch_size: int = 1
    gradient_accumulation_steps: int = 8
    learning_rate: float = 2e-4
    warmup_steps: int = 100
    save_steps: int = 500
    logging_steps: int = 10
    max_steps: int = -1
    
    # LoRA configuration
    lora_r: int = 64
    lora_alpha: int = 16
    lora_dropout: float = 0.1
    target_modules: list = None
    
    # Quantization settings
    use_4bit: bool = True
    bnb_4bit_compute_dtype: str = "bfloat16"
    bnb_4bit_quant_type: str = "nf4"
    use_nested_quant: bool = True
    
    # Training optimization
    optim: str = "paged_adamw_32bit"
    lr_scheduler_type: str = "cosine"
    warmup_ratio: float = 0.03
    group_by_length: bool = True
    
    def __post_init__(self):
        # DialoGPT-specific target modules
        if self.target_modules is None:
            self.target_modules = [
                "c_attn",
                "c_proj", 
                "c_fc",
            ]
        
        # Create directories
        os.makedirs(self.output_dir, exist_ok=True)
        os.makedirs(self.lora_output_dir, exist_ok=True)
        os.makedirs(self.merged_model_dir, exist_ok=True)
        os.makedirs("dialogpt_logs", exist_ok=True)
        os.makedirs("dialogpt_data", exist_ok=True)