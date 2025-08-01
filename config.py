import os
from dataclasses import dataclass
from typing import Optional

@dataclass
class TrainingConfig:
    model_name: str = "microsoft/DialoGPT-medium"
    output_dir: str = "./outputs"
    lora_output_dir: str = "./lora_adapters"
    merged_model_dir: str = "./merged_model"
    gguf_output_dir: str = "./gguf_models"
    
    max_seq_length: int = 512
    per_device_train_batch_size: int = 1
    gradient_accumulation_steps: int = 4
    num_train_epochs: int = 3
    learning_rate: float = 2e-4
    warmup_steps: int = 100
    save_steps: int = 500
    logging_steps: int = 50
    
    lora_r: int = 64
    lora_alpha: int = 16
    lora_dropout: float = 0.1
    target_modules: list = None
    
    use_4bit: bool = True
    bnb_4bit_compute_dtype: str = "float16"
    bnb_4bit_quant_type: str = "nf4"
    use_nested_quant: bool = False
    
    quantization_level: str = "Q4_K_M"
    
    def __post_init__(self):
        if self.target_modules is None:
            # Set target modules based on model type
            if "DialoGPT" in self.model_name or "gpt2" in self.model_name.lower():
                self.target_modules = ["c_attn", "c_proj", "c_fc"]
            elif "llama" in self.model_name.lower() or "mistral" in self.model_name.lower():
                self.target_modules = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
            else:
                # Default for most transformer models
                self.target_modules = ["q_proj", "k_proj", "v_proj", "o_proj"]
        
        os.makedirs(self.output_dir, exist_ok=True)
        os.makedirs(self.lora_output_dir, exist_ok=True)
        os.makedirs(self.merged_model_dir, exist_ok=True)
        os.makedirs(self.gguf_output_dir, exist_ok=True)