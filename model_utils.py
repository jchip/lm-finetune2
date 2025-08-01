import torch
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    BitsAndBytesConfig,
    TrainingArguments
)
from peft import LoraConfig, get_peft_model, PeftModel
import os
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class ModelManager:
    def __init__(self, config):
        self.config = config
        self.model = None
        self.tokenizer = None
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        logger.info(f"Using device: {self.device}")
    
    def load_model_and_tokenizer(self, model_name=None):
        """Load base model and tokenizer with optional quantization"""
        if model_name is None:
            model_name = self.config.model_name
        
        logger.info(f"Loading model: {model_name}")
        
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name,
            trust_remote_code=True,
            padding_side="right"
        )
        
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        
        if self.config.use_4bit and torch.cuda.is_available():
            quantization_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=getattr(torch, self.config.bnb_4bit_compute_dtype),
                bnb_4bit_quant_type=self.config.bnb_4bit_quant_type,
                bnb_4bit_use_double_quant=self.config.use_nested_quant,
            )
            
            self.model = AutoModelForCausalLM.from_pretrained(
                model_name,
                quantization_config=quantization_config,
                device_map="auto",
                trust_remote_code=True,
            )
        else:
            self.model = AutoModelForCausalLM.from_pretrained(
                model_name,
                torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
                device_map="auto" if torch.cuda.is_available() else None,
                trust_remote_code=True,
            )
        
        self.model.config.use_cache = False
        self.model.config.pretraining_tp = 1
        
        logger.info("Model and tokenizer loaded successfully")
        return self.model, self.tokenizer
    
    def setup_lora(self):
        """Setup LoRA configuration and apply to model"""
        logger.info("Setting up LoRA configuration")
        
        peft_config = LoraConfig(
            lora_alpha=self.config.lora_alpha,
            lora_dropout=self.config.lora_dropout,
            r=self.config.lora_r,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=self.config.target_modules,
        )
        
        self.model = get_peft_model(self.model, peft_config)
        self.model.print_trainable_parameters()
        
        logger.info("LoRA configuration applied successfully")
        return self.model
    
    def save_lora_adapter(self, output_dir=None):
        """Save LoRA adapter"""
        if output_dir is None:
            output_dir = self.config.lora_output_dir
        
        logger.info(f"Saving LoRA adapter to: {output_dir}")
        self.model.save_pretrained(output_dir)
        self.tokenizer.save_pretrained(output_dir)
        logger.info("LoRA adapter saved successfully")
    
    def merge_and_save_model(self, adapter_path=None, output_dir=None):
        """Merge LoRA adapter with base model and save"""
        if adapter_path is None:
            adapter_path = self.config.lora_output_dir
        if output_dir is None:
            output_dir = self.config.merged_model_dir
        
        logger.info("Loading base model for merging...")
        base_model = AutoModelForCausalLM.from_pretrained(
            self.config.model_name,
            torch_dtype=torch.float16,
            device_map="auto" if torch.cuda.is_available() else None,
        )
        
        logger.info(f"Loading LoRA adapter from: {adapter_path}")
        model_with_adapter = PeftModel.from_pretrained(base_model, adapter_path)
        
        logger.info("Merging LoRA adapter with base model...")
        merged_model = model_with_adapter.merge_and_unload()
        
        logger.info(f"Saving merged model to: {output_dir}")
        merged_model.save_pretrained(output_dir, safe_serialization=True)
        self.tokenizer.save_pretrained(output_dir)
        
        logger.info("Model merged and saved successfully")
        return merged_model
    
    def get_training_arguments(self):
        """Get training arguments for the trainer"""
        return TrainingArguments(
            output_dir=self.config.output_dir,
            num_train_epochs=self.config.num_train_epochs,
            per_device_train_batch_size=self.config.per_device_train_batch_size,
            gradient_accumulation_steps=self.config.gradient_accumulation_steps,
            optim="paged_adamw_32bit",
            save_steps=self.config.save_steps,
            logging_steps=self.config.logging_steps,
            learning_rate=self.config.learning_rate,
            weight_decay=0.001,
            fp16=torch.cuda.is_available(),
            bf16=False,
            max_grad_norm=0.3,
            max_steps=-1,
            warmup_steps=self.config.warmup_steps,
            group_by_length=True,
            lr_scheduler_type="constant",
            report_to=None,
            save_strategy="steps",
            gradient_checkpointing=True,
            dataloader_num_workers=0,
        )