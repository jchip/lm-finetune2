import torch
import logging
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    BitsAndBytesConfig,
    TrainingArguments
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
import gc

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class DialoGPTModelLoader:
    def __init__(self, config):
        self.config = config
        self.model = None
        self.tokenizer = None
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        
    def load_tokenizer(self):
        """Load DialoGPT tokenizer"""
        logger.info(f"Loading tokenizer: {self.config.model_name}")
        
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.config.model_name,
            trust_remote_code=True,
            padding_side="right"
        )
        
        # Set pad token for DialoGPT
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id
        
        logger.info(f"Tokenizer pad token: {self.tokenizer.pad_token}")
        logger.info(f"Tokenizer vocab size: {len(self.tokenizer)}")
        
        return self.tokenizer
    
    def create_bnb_config(self):
        """Create BitsAndBytes configuration for 4-bit loading"""
        return BitsAndBytesConfig(
            load_in_4bit=self.config.use_4bit,
            bnb_4bit_use_double_quant=self.config.use_nested_quant,
            bnb_4bit_quant_type=self.config.bnb_4bit_quant_type,
            bnb_4bit_compute_dtype=getattr(torch, self.config.bnb_4bit_compute_dtype)
        )
    
    def load_model(self):
        """Load DialoGPT model with quantization"""
        logger.info(f"Loading model: {self.config.model_name}")
        
        # Check GPU memory before loading
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            initial_memory = torch.cuda.memory_allocated(0) / 1e9
            total_memory = torch.cuda.get_device_properties(0).total_memory / 1e9
            logger.info(f"GPU memory before loading: {initial_memory:.2f} GB / {total_memory:.1f} GB")
        
        # Create quantization config
        bnb_config = self.create_bnb_config() if self.config.use_4bit and torch.cuda.is_available() else None
        
        # Load model
        self.model = AutoModelForCausalLM.from_pretrained(
            self.config.model_name,
            quantization_config=bnb_config,
            device_map="auto" if torch.cuda.is_available() else None,
            trust_remote_code=True,
            torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
            use_cache=False
        )
        
        # Check memory after loading
        if torch.cuda.is_available():
            after_memory = torch.cuda.memory_allocated(0) / 1e9
            model_memory = after_memory - initial_memory
            logger.info(f"GPU memory after loading: {after_memory:.2f} GB")
            logger.info(f"Model memory usage: {model_memory:.2f} GB")
        
        # Model configuration
        self.model.config.use_cache = False
        self.model.config.pretraining_tp = 1
        
        # Prepare for k-bit training if using quantization
        if bnb_config:
            self.model = prepare_model_for_kbit_training(self.model)
        
        logger.info("Model loaded successfully")
        return self.model
    
    def setup_lora(self):
        """Setup LoRA for fine-tuning"""
        logger.info("Setting up LoRA configuration")
        
        # Create LoRA config
        peft_config = LoraConfig(
            lora_alpha=self.config.lora_alpha,
            lora_dropout=self.config.lora_dropout,
            r=self.config.lora_r,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=self.config.target_modules,
        )
        
        # Apply LoRA to model
        self.model = get_peft_model(self.model, peft_config)
        
        # Enable trainable parameters
        self.model.enable_input_require_grads()
        
        # Print trainable parameters
        trainable_params = 0
        all_param = 0
        for _, param in self.model.named_parameters():
            all_param += param.numel()
            if param.requires_grad:
                trainable_params += param.numel()
        
        logger.info(f"Trainable params: {trainable_params:,} || All params: {all_param:,} || Trainable%: {100 * trainable_params / all_param:.4f}")
        
        return self.model
    
    def get_training_arguments(self):
        """Get training arguments"""
        return TrainingArguments(
            output_dir=self.config.output_dir,
            num_train_epochs=self.config.num_train_epochs,
            per_device_train_batch_size=self.config.per_device_train_batch_size,
            gradient_accumulation_steps=self.config.gradient_accumulation_steps,
            optim=self.config.optim,
            save_steps=self.config.save_steps,
            logging_steps=self.config.logging_steps,
            learning_rate=self.config.learning_rate,
            weight_decay=0.001,
            fp16=False,
            bf16=torch.cuda.is_available(),
            max_grad_norm=0.3,
            max_steps=self.config.max_steps,
            warmup_ratio=self.config.warmup_ratio,
            group_by_length=self.config.group_by_length,
            lr_scheduler_type=self.config.lr_scheduler_type,
            report_to=None,
            save_strategy="steps",
            gradient_checkpointing=True,
            dataloader_num_workers=0,
            remove_unused_columns=False,
        )
    
    def save_model(self, output_dir=None):
        """Save the fine-tuned model"""
        if output_dir is None:
            output_dir = self.config.lora_output_dir
            
        logger.info(f"Saving model to: {output_dir}")
        self.model.save_pretrained(output_dir)
        self.tokenizer.save_pretrained(output_dir)
        logger.info("Model saved successfully")
    
    def get_model_info(self):
        """Get model information"""
        if self.model is None:
            return "No model loaded"
        
        device = next(self.model.parameters()).device
        dtype = next(self.model.parameters()).dtype
        
        total_params = sum(p.numel() for p in self.model.parameters())
        trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        
        info = {
            "model_name": self.config.model_name,
            "device": str(device),
            "dtype": str(dtype),
            "total_params": total_params,
            "trainable_params": trainable_params,
            "trainable_percent": (trainable_params / total_params) * 100
        }
        
        return info