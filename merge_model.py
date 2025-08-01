import torch
import logging
import os
import argparse
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
from config import TrainingConfig

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class ModelMerger:
    def __init__(self, config=None):
        self.config = config or TrainingConfig()
    
    def merge_lora_adapter(self, base_model_name=None, adapter_path=None, output_path=None):
        """Merge LoRA adapter with base model"""
        if base_model_name is None:
            base_model_name = self.config.model_name
        if adapter_path is None:
            adapter_path = self.config.lora_output_dir
        if output_path is None:
            output_path = self.config.merged_model_dir
        
        logger.info(f"Loading base model: {base_model_name}")
        
        try:
            tokenizer = AutoTokenizer.from_pretrained(
                base_model_name,
                trust_remote_code=True
            )
            
            base_model = AutoModelForCausalLM.from_pretrained(
                base_model_name,
                torch_dtype=torch.float16,
                device_map="auto" if torch.cuda.is_available() else None,
                trust_remote_code=True
            )
            
            logger.info(f"Loading LoRA adapter from: {adapter_path}")
            
            if not os.path.exists(adapter_path):
                raise FileNotFoundError(f"LoRA adapter not found at: {adapter_path}")
            
            model_with_adapter = PeftModel.from_pretrained(
                base_model, 
                adapter_path,
                torch_dtype=torch.float16
            )
            
            logger.info("Merging LoRA adapter with base model...")
            merged_model = model_with_adapter.merge_and_unload()
            
            logger.info(f"Saving merged model to: {output_path}")
            os.makedirs(output_path, exist_ok=True)
            
            merged_model.save_pretrained(
                output_path,
                safe_serialization=True,
                max_shard_size="2GB"
            )
            
            tokenizer.save_pretrained(output_path)
            
            logger.info("Model merged and saved successfully!")
            
            model_size = sum(p.numel() for p in merged_model.parameters())
            logger.info(f"Merged model size: {model_size:,} parameters")
            
            return merged_model, tokenizer
            
        except Exception as e:
            logger.error(f"Error during model merging: {e}")
            raise
    
    def validate_merged_model(self, model_path=None):
        """Validate that the merged model can be loaded and used"""
        if model_path is None:
            model_path = self.config.merged_model_dir
        
        logger.info(f"Validating merged model at: {model_path}")
        
        try:
            tokenizer = AutoTokenizer.from_pretrained(model_path)
            model = AutoModelForCausalLM.from_pretrained(
                model_path,
                torch_dtype=torch.float16,
                device_map="auto" if torch.cuda.is_available() else None
            )
            
            test_input = "Hello, how are you?"
            inputs = tokenizer(test_input, return_tensors="pt")
            
            if torch.cuda.is_available():
                inputs = {k: v.cuda() for k, v in inputs.items()}
            
            with torch.no_grad():
                outputs = model.generate(
                    **inputs,
                    max_length=50,
                    do_sample=True,
                    temperature=0.7,
                    pad_token_id=tokenizer.eos_token_id
                )
            
            response = tokenizer.decode(outputs[0], skip_special_tokens=True)
            logger.info(f"Test generation successful: {response}")
            
            return True
            
        except Exception as e:
            logger.error(f"Model validation failed: {e}")
            return False

def main():
    """Main function for merging models"""
    parser = argparse.ArgumentParser(description="Merge LoRA adapter with base model")
    parser.add_argument("--base_model", type=str, default="microsoft/DialoGPT-medium",
                       help="Base model name")
    parser.add_argument("--adapter_path", type=str, default="./lora_adapters",
                       help="Path to LoRA adapter")
    parser.add_argument("--output_path", type=str, default="./merged_model",
                       help="Output path for merged model")
    parser.add_argument("--validate", action="store_true",
                       help="Validate merged model after creation")
    
    args = parser.parse_args()
    
    config = TrainingConfig()
    config.model_name = args.base_model
    config.lora_output_dir = args.adapter_path
    config.merged_model_dir = args.output_path
    
    merger = ModelMerger(config)
    
    try:
        merged_model, tokenizer = merger.merge_lora_adapter()
        
        if args.validate:
            if merger.validate_merged_model():
                logger.info("Merged model validation passed!")
            else:
                logger.error("Merged model validation failed!")
                return 1
        
        logger.info("Model merging completed successfully!")
        return 0
        
    except Exception as e:
        logger.error(f"Model merging failed: {e}")
        return 1

if __name__ == "__main__":
    exit(main())