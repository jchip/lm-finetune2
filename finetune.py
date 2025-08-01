import torch
import logging
import os
from trl import SFTTrainer
from transformers import TrainingArguments
from model_utils import ModelManager
from data_utils import DataProcessor
from config import TrainingConfig

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class FineTuner:
    def __init__(self, config=None):
        self.config = config or TrainingConfig()
        self.model_manager = ModelManager(self.config)
        self.data_processor = None
        self.trainer = None
    
    def setup(self, model_name=None):
        """Setup model, tokenizer, and data processor"""
        logger.info("Setting up fine-tuning environment...")
        
        if model_name:
            self.config.model_name = model_name
        
        model, tokenizer = self.model_manager.load_model_and_tokenizer()
        
        model = self.model_manager.setup_lora()
        
        self.data_processor = DataProcessor(tokenizer, self.config)
        
        logger.info("Fine-tuning setup completed")
        return model, tokenizer
    
    def train(self, data_path, model_name=None):
        """Execute the fine-tuning process"""
        logger.info(f"Starting fine-tuning with data: {data_path}")
        
        if not os.path.exists(data_path):
            logger.error(f"Training data file not found: {data_path}")
            raise FileNotFoundError(f"Training data file not found: {data_path}")
        
        model, tokenizer = self.setup(model_name)
        
        if not self.data_processor.validate_data_format(data_path):
            logger.error("Data validation failed. Please check your training data format.")
            raise ValueError("Invalid data format")
        
        dataset = self.data_processor.prepare_dataset(data_path)
        data_collator = self.data_processor.create_data_collator()
        
        training_args = self.model_manager.get_training_arguments()
        
        logger.info("Creating SFT trainer...")
        try:
            # Try newer TRL API first
            self.trainer = SFTTrainer(
                model=model,
                train_dataset=dataset,
                tokenizer=tokenizer,
                args=training_args,
                data_collator=data_collator,
            )
        except TypeError:
            # Fallback to older API
            self.trainer = SFTTrainer(
                model=model,
                train_dataset=dataset,
                peft_config=None,
                dataset_text_field="text",
                max_seq_length=self.config.max_seq_length,
                tokenizer=tokenizer,
                args=training_args,
                packing=False,
                data_collator=data_collator,
            )
        
        if torch.cuda.is_available():
            logger.info(f"Training on GPU: {torch.cuda.get_device_name(0)}")
        else:
            logger.info("Training on CPU (this will be slow)")
        
        logger.info("Starting training...")
        try:
            self.trainer.train()
            logger.info("Training completed successfully!")
        except Exception as e:
            logger.error(f"Training failed: {e}")
            raise
        
        self.model_manager.save_lora_adapter()
        logger.info("LoRA adapter saved")
        
        return self.trainer
    
    def merge_and_save_model(self):
        """Merge LoRA adapter with base model and save"""
        logger.info("Merging LoRA adapter with base model...")
        merged_model = self.model_manager.merge_and_save_model()
        logger.info("Model merged and saved successfully")
        return merged_model
    
    def get_model_info(self):
        """Get information about the current model"""
        if self.model_manager.model is None:
            return "No model loaded"
        
        info = {
            "model_name": self.config.model_name,
            "device": self.model_manager.device,
            "model_size": sum(p.numel() for p in self.model_manager.model.parameters()),
            "trainable_params": sum(p.numel() for p in self.model_manager.model.parameters() if p.requires_grad),
        }
        
        return info

def main():
    """Main function for testing"""
    import argparse
    
    parser = argparse.ArgumentParser(description="Fine-tune LLM with QLoRA")
    parser.add_argument("--model_name", type=str, default="microsoft/DialoGPT-medium",
                       help="Model name from Hugging Face")
    parser.add_argument("--data_path", type=str, required=True,
                       help="Path to training data JSONL file")
    parser.add_argument("--output_dir", type=str, default="./outputs",
                       help="Output directory for training artifacts")
    parser.add_argument("--epochs", type=int, default=3,
                       help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=1,
                       help="Training batch size per device")
    parser.add_argument("--learning_rate", type=float, default=2e-4,
                       help="Learning rate")
    
    args = parser.parse_args()
    
    config = TrainingConfig()
    config.model_name = args.model_name
    config.output_dir = args.output_dir
    config.num_train_epochs = args.epochs
    config.per_device_train_batch_size = args.batch_size
    config.learning_rate = args.learning_rate
    
    finetuner = FineTuner(config)
    
    try:
        finetuner.train(args.data_path)
        logger.info("Fine-tuning completed successfully!")
        
        info = finetuner.get_model_info()
        logger.info(f"Model info: {info}")
        
    except Exception as e:
        logger.error(f"Fine-tuning failed: {e}")
        raise

if __name__ == "__main__":
    main()