import os
os.environ['WANDB_DISABLED'] = 'true'

import torch
import logging
import json
import time
from transformers import TrainingArguments, Trainer
from datasets import Dataset
from transformers import DataCollatorForLanguageModeling
from dialogpt_config import DialoGPTConfig
from dialogpt_model_loader import DialoGPTModelLoader
import threading
from datetime import datetime

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class GPUMonitor:
    """Monitor GPU usage during training"""
    def __init__(self):
        self.monitoring = False
        self.gpu_stats = []
        
    def start_monitoring(self):
        """Start GPU monitoring in background thread"""
        self.monitoring = True
        self.monitor_thread = threading.Thread(target=self._monitor_loop)
        self.monitor_thread.daemon = True
        self.monitor_thread.start()
        
    def stop_monitoring(self):
        """Stop GPU monitoring"""
        self.monitoring = False
        if hasattr(self, 'monitor_thread'):
            self.monitor_thread.join(timeout=1)
    
    def _monitor_loop(self):
        """Monitor loop"""
        while self.monitoring:
            if torch.cuda.is_available():
                allocated = torch.cuda.memory_allocated(0) / 1e9
                reserved = torch.cuda.memory_reserved(0) / 1e9
                total = torch.cuda.get_device_properties(0).total_memory / 1e9
                
                self.gpu_stats.append({
                    'timestamp': time.time(),
                    'allocated_gb': allocated,
                    'reserved_gb': reserved,
                    'total_gb': total,
                    'utilization_percent': (allocated / total) * 100
                })
            
            time.sleep(1.0)  # Sample every second
    
    def get_stats(self):
        """Get monitoring statistics"""
        if not self.gpu_stats:
            return None
            
        max_allocated = max(stat['allocated_gb'] for stat in self.gpu_stats)
        avg_allocated = sum(stat['allocated_gb'] for stat in self.gpu_stats) / len(self.gpu_stats)
        max_utilization = max(stat['utilization_percent'] for stat in self.gpu_stats)
        avg_utilization = sum(stat['utilization_percent'] for stat in self.gpu_stats) / len(self.gpu_stats)
        
        return {
            'max_allocated_gb': max_allocated,
            'avg_allocated_gb': avg_allocated,
            'max_utilization_percent': max_utilization,
            'avg_utilization_percent': avg_utilization,
            'total_samples': len(self.gpu_stats),
            'duration_seconds': self.gpu_stats[-1]['timestamp'] - self.gpu_stats[0]['timestamp'] if len(self.gpu_stats) > 1 else 0
        }

class FineTuner:
    def __init__(self, config=None):
        self.config = config or DialoGPTConfig()
        self.model_loader = DialoGPTModelLoader(self.config)
        self.model = None
        self.tokenizer = None
        self.trainer = None
        self.monitor = GPUMonitor()
        
    def load_data(self, data_file):
        """Load training data from JSONL file"""
        logger.info(f"Loading training data from: {data_file}")
        
        data = []
        with open(data_file, 'r', encoding='utf-8') as f:
            for line in f:
                if line.strip():
                    data.append(json.loads(line))
        
        logger.info(f"Loaded {len(data)} training samples")
        return data
    
    def prepare_dataset(self, data):
        """Prepare dataset for training"""
        logger.info("Preparing dataset for training...")
        
        # Extract text samples
        texts = [item['text'] for item in data]
        
        # Tokenize all texts
        tokenized_data = []
        for text in texts:
            tokens = self.tokenizer(
                text,
                truncation=True,
                padding=False,
                max_length=self.config.model_max_length,
                return_tensors=None
            )
            
            # For causal LM, labels = input_ids
            tokens['labels'] = tokens['input_ids'].copy()
            tokenized_data.append(tokens)
        
        # Create dataset
        dataset_dict = {
            'input_ids': [item['input_ids'] for item in tokenized_data],
            'attention_mask': [item['attention_mask'] for item in tokenized_data],
            'labels': [item['labels'] for item in tokenized_data]
        }
        
        dataset = Dataset.from_dict(dataset_dict)
        logger.info(f"Dataset prepared with {len(dataset)} samples")
        
        return dataset
    
    def setup_training(self, data_file):
        """Setup everything for training"""
        logger.info("Setting up training pipeline...")
        
        # Load tokenizer and model
        self.tokenizer = self.model_loader.load_tokenizer()
        self.model = self.model_loader.load_model()
        self.model = self.model_loader.setup_lora()
        
        # Load and prepare data
        raw_data = self.load_data(data_file)
        dataset = self.prepare_dataset(raw_data)
        
        # Data collator
        data_collator = DataCollatorForLanguageModeling(
            tokenizer=self.tokenizer,
            mlm=False
        )
        
        # Training arguments
        training_args = self.model_loader.get_training_arguments()
        
        # Create trainer
        self.trainer = Trainer(
            model=self.model,
            args=training_args,
            train_dataset=dataset,
            data_collator=data_collator,
            tokenizer=self.tokenizer
        )
        
        logger.info("Training setup completed")
        return dataset
    
    def train(self, data_file="dialogpt_data/dialogpt_training_data.jsonl"):
        """Execute the training process"""
        logger.info("="*80)
        logger.info("STARTING DIALOGPT FINE-TUNING")
        logger.info("="*80)
        
        # Setup training
        dataset = self.setup_training(data_file)
        
        # Get initial GPU state
        if torch.cuda.is_available():
            initial_memory = torch.cuda.memory_allocated(0) / 1e9
            total_memory = torch.cuda.get_device_properties(0).total_memory / 1e9
            logger.info(f"GPU: {torch.cuda.get_device_name(0)}")
            logger.info(f"Initial GPU memory: {initial_memory:.2f} GB / {total_memory:.1f} GB")
        
        # Model info
        model_info = self.model_loader.get_model_info()
        logger.info(f"Trainable parameters: {model_info['trainable_params']:,} ({model_info['trainable_percent']:.4f}%)")
        logger.info(f"Total parameters: {model_info['total_params']:,}")
        
        # Start GPU monitoring
        logger.info("Starting GPU monitoring...")
        self.monitor.start_monitoring()
        
        # Training
        logger.info(f"Training on {len(dataset)} samples for {self.config.num_train_epochs} epochs")
        logger.info("Starting training...")
        
        training_start_time = time.time()
        
        try:
            # Train the model
            train_result = self.trainer.train()
            training_success = True
            
            logger.info("Training completed successfully!")
            
        except Exception as e:
            logger.error(f"Training failed: {e}")
            training_success = False
            train_result = None
        
        training_end_time = time.time()
        training_duration = training_end_time - training_start_time
        
        # Stop monitoring
        self.monitor.stop_monitoring()
        
        # Get final GPU state
        if torch.cuda.is_available():
            final_memory = torch.cuda.memory_allocated(0) / 1e9
            logger.info(f"Final GPU memory: {final_memory:.2f} GB")
        
        # Collect results
        results = {
            "timestamp": datetime.now().isoformat(),
            "model_name": self.config.model_name,
            "training_success": training_success,
            "training_duration_seconds": training_duration,
            "training_duration_minutes": training_duration / 60,
            "dataset_size": len(dataset),
            "epochs": self.config.num_train_epochs,
            "batch_size": self.config.per_device_train_batch_size,
            "learning_rate": self.config.learning_rate,
            "model_info": model_info
        }
        
        if train_result:
            results["train_loss"] = train_result.training_loss
            results["train_runtime"] = train_result.metrics.get('train_runtime', 0)
            results["train_samples_per_second"] = train_result.metrics.get('train_samples_per_second', 0)
            results["train_steps_per_second"] = train_result.metrics.get('train_steps_per_second', 0)
        
        # GPU monitoring results
        gpu_stats = self.monitor.get_stats()
        if gpu_stats:
            results["gpu_monitoring"] = gpu_stats
        
        # Save model if training was successful
        if training_success:
            logger.info("Saving trained model...")
            self.model_loader.save_model()
            results["model_saved"] = True
            results["model_path"] = self.config.lora_output_dir
        else:
            results["model_saved"] = False
        
        # Save training results
        os.makedirs("dialogpt_logs", exist_ok=True)
        results_file = f"dialogpt_logs/training_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        with open(results_file, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2)
        
        logger.info(f"Training results saved to: {results_file}")
        
        # Print summary
        self.print_training_summary(results)
        
        return results
    
    def print_training_summary(self, results):
        """Print training summary"""
        logger.info("="*80)
        logger.info("DIALOGPT FINE-TUNING SUMMARY")
        logger.info("="*80)
        
        if results["training_success"]:
            logger.info("+ Training completed successfully")
        else:
            logger.info("- Training failed")
        
        logger.info(f"Duration: {results['training_duration_minutes']:.1f} minutes")
        logger.info(f"Dataset: {results['dataset_size']} samples")
        logger.info(f"Epochs: {results['epochs']}")
        
        if "train_loss" in results:
            logger.info(f"Final loss: {results['train_loss']:.4f}")
            logger.info(f"Training speed: {results.get('train_samples_per_second', 0):.2f} samples/sec")
        
        model_info = results['model_info']
        logger.info(f"Trainable params: {model_info['trainable_params']:,} ({model_info['trainable_percent']:.4f}%)")
        
        if "gpu_monitoring" in results:
            gpu_stats = results["gpu_monitoring"]
            logger.info(f"GPU peak usage: {gpu_stats['max_allocated_gb']:.2f} GB ({gpu_stats['max_utilization_percent']:.1f}%)")
            logger.info(f"GPU avg usage: {gpu_stats['avg_allocated_gb']:.2f} GB ({gpu_stats['avg_utilization_percent']:.1f}%)")
        
        if results["model_saved"]:
            logger.info(f"+ Model saved to: {results['model_path']}")
        
        logger.info("="*80)
    
    def cleanup(self):
        """Clean up resources"""
        if self.model:
            del self.model
            self.model = None
        
        if self.trainer:
            del self.trainer
            self.trainer = None
        
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

def main():
    """Main function"""
    import argparse
    
    parser = argparse.ArgumentParser(description="Fine-tune DialoGPT model")
    parser.add_argument("--data_path", type=str, default="dialogpt_data/dialogpt_training_data.jsonl",
                       help="Path to training data JSONL file")
    parser.add_argument("--epochs", type=int, default=3,
                       help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=1,
                       help="Training batch size per device")
    parser.add_argument("--learning_rate", type=float, default=2e-4,
                       help="Learning rate")
    
    args = parser.parse_args()
    
    # Create config
    config = DialoGPTConfig()
    config.num_train_epochs = args.epochs
    config.per_device_train_batch_size = args.batch_size
    config.learning_rate = args.learning_rate
    
    # Create and run fine-tuner
    finetuner = FineTuner(config)
    
    try:
        results = finetuner.train(args.data_path)
        return 0 if results["training_success"] else 1
    
    except Exception as e:
        logger.error(f"Pipeline failed with error: {e}")
        return 1
    
    finally:
        finetuner.cleanup()

if __name__ == "__main__":
    exit(main())