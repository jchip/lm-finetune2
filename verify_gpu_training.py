import torch
import logging
import os
import time
from transformers import (
    AutoTokenizer, 
    AutoModelForCausalLM, 
    TrainingArguments, 
    Trainer,
    DataCollatorForLanguageModeling
)
from peft import LoraConfig, get_peft_model
from datasets import Dataset
import json
import psutil
import threading

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class GPUMonitor:
    """Monitor GPU usage during training"""
    def __init__(self):
        self.monitoring = False
        self.gpu_usage_history = []
        self.memory_usage_history = []
        
    def start_monitoring(self):
        """Start monitoring GPU usage in a separate thread"""
        self.monitoring = True
        self.monitor_thread = threading.Thread(target=self._monitor_loop)
        self.monitor_thread.daemon = True
        self.monitor_thread.start()
        
    def stop_monitoring(self):
        """Stop monitoring"""
        self.monitoring = False
        if hasattr(self, 'monitor_thread'):
            self.monitor_thread.join(timeout=1)
    
    def _monitor_loop(self):
        """Monitor loop running in separate thread"""
        while self.monitoring:
            if torch.cuda.is_available():
                # GPU utilization (approximate)
                allocated = torch.cuda.memory_allocated(0) / 1e9
                reserved = torch.cuda.memory_reserved(0) / 1e9
                total = torch.cuda.get_device_properties(0).total_memory / 1e9
                
                self.memory_usage_history.append({
                    'time': time.time(),
                    'allocated': allocated,
                    'reserved': reserved,
                    'total': total,
                    'utilization_percent': (allocated / total) * 100
                })
            
            time.sleep(0.5)  # Sample every 0.5 seconds
    
    def get_stats(self):
        """Get monitoring statistics"""
        if not self.memory_usage_history:
            return None
            
        max_allocated = max(entry['allocated'] for entry in self.memory_usage_history)
        avg_allocated = sum(entry['allocated'] for entry in self.memory_usage_history) / len(self.memory_usage_history)
        max_utilization = max(entry['utilization_percent'] for entry in self.memory_usage_history)
        avg_utilization = sum(entry['utilization_percent'] for entry in self.memory_usage_history) / len(self.memory_usage_history)
        
        return {
            'max_allocated_gb': max_allocated,
            'avg_allocated_gb': avg_allocated,
            'max_utilization_percent': max_utilization,
            'avg_utilization_percent': avg_utilization,
            'total_samples': len(self.memory_usage_history)
        }

def load_data(file_path):
    """Load JSONL data"""
    data = []
    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip():
                data.append(json.loads(line))
    return data

def tokenize_data(data, tokenizer, max_length=512):
    """Tokenize the data"""
    texts = [item['text'] for item in data]
    
    # Tokenize each text individually
    tokenized_texts = []
    for text in texts:
        tokens = tokenizer(
            text,
            truncation=True,
            padding=False,
            max_length=max_length,
            return_tensors=None,
        )
        tokens['labels'] = tokens['input_ids'].copy()
        tokenized_texts.append(tokens)
    
    # Convert to dataset format
    dataset_dict = {
        'input_ids': [item['input_ids'] for item in tokenized_texts],
        'attention_mask': [item['attention_mask'] for item in tokenized_texts],
        'labels': [item['labels'] for item in tokenized_texts]
    }
    
    return Dataset.from_dict(dataset_dict)

def verify_gpu_training():
    """Verify that training uses GPU and monitor usage"""
    print("="*80)
    print("GPU TRAINING VERIFICATION")
    print("="*80)
    
    # Check initial GPU state
    if not torch.cuda.is_available():
        print("ERROR: CUDA not available - cannot verify GPU training")
        return
    
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"Total GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    
    # Clear GPU memory
    torch.cuda.empty_cache()
    initial_memory = torch.cuda.memory_allocated(0) / 1e9
    print(f"Initial GPU memory usage: {initial_memory:.2f} GB")
    
    # Configuration
    model_name = "microsoft/DialoGPT-small"
    data_path = "data/combined_training.jsonl"
    output_dir = "./gpu_test_outputs"
    
    print(f"\nLoading model: {model_name}")
    
    # Load tokenizer and model
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    # Load model explicitly on GPU
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.float16,  # Use FP16 for efficiency
        device_map="auto",  # Automatically place on GPU
    )
    
    # Verify model is on GPU
    model_device = next(model.parameters()).device
    print(f"Model loaded on device: {model_device}")
    
    after_model_memory = torch.cuda.memory_allocated(0) / 1e9
    model_memory = after_model_memory - initial_memory
    print(f"Model memory usage: {model_memory:.2f} GB")
    
    # Setup LoRA
    print("\nSetting up LoRA...")
    lora_config = LoraConfig(
        r=16,
        lora_alpha=32,
        target_modules=["c_attn", "c_proj", "c_fc"],
        lora_dropout=0.1,
        bias="none",
        task_type="CAUSAL_LM",
    )
    
    model = get_peft_model(model, lora_config)
    
    # Print trainable parameters
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Trainable parameters: {trainable_params:,} ({trainable_params/total_params*100:.2f}% of total)")
    
    # Load and prepare data
    print(f"\nLoading training data: {data_path}")
    raw_data = load_data(data_path)
    dataset = tokenize_data(raw_data, tokenizer)
    print(f"Dataset size: {len(dataset)}")
    
    # Data collator
    data_collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer,
        mlm=False,
    )
    
    # Training arguments optimized for GPU monitoring
    training_args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=2,  # Shorter for testing
        per_device_train_batch_size=1,
        gradient_accumulation_steps=2,
        warmup_steps=5,
        logging_steps=1,  # Log every step
        save_steps=100,
        learning_rate=2e-4,
        fp16=True,  # Enable FP16 for GPU efficiency
        remove_unused_columns=False,
        dataloader_num_workers=0,
        report_to=[],
        dataloader_drop_last=False,
    )
    
    # Create trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
        data_collator=data_collator,
    )
    
    # Start GPU monitoring
    print(f"\nStarting GPU monitoring...")
    monitor = GPUMonitor()
    monitor.start_monitoring()
    
    # Check GPU memory before training
    before_training_memory = torch.cuda.memory_allocated(0) / 1e9
    print(f"GPU memory before training: {before_training_memory:.2f} GB")
    
    # Start training with timing
    print(f"\n" + "="*50)
    print("STARTING TRAINING - MONITORING GPU USAGE")
    print("="*50)
    
    training_start_time = time.time()
    
    try:
        # Train the model
        trainer.train()
        training_success = True
    except Exception as e:
        print(f"Training failed: {e}")
        training_success = False
    
    training_end_time = time.time()
    training_duration = training_end_time - training_start_time
    
    # Stop monitoring
    monitor.stop_monitoring()
    
    # Get monitoring stats
    stats = monitor.get_stats()
    
    print(f"\n" + "="*50)
    print("TRAINING COMPLETED - GPU USAGE ANALYSIS")
    print("="*50)
    
    if training_success:
        print("+ Training completed successfully!")
    else:
        print("- Training failed!")
    
    print(f"Training duration: {training_duration:.2f} seconds")
    
    # GPU memory after training
    after_training_memory = torch.cuda.memory_allocated(0) / 1e9
    training_memory_usage = after_training_memory - before_training_memory
    
    print(f"\nGPU Memory Analysis:")
    print(f"  Before training: {before_training_memory:.2f} GB")
    print(f"  After training: {after_training_memory:.2f} GB")
    print(f"  Training memory usage: {training_memory_usage:.2f} GB")
    
    if stats:
        print(f"\nGPU Usage Statistics (during training):")
        print(f"  Max allocated: {stats['max_allocated_gb']:.2f} GB")
        print(f"  Avg allocated: {stats['avg_allocated_gb']:.2f} GB")
        print(f"  Max utilization: {stats['max_utilization_percent']:.1f}%")
        print(f"  Avg utilization: {stats['avg_utilization_percent']:.1f}%")
        print(f"  Monitoring samples: {stats['total_samples']}")
    
    # Verify tensors are on GPU
    print(f"\nDevice Verification:")
    sample_param = next(model.parameters())
    print(f"  Model parameters device: {sample_param.device}")
    print(f"  Model parameters dtype: {sample_param.dtype}")
    
    # Test with a sample input
    test_input = "Test input for GPU verification"
    inputs = tokenizer(test_input, return_tensors="pt")
    
    # Move inputs to GPU
    inputs = {k: v.cuda() for k, v in inputs.items()}
    print(f"  Sample input device: {inputs['input_ids'].device}")
    
    # Forward pass
    with torch.no_grad():
        outputs = model(**inputs)
    
    print(f"  Sample output device: {outputs.logits.device}")
    
    # Final GPU memory check
    final_memory = torch.cuda.memory_allocated(0) / 1e9
    print(f"\nFinal GPU memory: {final_memory:.2f} GB")
    
    # Clean up
    del model, trainer
    torch.cuda.empty_cache()
    cleanup_memory = torch.cuda.memory_allocated(0) / 1e9
    print(f"After cleanup: {cleanup_memory:.2f} GB")
    
    # Summary
    print(f"\n" + "="*50)
    print("GPU TRAINING VERIFICATION SUMMARY")
    print("="*50)
    
    if torch.cuda.is_available():
        print("+ CUDA is available and working")
    
    if model_device.type == 'cuda':
        print("+ Model was loaded on GPU")
    else:
        print("- Model was NOT loaded on GPU")
    
    if training_success:
        print("+ Training completed successfully on GPU")
    else:
        print("- Training failed")
    
    if stats and stats['max_utilization_percent'] > 5:
        print(f"+ GPU was actively used during training (max {stats['max_utilization_percent']:.1f}% utilization)")
    else:
        print("- GPU utilization was low or not detected")
    
    print(f"\nYour RTX 4090 Laptop GPU has {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB memory")
    print(f"Peak training usage: {stats['max_allocated_gb']:.2f} GB ({stats['max_utilization_percent']:.1f}% of total)")

if __name__ == "__main__":
    verify_gpu_training()