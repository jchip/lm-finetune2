import torch
import logging
import os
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

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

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
    
    # Tokenize each text individually to handle different lengths
    tokenized_texts = []
    for text in texts:
        tokens = tokenizer(
            text,
            truncation=True,
            padding=False,
            max_length=max_length,
            return_tensors=None,
        )
        # For causal LM, labels = input_ids
        tokens['labels'] = tokens['input_ids'].copy()
        tokenized_texts.append(tokens)
    
    # Convert to dataset format
    dataset_dict = {
        'input_ids': [item['input_ids'] for item in tokenized_texts],
        'attention_mask': [item['attention_mask'] for item in tokenized_texts],
        'labels': [item['labels'] for item in tokenized_texts]
    }
    
    return Dataset.from_dict(dataset_dict)

def main():
    # Configuration
    model_name = "microsoft/DialoGPT-small"
    data_path = "data/combined_training.jsonl"  # Use custom training data
    output_dir = "./custom_outputs"
    
    logger.info(f"Loading model: {model_name}")
    
    # Load tokenizer and model
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        device_map="auto" if torch.cuda.is_available() else None,
    )
    
    # Setup LoRA
    logger.info("Setting up LoRA...")
    lora_config = LoraConfig(
        r=16,
        lora_alpha=32,
        target_modules=["c_attn", "c_proj", "c_fc"],
        lora_dropout=0.1,
        bias="none",
        task_type="CAUSAL_LM",
    )
    
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()
    
    # Load and prepare data
    logger.info(f"Loading data from: {data_path}")
    raw_data = load_data(data_path)
    dataset = tokenize_data(raw_data, tokenizer)
    
    logger.info(f"Dataset size: {len(dataset)}")
    
    # Data collator
    data_collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer,
        mlm=False,
        pad_to_multiple_of=8,  # Pad to multiple of 8 for efficiency
    )
    
    # Training arguments
    training_args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=3,  # More epochs for better learning
        per_device_train_batch_size=1,  # Use batch size 1 to avoid padding issues
        gradient_accumulation_steps=4,
        warmup_steps=20,
        logging_steps=5,
        save_steps=100,
        learning_rate=2e-4,
        fp16=torch.cuda.is_available(),
        remove_unused_columns=False,
        dataloader_num_workers=0,
        report_to=[],  # Disable wandb logging
        dataloader_drop_last=False,
    )
    
    # Create trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
        data_collator=data_collator,
    )
    
    # Train
    logger.info("Starting training...")
    trainer.train()
    
    # Save model
    logger.info("Saving LoRA adapter...")
    model.save_pretrained("./custom_lora_adapter")
    tokenizer.save_pretrained("./custom_lora_adapter")
    
    logger.info("Training completed!")

if __name__ == "__main__":
    main()