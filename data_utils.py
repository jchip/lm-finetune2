import json
import logging
from datasets import Dataset
from torch.utils.data import DataLoader
import torch

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class DataProcessor:
    def __init__(self, tokenizer, config):
        self.tokenizer = tokenizer
        self.config = config
    
    def load_jsonl_data(self, file_path):
        """Load data from JSONL file"""
        logger.info(f"Loading data from: {file_path}")
        data = []
        
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                for line_num, line in enumerate(f, 1):
                    try:
                        line = line.strip()
                        if line:
                            if line.startswith('{') and line.endswith('}'):
                                item = json.loads(line)
                            else:
                                item = eval(line)
                            
                            if 'text' not in item:
                                logger.warning(f"Line {line_num}: Missing 'text' field, skipping")
                                continue
                            
                            data.append(item)
                    except (json.JSONDecodeError, SyntaxError) as e:
                        logger.warning(f"Line {line_num}: Error parsing JSON - {e}")
                        continue
        
        except FileNotFoundError:
            logger.error(f"File not found: {file_path}")
            raise
        except Exception as e:
            logger.error(f"Error reading file: {e}")
            raise
        
        logger.info(f"Loaded {len(data)} samples from {file_path}")
        return data
    
    def tokenize_function(self, examples):
        """Tokenize the texts"""
        texts = examples["text"]
        
        model_inputs = self.tokenizer(
            texts,
            truncation=True,
            padding=False,
            max_length=self.config.max_seq_length,
            return_tensors=None,
        )
        
        model_inputs["labels"] = model_inputs["input_ids"].copy()
        return model_inputs
    
    def prepare_dataset(self, data_path):
        """Prepare dataset for training"""
        logger.info("Preparing dataset for training...")
        
        raw_data = self.load_jsonl_data(data_path)
        
        dataset = Dataset.from_list(raw_data)
        logger.info(f"Created dataset with {len(dataset)} samples")
        
        tokenized_dataset = dataset.map(
            self.tokenize_function,
            batched=True,
            remove_columns=dataset.column_names,
            desc="Tokenizing data",
        )
        
        logger.info("Dataset preparation completed")
        return tokenized_dataset
    
    def create_data_collator(self):
        """Create data collator for training"""
        from transformers import DataCollatorForLanguageModeling
        
        return DataCollatorForLanguageModeling(
            tokenizer=self.tokenizer,
            mlm=False,
        )
    
    def validate_data_format(self, file_path, max_samples=10):
        """Validate the format of training data"""
        logger.info(f"Validating data format in: {file_path}")
        
        try:
            data = self.load_jsonl_data(file_path)
            
            if not data:
                logger.error("No valid data found in file")
                return False
            
            sample_count = min(len(data), max_samples)
            logger.info(f"Showing first {sample_count} samples:")
            
            for i, item in enumerate(data[:sample_count]):
                logger.info(f"Sample {i+1}: {item['text'][:100]}...")
            
            required_tokens = ["<s>", "</s>"]
            samples_with_tokens = 0
            
            for item in data[:sample_count]:
                text = item['text']
                if any(token in text for token in required_tokens):
                    samples_with_tokens += 1
            
            if samples_with_tokens == 0:
                logger.warning("No samples contain expected tokens (<s>, </s>). "
                             "Make sure your data includes proper formatting tokens.")
            else:
                logger.info(f"{samples_with_tokens}/{sample_count} samples contain formatting tokens")
            
            avg_length = sum(len(item['text'].split()) for item in data[:sample_count]) / sample_count
            logger.info(f"Average text length: {avg_length:.1f} words")
            
            logger.info("Data format validation completed")
            return True
            
        except Exception as e:
            logger.error(f"Data validation failed: {e}")
            return False

def create_sample_data(output_path="data/sample_train.jsonl"):
    """Create sample training data file"""
    import os
    
    sample_data = [
        {"text": "<s>[INST] What is machine learning? [/INST] Machine learning is a subset of artificial intelligence that enables computers to learn and improve from experience without being explicitly programmed for each specific task.</s>"},
        {"text": "<s>[INST] Explain neural networks briefly. [/INST] Neural networks are computational models inspired by the human brain, consisting of interconnected nodes (neurons) that process information through weighted connections and activation functions.</s>"},
        {"text": "<s>[INST] What is deep learning? [/INST] Deep learning is a branch of machine learning that uses neural networks with multiple layers (deep networks) to model and understand complex patterns in large amounts of data.</s>"},
        {"text": "<s>[INST] How does backpropagation work? [/INST] Backpropagation is an algorithm that trains neural networks by calculating gradients of the loss function and propagating them backward through the network to update weights and minimize errors.</s>"},
        {"text": "<s>[INST] What is the difference between supervised and unsupervised learning? [/INST] Supervised learning uses labeled data to train models for prediction tasks, while unsupervised learning finds patterns in unlabeled data without specific target outputs.</s>"}
    ]
    
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    with open(output_path, 'w', encoding='utf-8') as f:
        for item in sample_data:
            f.write(json.dumps(item) + '\n')
    
    print(f"Sample training data created at: {output_path}")
    return output_path

if __name__ == "__main__":
    create_sample_data()