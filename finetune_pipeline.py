#!/usr/bin/env python3
"""
Complete LLM Fine-tuning Pipeline with QLoRA and GGUF Conversion

This script orchestrates the entire process:
1. Environment validation
2. Model fine-tuning with QLoRA
3. LoRA adapter merging
4. GGUF conversion and quantization
5. Final model testing
"""

import argparse
import logging
import os
import sys
import time
from pathlib import Path

from config import TrainingConfig
from finetune import FineTuner
from merge_model import ModelMerger
from gguf_converter import GGUFConverter
from inference import ModelInference
from data_utils import create_sample_data

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class FineTunePipeline:
    def __init__(self, config=None):
        self.config = config or TrainingConfig()
        self.start_time = None
        self.results = {}
    
    def validate_environment(self):
        """Validate environment and requirements"""
        logger.info("=== Validating Environment ===")
        
        try:
            import torch
            logger.info(f"✓ PyTorch version: {torch.__version__}")
            
            if torch.cuda.is_available():
                logger.info(f"✓ CUDA available: {torch.version.cuda}")
                logger.info(f"✓ GPU: {torch.cuda.get_device_name(0)}")
                gpu_memory = torch.cuda.get_device_properties(0).total_memory / 1e9
                logger.info(f"✓ GPU Memory: {gpu_memory:.1f} GB")
            else:
                logger.warning("⚠ CUDA not available - training will be slow")
            
            import transformers
            logger.info(f"✓ Transformers version: {transformers.__version__}")
            
            import peft
            logger.info(f"✓ PEFT version: {peft.__version__}")
            
            import trl
            logger.info(f"✓ TRL version: {trl.__version__}")
            
            return True
            
        except ImportError as e:
            logger.error(f"✗ Missing required package: {e}")
            logger.error("Please run: pip install -r requirements.txt")
            return False
        except Exception as e:
            logger.error(f"✗ Environment validation failed: {e}")
            return False
    
    def validate_data(self, data_path):
        """Validate training data"""
        logger.info("=== Validating Training Data ===")
        
        if not os.path.exists(data_path):
            logger.error(f"✗ Training data not found: {data_path}")
            return False
        
        try:
            from data_utils import DataProcessor
            from transformers import AutoTokenizer
            
            tokenizer = AutoTokenizer.from_pretrained(self.config.model_name)
            processor = DataProcessor(tokenizer, self.config)
            
            return processor.validate_data_format(data_path)
            
        except Exception as e:
            logger.error(f"✗ Data validation failed: {e}")
            return False
    
    def run_finetuning(self, data_path):
        """Execute fine-tuning step"""
        logger.info("=== Starting Fine-tuning ===")
        
        try:
            finetuner = FineTuner(self.config)
            trainer = finetuner.train(data_path)
            
            self.results['finetuning'] = {
                'status': 'success',
                'lora_adapter_path': self.config.lora_output_dir
            }
            
            logger.info("✓ Fine-tuning completed successfully")
            return True
            
        except Exception as e:
            logger.error(f"✗ Fine-tuning failed: {e}")
            self.results['finetuning'] = {'status': 'failed', 'error': str(e)}
            return False
    
    def merge_model(self):
        """Merge LoRA adapter with base model"""
        logger.info("=== Merging LoRA Adapter ===")
        
        try:
            merger = ModelMerger(self.config)
            merged_model, tokenizer = merger.merge_lora_adapter()
            
            if merger.validate_merged_model():
                self.results['merging'] = {
                    'status': 'success',
                    'merged_model_path': self.config.merged_model_dir
                }
                logger.info("✓ Model merging completed successfully")
                return True
            else:
                logger.error("✗ Merged model validation failed")
                self.results['merging'] = {'status': 'failed', 'error': 'validation failed'}
                return False
                
        except Exception as e:
            logger.error(f"✗ Model merging failed: {e}")
            self.results['merging'] = {'status': 'failed', 'error': str(e)}
            return False
    
    def convert_to_gguf(self):
        """Convert to GGUF format"""
        logger.info("=== Converting to GGUF ===")
        
        try:
            converter = GGUFConverter(self.config)
            
            if not converter.validate_requirements():
                logger.warning("⚠ GGUF conversion requirements not met")
                logger.info("Skipping GGUF conversion. Install llama.cpp to enable this step.")
                self.results['gguf_conversion'] = {'status': 'skipped', 'reason': 'requirements not met'}
                return True
            
            quantized_model_path = converter.convert_and_quantize()
            
            self.results['gguf_conversion'] = {
                'status': 'success',
                'gguf_model_path': quantized_model_path
            }
            
            logger.info("✓ GGUF conversion completed successfully")
            return True
            
        except Exception as e:
            logger.error(f"✗ GGUF conversion failed: {e}")
            self.results['gguf_conversion'] = {'status': 'failed', 'error': str(e)}
            return False
    
    def test_model(self):
        """Test the final model"""
        logger.info("=== Testing Final Model ===")
        
        try:
            inference = ModelInference(self.config)
            
            if not inference.load_pytorch_model():
                logger.error("✗ Failed to load model for testing")
                return False
            
            test_prompts = [
                "What is machine learning?",
                "Explain neural networks briefly.",
                "What is the difference between AI and ML?"
            ]
            
            successful_tests = 0
            for i, prompt in enumerate(test_prompts):
                formatted_prompt = f"<s>[INST] {prompt} [/INST]"
                response = inference.generate_response(formatted_prompt, max_length=256)
                
                if response and len(response.strip()) > 10:
                    logger.info(f"✓ Test {i+1}: {prompt[:30]}... → Response generated")
                    successful_tests += 1
                else:
                    logger.warning(f"⚠ Test {i+1}: {prompt[:30]}... → No response")
            
            if successful_tests >= len(test_prompts) // 2:
                self.results['testing'] = {
                    'status': 'success',
                    'successful_tests': successful_tests,
                    'total_tests': len(test_prompts)
                }
                logger.info(f"✓ Model testing completed: {successful_tests}/{len(test_prompts)} tests passed")
                return True
            else:
                logger.error(f"✗ Model testing failed: only {successful_tests}/{len(test_prompts)} tests passed")
                self.results['testing'] = {'status': 'failed', 'successful_tests': successful_tests}
                return False
                
        except Exception as e:
            logger.error(f"✗ Model testing failed: {e}")
            self.results['testing'] = {'status': 'failed', 'error': str(e)}
            return False
    
    def print_summary(self):
        """Print pipeline execution summary"""
        total_time = time.time() - self.start_time if self.start_time else 0
        
        logger.info("=" * 60)
        logger.info("PIPELINE EXECUTION SUMMARY")
        logger.info("=" * 60)
        
        steps = [
            ('Fine-tuning', 'finetuning'),
            ('Model Merging', 'merging'),
            ('GGUF Conversion', 'gguf_conversion'),
            ('Model Testing', 'testing')
        ]
        
        for step_name, step_key in steps:
            if step_key in self.results:
                result = self.results[step_key]
                status = result['status']
                
                if status == 'success':
                    logger.info(f"✓ {step_name}: SUCCESS")
                elif status == 'skipped':
                    logger.info(f"⚠ {step_name}: SKIPPED ({result.get('reason', 'unknown')})")
                else:
                    logger.info(f"✗ {step_name}: FAILED ({result.get('error', 'unknown error')})")
            else:
                logger.info(f"- {step_name}: NOT EXECUTED")
        
        logger.info(f"\nTotal execution time: {total_time:.1f} seconds")
        logger.info("=" * 60)
        
        if 'finetuning' in self.results and self.results['finetuning']['status'] == 'success':
            logger.info(f"LoRA Adapter: {self.config.lora_output_dir}")
        
        if 'merging' in self.results and self.results['merging']['status'] == 'success':
            logger.info(f"Merged Model: {self.config.merged_model_dir}")
        
        if 'gguf_conversion' in self.results and self.results['gguf_conversion']['status'] == 'success':
            logger.info(f"GGUF Model: {self.results['gguf_conversion']['gguf_model_path']}")
        
        logger.info("\nNext steps:")
        logger.info("1. Test your model: python inference.py --interactive")
        logger.info("2. Use GGUF model with llama.cpp for faster inference")
        logger.info("3. Deploy your model to production")
    
    def run_pipeline(self, data_path, skip_gguf=False, test_model=True):
        """Run the complete pipeline"""
        self.start_time = time.time()
        
        logger.info("Starting LLM Fine-tuning Pipeline")
        logger.info(f"Model: {self.config.model_name}")
        logger.info(f"Data: {data_path}")
        logger.info(f"Output: {self.config.output_dir}")
        
        success = True
        
        if not self.validate_environment():
            return False
        
        if not self.validate_data(data_path):
            return False
        
        if not self.run_finetuning(data_path):
            success = False
        
        if success and not self.merge_model():
            success = False
        
        if success and not skip_gguf:
            self.convert_to_gguf()
        
        if success and test_model:
            self.test_model()
        
        self.print_summary()
        
        return success

def main():
    """Main entry point"""
    parser = argparse.ArgumentParser(
        description="Complete LLM Fine-tuning Pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Basic usage with sample data
  python finetune_pipeline.py --data_path data/sample_train.jsonl
  
  # Custom model and settings
  python finetune_pipeline.py --model_name microsoft/DialoGPT-medium --data_path my_data.jsonl --epochs 5
  
  # Skip GGUF conversion (if llama.cpp not available)
  python finetune_pipeline.py --data_path data/sample_train.jsonl --skip_gguf
        """
    )
    
    parser.add_argument("--data_path", type=str, required=True,
                       help="Path to training data JSONL file")
    parser.add_argument("--model_name", type=str, default="microsoft/DialoGPT-medium",
                       help="Base model name from Hugging Face")
    parser.add_argument("--output_dir", type=str, default="./outputs",
                       help="Output directory for all artifacts")
    parser.add_argument("--epochs", type=int, default=3,
                       help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=1,
                       help="Training batch size per device")
    parser.add_argument("--learning_rate", type=float, default=2e-4,
                       help="Learning rate")
    parser.add_argument("--quantization", type=str, default="Q4_K_M",
                       help="GGUF quantization level")
    parser.add_argument("--skip_gguf", action="store_true",
                       help="Skip GGUF conversion step")
    parser.add_argument("--no_test", action="store_true",
                       help="Skip final model testing")
    parser.add_argument("--create_sample_data", action="store_true",
                       help="Create sample training data and exit")
    
    args = parser.parse_args()
    
    if args.create_sample_data:
        output_path = create_sample_data()
        print(f"Sample data created at: {output_path}")
        print(f"Now run: python {sys.argv[0]} --data_path {output_path}")
        return 0
    
    config = TrainingConfig()
    config.model_name = args.model_name
    config.output_dir = args.output_dir
    config.num_train_epochs = args.epochs
    config.per_device_train_batch_size = args.batch_size
    config.learning_rate = args.learning_rate
    config.quantization_level = args.quantization
    
    pipeline = FineTunePipeline(config)
    
    try:
        success = pipeline.run_pipeline(
            data_path=args.data_path,
            skip_gguf=args.skip_gguf,
            test_model=not args.no_test
        )
        
        return 0 if success else 1
        
    except KeyboardInterrupt:
        logger.info("Pipeline interrupted by user")
        return 1
    except Exception as e:
        logger.error(f"Pipeline failed with unexpected error: {e}")
        return 1

if __name__ == "__main__":
    exit(main())