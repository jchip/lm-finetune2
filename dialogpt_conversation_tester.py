import torch
import json
import time
import logging
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
import os
from datetime import datetime

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class DialoGPTConversationTester:
    def __init__(self, model_name="microsoft/DialoGPT-medium"):
        self.model_name = model_name
        self.original_model = None
        self.finetuned_model = None
        self.tokenizer = None
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        
    def load_tokenizer(self):
        """Load tokenizer"""
        logger.info(f"Loading tokenizer: {self.model_name}")
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        return self.tokenizer
    
    def load_original_model(self):
        """Load original DialoGPT model"""
        logger.info("Loading original DialoGPT model...")
        
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            initial_memory = torch.cuda.memory_allocated(0) / 1e9
            logger.info(f"GPU memory before loading: {initial_memory:.2f} GB")
        
        self.original_model = AutoModelForCausalLM.from_pretrained(
            self.model_name,
            torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
            device_map="auto" if torch.cuda.is_available() else None,
            trust_remote_code=True
        )
        
        if torch.cuda.is_available():
            after_memory = torch.cuda.memory_allocated(0) / 1e9
            model_memory = after_memory - initial_memory
            logger.info(f"Original model loaded. GPU memory: {after_memory:.2f} GB (+{model_memory:.2f} GB)")
        
        return self.original_model
    
    def load_finetuned_model(self, adapter_path="./dialogpt_lora_adapter"):
        """Load fine-tuned model with LoRA adapter"""
        logger.info(f"Loading fine-tuned model from: {adapter_path}")
        
        if not os.path.exists(adapter_path):
            logger.error(f"Adapter path not found: {adapter_path}")
            return None
        
        # Load base model
        base_model = AutoModelForCausalLM.from_pretrained(
            self.model_name,
            torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
            device_map="auto" if torch.cuda.is_available() else None,
            trust_remote_code=True
        )
        
        # Load LoRA adapter
        self.finetuned_model = PeftModel.from_pretrained(base_model, adapter_path)
        
        if torch.cuda.is_available():
            after_memory = torch.cuda.memory_allocated(0) / 1e9
            logger.info(f"Fine-tuned model loaded. GPU memory: {after_memory:.2f} GB")
        
        return self.finetuned_model
    
    def generate_response(self, model, prompt, max_new_tokens=512, temperature=0.7):
        """Generate response from model"""
        # Format prompt for DialoGPT
        formatted_prompt = f"User: {prompt} Bot:"
        
        # Tokenize
        inputs = self.tokenizer(formatted_prompt, return_tensors="pt", truncation=True, max_length=2048)
        
        if torch.cuda.is_available():
            inputs = {k: v.cuda() for k, v in inputs.items()}
        
        # Generate
        start_time = time.time()
        with torch.no_grad():
            outputs = model.generate(
                inputs['input_ids'],
                attention_mask=inputs.get('attention_mask'),
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                do_sample=True,
                top_p=0.9,
                repetition_penalty=1.1,
                pad_token_id=self.tokenizer.eos_token_id,
                eos_token_id=self.tokenizer.eos_token_id
            )
        
        generation_time = time.time() - start_time
        
        # Decode response
        full_response = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        
        # Extract generated part (after "Bot:")
        if "Bot:" in full_response:
            response = full_response.split("Bot:", 1)[1].strip()
        else:
            response = full_response[len(formatted_prompt):].strip()
        
        return {
            "response": response,
            "generation_time": generation_time,
            "input_tokens": inputs['input_ids'].shape[1],
            "output_tokens": outputs[0].shape[0],
            "tokens_per_second": (outputs[0].shape[0] - inputs['input_ids'].shape[1]) / generation_time if generation_time > 0 else 0
        }
    
    def load_test_prompts(self, test_file="dialogpt_data/test_prompts.json"):
        """Load test prompts from file"""
        try:
            with open(test_file, 'r', encoding='utf-8') as f:
                return json.load(f)
        except FileNotFoundError:
            logger.warning(f"Test file not found: {test_file}. Using default prompts.")
            return [
                "Explain how to implement a binary search algorithm in Python.",
                "How can I improve my productivity while working from home?",
                "What are the key principles of clean code?",
                "How do you design a scalable database schema?",
                "Help me write a compelling opening for a mystery novel."
            ]
    
    def run_comparison_test(self, test_prompts=None, save_results=True):
        """Run comparison test between original and fine-tuned models"""
        if test_prompts is None:
            test_prompts = self.load_test_prompts()
        
        logger.info(f"Running comparison test with {len(test_prompts)} prompts")
        
        results = {
            "timestamp": datetime.now().isoformat(),
            "model_name": self.model_name,
            "device": self.device,
            "test_results": []
        }
        
        if torch.cuda.is_available():
            results["gpu_info"] = {
                "name": torch.cuda.get_device_name(0),
                "total_memory_gb": torch.cuda.get_device_properties(0).total_memory / 1e9
            }
        
        for i, prompt in enumerate(test_prompts, 1):
            logger.info(f"Testing prompt {i}/{len(test_prompts)}: {prompt[:50]}...")
            
            test_result = {
                "prompt": prompt,
                "original": {},
                "finetuned": {}
            }
            
            # Test original model
            if self.original_model is not None:
                logger.info("  Testing original model...")
                orig_result = self.generate_response(self.original_model, prompt)
                test_result["original"] = orig_result
                
                print(f"\\n--- ORIGINAL MODEL RESPONSE {i} ---")
                print(f"Prompt: {prompt}")
                print(f"Response: {orig_result['response'][:200]}..." if len(orig_result['response']) > 200 else f"Response: {orig_result['response']}")
                print(f"Time: {orig_result['generation_time']:.2f}s, Tokens/sec: {orig_result['tokens_per_second']:.1f}")
            
            # Test fine-tuned model
            if self.finetuned_model is not None:
                logger.info("  Testing fine-tuned model...")
                ft_result = self.generate_response(self.finetuned_model, prompt)
                test_result["finetuned"] = ft_result
                
                print(f"\\n--- FINE-TUNED MODEL RESPONSE {i} ---")
                print(f"Prompt: {prompt}")
                print(f"Response: {ft_result['response'][:200]}..." if len(ft_result['response']) > 200 else f"Response: {ft_result['response']}")
                print(f"Time: {ft_result['generation_time']:.2f}s, Tokens/sec: {ft_result['tokens_per_second']:.1f}")
                
                # Compare responses
                if self.original_model is not None:
                    similarity = self.calculate_similarity(orig_result['response'], ft_result['response'])
                    test_result["similarity_score"] = similarity
                    print(f"Similarity: {similarity:.2f} (0=different, 1=identical)")
            
            results["test_results"].append(test_result)
            print("\\n" + "="*80)
        
        # Save results
        if save_results:
            os.makedirs("dialogpt_logs", exist_ok=True)
            results_file = f"dialogpt_logs/comparison_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
            with open(results_file, 'w', encoding='utf-8') as f:
                json.dump(results, f, indent=2, ensure_ascii=False)
            logger.info(f"Results saved to: {results_file}")
        
        return results
    
    def calculate_similarity(self, text1, text2):
        """Simple similarity calculation based on common words"""
        if not text1 or not text2:
            return 0.0
        
        words1 = set(text1.lower().split())
        words2 = set(text2.lower().split())
        
        if not words1 or not words2:
            return 0.0
        
        intersection = words1.intersection(words2)
        union = words1.union(words2)
        
        return len(intersection) / len(union) if union else 0.0
    
    def test_finetuned_only(self, adapter_path="./dialogpt_lora_adapter", test_prompts=None):
        """Test only the fine-tuned model"""
        logger.info("Testing fine-tuned DialoGPT model only")
        
        if not self.tokenizer:
            self.load_tokenizer()
        
        if not self.finetuned_model:
            if not self.load_finetuned_model(adapter_path):
                logger.error("Failed to load fine-tuned model")
                return
        
        if not test_prompts:
            test_prompts = self.load_test_prompts()
        
        print("\\n" + "="*80)
        print("FINE-TUNED DIALOGPT MODEL RESPONSES")
        print("="*80)
        
        results = []
        
        for i, prompt in enumerate(test_prompts, 1):
            print(f"\\n--- Test {i}/{len(test_prompts)} ---")
            result = self.generate_response(self.finetuned_model, prompt)
            
            print(f"Prompt: {prompt}")
            print(f"Response: {result['response']}")
            print(f"Time: {result['generation_time']:.2f}s")
            print(f"Tokens: {result['input_tokens']} -> {result['output_tokens']} ({result['tokens_per_second']:.1f} tokens/sec)")
            
            if torch.cuda.is_available():
                memory_gb = torch.cuda.memory_allocated(0) / 1e9
                print(f"GPU Memory: {memory_gb:.2f} GB")
            
            results.append({
                "prompt": prompt,
                "response": result['response'],
                "generation_time": result['generation_time'],
                "tokens_per_second": result['tokens_per_second']
            })
        
        # Save results
        os.makedirs("dialogpt_logs", exist_ok=True)
        results_file = f"dialogpt_logs/finetuned_responses_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        with open(results_file, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        
        print(f"\\nResults saved to: {results_file}")
        return results
    
    def cleanup(self):
        """Clean up loaded models"""
        if self.original_model:
            del self.original_model
            self.original_model = None
        
        if self.finetuned_model:
            del self.finetuned_model
            self.finetuned_model = None
        
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            logger.info(f"GPU memory after cleanup: {torch.cuda.memory_allocated(0) / 1e9:.2f} GB")

def main():
    """Main function for testing"""
    import argparse
    
    parser = argparse.ArgumentParser(description="Test DialoGPT model conversations")
    parser.add_argument("--test_type", choices=["original", "finetuned", "compare"], default="compare",
                       help="Type of test to run")
    parser.add_argument("--adapter_path", type=str, default="./dialogpt_lora_adapter",
                       help="Path to LoRA adapter")
    
    args = parser.parse_args()
    
    tester = DialoGPTConversationTester()
    
    try:
        if args.test_type == "finetuned":
            tester.test_finetuned_only(args.adapter_path)
        elif args.test_type == "compare":
            tester.load_tokenizer()
            tester.load_original_model()
            tester.load_finetuned_model(args.adapter_path)
            tester.run_comparison_test()
    
    finally:
        tester.cleanup()

if __name__ == "__main__":
    main()