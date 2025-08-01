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

class DialoGPTTester:
    def __init__(self):
        self.model_name = "microsoft/DialoGPT-medium"
        self.tokenizer = None
        self.model = None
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
        
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_name,
            torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
            device_map="auto" if torch.cuda.is_available() else None,
            trust_remote_code=True
        )
        
        if torch.cuda.is_available():
            after_memory = torch.cuda.memory_allocated(0) / 1e9
            model_memory = after_memory - initial_memory
            logger.info(f"Model loaded. GPU memory: {after_memory:.2f} GB (+{model_memory:.2f} GB)")
        
        return self.model
    
    def generate_response(self, prompt, max_new_tokens=512, temperature=0.7):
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
            outputs = self.model.generate(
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
    
    def load_test_prompts(self):
        """Load test prompts"""
        try:
            with open("dialogpt_data/test_prompts.json", 'r', encoding='utf-8') as f:
                return json.load(f)
        except FileNotFoundError:
            return [
                "Explain how to implement a binary search algorithm in Python.",
                "How can I improve my productivity while working from home?",
                "What are the key principles of clean code?",
                "How do you design a scalable database schema?",
                "Help me write a compelling opening for a mystery novel."
            ]
    
    def test_original_model(self):
        """Test original model responses"""
        if not self.tokenizer:
            self.load_tokenizer()
        
        if not self.model:
            self.load_original_model()
            
        test_prompts = self.load_test_prompts()
        
        print("\n" + "="*80)
        print("ORIGINAL DIALOGPT MODEL RESPONSES")
        print("="*80)
        
        results = []
        
        for i, prompt in enumerate(test_prompts, 1):
            print(f"\n--- Test {i}/{len(test_prompts)} ---")
            result = self.generate_response(prompt)
            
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
        results_file = f"dialogpt_logs/original_responses_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        with open(results_file, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        
        print(f"\nResults saved to: {results_file}")
        return results
    
    def cleanup(self):
        """Clean up loaded models"""
        if self.model:
            del self.model
            self.model = None
        
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            logger.info(f"GPU memory after cleanup: {torch.cuda.memory_allocated(0) / 1e9:.2f} GB")

if __name__ == "__main__":
    tester = DialoGPTTester()
    try:
        tester.test_original_model()
    finally:
        tester.cleanup()