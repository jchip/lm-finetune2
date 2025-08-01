import torch
import logging
import argparse
import os
import subprocess
import platform
from transformers import AutoTokenizer, AutoModelForCausalLM
from config import TrainingConfig

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class ModelInference:
    def __init__(self, config=None):
        self.config = config or TrainingConfig()
        self.model = None
        self.tokenizer = None
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
    
    def load_pytorch_model(self, model_path=None):
        """Load PyTorch/Safetensors model for inference"""
        if model_path is None:
            model_path = self.config.merged_model_dir
        
        logger.info(f"Loading PyTorch model from: {model_path}")
        
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model not found at: {model_path}")
        
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(
                model_path,
                trust_remote_code=True
            )
            
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
            
            self.model = AutoModelForCausalLM.from_pretrained(
                model_path,
                torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
                device_map="auto" if torch.cuda.is_available() else None,
                trust_remote_code=True
            )
            
            logger.info(f"Model loaded successfully on {self.device}")
            return True
            
        except Exception as e:
            logger.error(f"Failed to load model: {e}")
            return False
    
    def generate_response(self, prompt, max_length=512, temperature=0.7, do_sample=True):
        """Generate response using loaded PyTorch model"""
        if self.model is None or self.tokenizer is None:
            raise ValueError("Model not loaded. Call load_pytorch_model() first.")
        
        logger.info(f"Generating response for prompt: {prompt[:50]}...")
        
        try:
            inputs = self.tokenizer(prompt, return_tensors="pt")
            
            if torch.cuda.is_available():
                inputs = {k: v.cuda() for k, v in inputs.items()}
            
            with torch.no_grad():
                outputs = self.model.generate(
                    **inputs,
                    max_length=max_length,
                    temperature=temperature,
                    do_sample=do_sample,
                    pad_token_id=self.tokenizer.eos_token_id,
                    eos_token_id=self.tokenizer.eos_token_id,
                    repetition_penalty=1.1,
                    top_p=0.9
                )
            
            full_response = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
            
            response = full_response[len(prompt):].strip()
            
            logger.info("Response generated successfully")
            return response
            
        except Exception as e:
            logger.error(f"Error generating response: {e}")
            return None
    
    def interactive_chat(self):
        """Start interactive chat session"""
        if self.model is None or self.tokenizer is None:
            logger.error("Model not loaded. Load a model first.")
            return
        
        logger.info("Starting interactive chat. Type 'quit' to exit.")
        print("\n" + "="*50)
        print("Interactive Chat Session")
        print("Type 'quit' to exit")
        print("="*50 + "\n")
        
        while True:
            try:
                user_input = input("You: ").strip()
                
                if user_input.lower() in ['quit', 'exit', 'q']:
                    print("Goodbye!")
                    break
                
                if not user_input:
                    continue
                
                formatted_prompt = f"<s>[INST] {user_input} [/INST]"
                
                print("Assistant: ", end="", flush=True)
                response = self.generate_response(
                    formatted_prompt,
                    max_length=256,
                    temperature=0.7
                )
                
                if response:
                    print(response)
                else:
                    print("Sorry, I couldn't generate a response.")
                
                print()
                
            except KeyboardInterrupt:
                print("\nGoodbye!")
                break
            except Exception as e:
                logger.error(f"Error in chat: {e}")
                print("An error occurred. Please try again.")

class GGUFInference:
    def __init__(self, config=None):
        self.config = config or TrainingConfig()
        self.llama_cpp_path = self._find_llama_cpp()
    
    def _find_llama_cpp(self):
        """Find llama.cpp installation"""
        possible_paths = [
            "./llama.cpp",
            "../llama.cpp",
            "llama.cpp",
            os.path.expanduser("~/llama.cpp")
        ]
        
        for path in possible_paths:
            main_exe = "main.exe" if platform.system() == "Windows" else "main"
            if os.path.exists(os.path.join(path, main_exe)):
                return path
        
        return None
    
    def _get_main_executable(self):
        """Get path to main executable"""
        exe_name = "main.exe" if platform.system() == "Windows" else "main"
        
        if self.llama_cpp_path:
            main_exe = os.path.join(self.llama_cpp_path, exe_name)
            if os.path.exists(main_exe):
                return main_exe
        
        if os.path.exists(exe_name):
            return exe_name
        
        return None
    
    def run_gguf_inference(self, model_path, prompt, max_tokens=512):
        """Run inference using GGUF model with llama.cpp"""
        main_exe = self._get_main_executable()
        if not main_exe:
            raise FileNotFoundError("llama.cpp main executable not found")
        
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"GGUF model not found: {model_path}")
        
        cmd = [
            main_exe,
            "-m", model_path,
            "-p", prompt,
            "-n", str(max_tokens),
            "--temp", "0.7",
            "--repeat-penalty", "1.1"
        ]
        
        logger.info(f"Running GGUF inference: {' '.join(cmd[:4])}...")
        
        try:
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=300
            )
            
            if result.returncode == 0:
                logger.info("GGUF inference completed successfully")
                return result.stdout.strip()
            else:
                logger.error(f"GGUF inference failed: {result.stderr}")
                return None
                
        except subprocess.TimeoutExpired:
            logger.error("GGUF inference timed out")
            return None
        except Exception as e:
            logger.error(f"Error running GGUF inference: {e}")
            return None
    
    def interactive_gguf_chat(self, model_path):
        """Interactive chat using GGUF model"""
        main_exe = self._get_main_executable()
        if not main_exe:
            logger.error("llama.cpp main executable not found")
            return
        
        if not os.path.exists(model_path):
            logger.error(f"GGUF model not found: {model_path}")
            return
        
        cmd = [
            main_exe,
            "-m", model_path,
            "-i",  # interactive mode
            "--temp", "0.7",
            "--repeat-penalty", "1.1"
        ]
        
        logger.info("Starting interactive GGUF chat...")
        print("\n" + "="*50)
        print("Interactive GGUF Chat Session")
        print("="*50 + "\n")
        
        try:
            subprocess.run(cmd)
        except KeyboardInterrupt:
            print("\nGoodbye!")
        except Exception as e:
            logger.error(f"Error in GGUF chat: {e}")

def main():
    """Main function for inference testing"""
    parser = argparse.ArgumentParser(description="Test model inference")
    parser.add_argument("--model_path", type=str, default="./merged_model",
                       help="Path to model")
    parser.add_argument("--model_type", choices=["pytorch", "gguf"], default="pytorch",
                       help="Model type")
    parser.add_argument("--prompt", type=str,
                       help="Single prompt to test")
    parser.add_argument("--interactive", action="store_true",
                       help="Start interactive chat")
    
    args = parser.parse_args()
    
    if args.model_type == "pytorch":
        inference = ModelInference()
        
        if not inference.load_pytorch_model(args.model_path):
            logger.error("Failed to load PyTorch model")
            return 1
        
        if args.interactive:
            inference.interactive_chat()
        elif args.prompt:
            formatted_prompt = f"<s>[INST] {args.prompt} [/INST]"
            response = inference.generate_response(formatted_prompt)
            if response:
                print(f"\nResponse: {response}")
            else:
                print("Failed to generate response")
        else:
            test_prompt = "<s>[INST] What is machine learning? [/INST]"
            response = inference.generate_response(test_prompt)
            if response:
                print(f"Test successful!\nPrompt: What is machine learning?\nResponse: {response}")
            else:
                print("Test failed - no response generated")
    
    elif args.model_type == "gguf":
        gguf_inference = GGUFInference()
        
        if args.interactive:
            gguf_inference.interactive_gguf_chat(args.model_path)
        elif args.prompt:
            response = gguf_inference.run_gguf_inference(args.model_path, args.prompt)
            if response:
                print(f"\nResponse: {response}")
            else:
                print("Failed to generate response")
        else:
            test_prompt = "What is machine learning?"
            response = gguf_inference.run_gguf_inference(args.model_path, test_prompt)
            if response:
                print(f"Test successful!\nResponse: {response}")
            else:
                print("Test failed - no response generated")
    
    return 0

if __name__ == "__main__":
    exit(main())