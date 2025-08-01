import subprocess
import sys
import os
import platform

def check_cuda():
    """Check CUDA availability and version"""
    print("Checking CUDA availability...")
    try:
        import torch
        if torch.cuda.is_available():
            print("+ CUDA is available")
            print(f"  CUDA version: {torch.version.cuda}")
            print(f"  GPU count: {torch.cuda.device_count()}")
            for i in range(torch.cuda.device_count()):
                print(f"  GPU {i}: {torch.cuda.get_device_name(i)}")
            return True
        else:
            print("! CUDA is not available. Training will use CPU (much slower).")
            return False
    except ImportError:
        print("! PyTorch not installed yet. CUDA check will be performed after installation.")
        return False

def install_requirements():
    """Install Python requirements"""
    print("Installing Python requirements...")
    try:
        # Install core packages first, then optional ones
        core_packages = [
            "torch>=2.0.0",
            "transformers>=4.35.0", 
            "peft>=0.6.0",
            "datasets>=2.14.0",
            "accelerate>=0.23.0",
            "scipy>=1.11.0",
            "packaging>=21.0",
            "tokenizers>=0.14.0",
            "numpy>=1.24.0"
        ]
        
        optional_packages = [
            "bitsandbytes>=0.41.0",
            "trl>=0.7.0",
            "sentencepiece>=0.1.99",
            "protobuf>=3.20.0",
            "safetensors>=0.3.0",
            "huggingface-hub>=0.17.0",
            "psutil>=5.9.0"
        ]
        
        print("Installing core packages...")
        for package in core_packages:
            try:
                result = subprocess.run([sys.executable, "-m", "pip", "install", package], 
                                      stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
                if result.returncode == 0:
                    print(f"  + {package.split('>=')[0]}")
                else:
                    print(f"  ! Failed to install {package}: {result.stderr}")
                    return False
            except Exception as e:
                print(f"  ! Failed to install {package}: {e}")
                return False
        
        print("Installing optional packages...")
        failed_optional = []
        for package in optional_packages:
            try:
                result = subprocess.run([sys.executable, "-m", "pip", "install", package],
                                      stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
                if result.returncode == 0:
                    print(f"  + {package.split('>=')[0]}")
                else:
                    failed_optional.append(package.split('>=')[0])
                    print(f"  ! Failed to install {package} (optional)")
            except Exception:
                failed_optional.append(package.split('>=')[0])
                print(f"  ! Failed to install {package} (optional)")
        
        if failed_optional:
            print(f"Note: Some optional packages failed to install: {', '.join(failed_optional)}")
            print("The pipeline will still work, but some features may be limited.")
        
        print("+ Python requirements installation completed")
        return True
        
    except Exception as e:
        print(f"- Error during installation: {e}")
        return False

def setup_llama_cpp():
    """Setup llama.cpp for GGUF conversion"""
    print("Setting up llama.cpp...")
    
    if platform.system() == "Windows":
        print("For Windows users:")
        print("1. Download llama.cpp from: https://github.com/ggerganov/llama.cpp/releases")
        print("2. Extract to a folder and add to PATH, or place in project directory")
        print("3. Ensure 'llama-convert.py' and 'llama-quantize.exe' are accessible")
    else:
        print("For Linux/Mac users:")
        print("Run the following commands to build llama.cpp:")
        print("git clone https://github.com/ggerganov/llama.cpp")
        print("cd llama.cpp")
        print("make")
    
    return True

def create_sample_data():
    """Create sample training data"""
    sample_data = [
        {"text": "<s>[INST] What is machine learning? [/INST] Machine learning is a subset of artificial intelligence that enables computers to learn and improve from experience without being explicitly programmed.</s>"},
        {"text": "<s>[INST] Explain neural networks briefly. [/INST] Neural networks are computational models inspired by the human brain, consisting of interconnected nodes that process information through weighted connections.</s>"},
        {"text": "<s>[INST] What is deep learning? [/INST] Deep learning is a branch of machine learning that uses neural networks with multiple layers to model and understand complex patterns in data.</s>"}
    ]
    
    os.makedirs("data", exist_ok=True)
    with open("data/sample_train.jsonl", "w", encoding='utf-8') as f:
        import json
        for item in sample_data:
            f.write(json.dumps(item) + "\n")
    
    print("+ Sample training data created at data/sample_train.jsonl")
    return True

def main():
    print("=== LLM Fine-tuning Environment Setup ===\n")
    
    print(f"Python version: {sys.version}")
    print(f"Platform: {platform.system()} {platform.release()}\n")
    
    success = True
    
    if not install_requirements():
        success = False
    
    print()
    if not check_cuda():
        print("Note: Training will be significantly slower on CPU.")
    
    print()
    setup_llama_cpp()
    
    print()
    create_sample_data()
    
    print("\n=== Setup Summary ===")
    if success:
        print("+ Environment setup completed successfully!")
        print("\nNext steps:")
        print("1. Prepare your training data in JSONL format (see data/sample_train.jsonl)")
        print("2. Run: python finetune_pipeline.py --data_path your_data.jsonl")
    else:
        print("- Setup encountered issues. Please resolve them before proceeding.")

if __name__ == "__main__":
    main()