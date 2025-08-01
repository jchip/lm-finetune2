import torch
import subprocess
import psutil
import os

def check_cuda_detailed():
    """Detailed CUDA verification"""
    print("="*60)
    print("CUDA VERIFICATION REPORT")
    print("="*60)
    
    # Basic CUDA check
    print(f"CUDA Available: {torch.cuda.is_available()}")
    
    if torch.cuda.is_available():
        print(f"CUDA Version: {torch.version.cuda}")
        print(f"PyTorch CUDA Version: {torch.version.cuda}")
        print(f"GPU Count: {torch.cuda.device_count()}")
        
        # GPU Details
        for i in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(i)
            print(f"\nGPU {i}: {props.name}")
            print(f"  Compute Capability: {props.major}.{props.minor}")
            print(f"  Total Memory: {props.total_memory / 1e9:.1f} GB")
            print(f"  Multiprocessors: {props.multi_processor_count}")
            
        # Current GPU memory usage
        print(f"\nCurrent GPU Memory Usage:")
        for i in range(torch.cuda.device_count()):
            torch.cuda.set_device(i)
            allocated = torch.cuda.memory_allocated(i) / 1e9
            reserved = torch.cuda.memory_reserved(i) / 1e9
            total = torch.cuda.get_device_properties(i).total_memory / 1e9
            print(f"  GPU {i}: {allocated:.2f}GB allocated, {reserved:.2f}GB reserved, {total:.1f}GB total")
        
        # Test GPU computation
        print(f"\nTesting GPU Computation...")
        device = torch.device('cuda:0')
        x = torch.randn(1000, 1000, device=device)
        y = torch.randn(1000, 1000, device=device)
        
        import time
        start_time = time.time()
        z = torch.matmul(x, y)
        torch.cuda.synchronize()  # Wait for computation to finish
        gpu_time = time.time() - start_time
        
        print(f"  GPU Matrix Multiplication (1000x1000): {gpu_time:.4f} seconds")
        print(f"  Result tensor is on device: {z.device}")
        
        # Compare with CPU
        x_cpu = x.cpu()
        y_cpu = y.cpu()
        start_time = time.time()
        z_cpu = torch.matmul(x_cpu, y_cpu)
        cpu_time = time.time() - start_time
        
        print(f"  CPU Matrix Multiplication (1000x1000): {cpu_time:.4f} seconds")
        print(f"  GPU Speedup: {cpu_time/gpu_time:.1f}x faster")
        
        # Check if tensors can be moved to GPU
        print(f"\nTensor Movement Test:")
        test_tensor = torch.tensor([1, 2, 3, 4, 5])
        print(f"  Original tensor device: {test_tensor.device}")
        test_tensor_gpu = test_tensor.cuda()
        print(f"  After .cuda(): {test_tensor_gpu.device}")
        
    else:
        print("- CUDA is not available")
        print("Possible reasons:")
        print("- NVIDIA drivers not installed")
        print("- PyTorch not installed with CUDA support")
        print("- CUDA toolkit not installed")
    
    # Check NVIDIA-SMI if available
    print(f"\n" + "="*40)
    print("NVIDIA-SMI OUTPUT")
    print("="*40)
    try:
        result = subprocess.run(['nvidia-smi'], capture_output=True, text=True, timeout=10)
        if result.returncode == 0:
            print(result.stdout)
        else:
            print("nvidia-smi command failed")
    except (FileNotFoundError, subprocess.TimeoutExpired):
        print("nvidia-smi not found or timed out")
    
    # System memory info
    print(f"\n" + "="*40)
    print("SYSTEM MEMORY INFO")
    print("="*40)
    memory = psutil.virtual_memory()
    print(f"Total RAM: {memory.total / 1e9:.1f} GB")
    print(f"Available RAM: {memory.available / 1e9:.1f} GB")
    print(f"Used RAM: {memory.used / 1e9:.1f} GB ({memory.percent:.1f}%)")


def test_model_loading_on_gpu():
    """Test loading a small model on GPU"""
    print(f"\n" + "="*60)
    print("MODEL GPU LOADING TEST")
    print("="*60)
    
    if not torch.cuda.is_available():
        print("- CUDA not available, skipping GPU model test")
        return
    
    try:
        from transformers import AutoTokenizer, AutoModelForCausalLM
        
        print("Loading microsoft/DialoGPT-small on GPU...")
        
        # Clear GPU memory first
        torch.cuda.empty_cache()
        
        # Check memory before loading
        allocated_before = torch.cuda.memory_allocated(0) / 1e9
        print(f"GPU memory before loading: {allocated_before:.2f} GB")
        
        # Load model on GPU
        model = AutoModelForCausalLM.from_pretrained(
            "microsoft/DialoGPT-small",
            torch_dtype=torch.float16,  # Use half precision to save memory
            device_map="auto"
        )
        
        # Check memory after loading
        allocated_after = torch.cuda.memory_allocated(0) / 1e9
        model_memory = allocated_after - allocated_before
        
        print(f"+ Model loaded successfully!")
        print(f"GPU memory after loading: {allocated_after:.2f} GB")
        print(f"Model memory usage: {model_memory:.2f} GB")
        
        # Check which device the model is on
        device = next(model.parameters()).device
        print(f"Model is on device: {device}")
        
        # Test a forward pass
        tokenizer = AutoTokenizer.from_pretrained("microsoft/DialoGPT-small")
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
            
        test_input = "Hello, how are you?"
        inputs = tokenizer(test_input, return_tensors="pt")
        
        # Move inputs to same device as model
        inputs = {k: v.to(device) for k, v in inputs.items()}
        
        print(f"Input tensors device: {inputs['input_ids'].device}")
        
        # Forward pass
        with torch.no_grad():
            outputs = model(**inputs)
        
        print(f"+ Forward pass successful!")
        print(f"Output tensor device: {outputs.logits.device}")
        print(f"Output shape: {outputs.logits.shape}")
        
        # Clean up
        del model
        torch.cuda.empty_cache()
        
        allocated_after_cleanup = torch.cuda.memory_allocated(0) / 1e9
        print(f"GPU memory after cleanup: {allocated_after_cleanup:.2f} GB")
        
    except Exception as e:
        print(f"- Error during GPU model test: {e}")


if __name__ == "__main__":
    check_cuda_detailed()
    test_model_loading_on_gpu()