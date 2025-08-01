import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
import time

def test_original_model_inference():
    """Test inference with the original DialoGPT model"""
    print("="*70)
    print("ORIGINAL MODEL INFERENCE TEST")
    print("="*70)
    
    model_name = "microsoft/DialoGPT-small"
    
    print(f"Loading original model: {model_name}")
    print(f"CUDA Available: {torch.cuda.is_available()}")
    
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    
    # Load tokenizer and model
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    # Load model on GPU if available
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Loading model on: {device}")
    
    start_time = time.time()
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        device_map="auto" if torch.cuda.is_available() else None,
    )
    load_time = time.time() - start_time
    
    print(f"Model loaded in {load_time:.2f} seconds")
    
    # Check GPU memory usage
    if torch.cuda.is_available():
        allocated = torch.cuda.memory_allocated(0) / 1e9
        reserved = torch.cuda.memory_reserved(0) / 1e9
        print(f"GPU Memory - Allocated: {allocated:.2f} GB, Reserved: {reserved:.2f} GB")
    
    # Test prompts - various types to show model capabilities
    test_prompts = [
        "Hello, how are you?",
        "What is machine learning?",
        "How do I create a Python list?", 
        "What is the weather like?",
        "Tell me about artificial intelligence",
        "What is your favorite color?",
        "How are you doing today?",
        "Can you help me with programming?"
    ]
    
    print(f"\n" + "="*70)
    print("INFERENCE RESULTS WITH ORIGINAL MODEL")
    print("="*70)
    
    total_inference_time = 0
    
    for i, prompt in enumerate(test_prompts, 1):
        print(f"\n--- Test {i}/8 ---")
        print(f"Input: {prompt}")
        
        # Tokenize input
        inputs = tokenizer(prompt, return_tensors="pt")
        
        # Move to GPU if available
        if torch.cuda.is_available():
            inputs = {k: v.cuda() for k, v in inputs.items()}
        
        # Generate response
        start_time = time.time()
        with torch.no_grad():
            outputs = model.generate(
                inputs['input_ids'],
                attention_mask=inputs['attention_mask'],
                max_length=inputs['input_ids'].shape[1] + 50,
                temperature=0.7,
                do_sample=True,
                pad_token_id=tokenizer.eos_token_id,
                eos_token_id=tokenizer.eos_token_id,
                repetition_penalty=1.1,
                top_p=0.9,
                num_return_sequences=1
            )
        inference_time = time.time() - start_time
        total_inference_time += inference_time
        
        # Decode response
        full_response = tokenizer.decode(outputs[0], skip_special_tokens=True)
        
        # Extract just the generated part
        generated_part = full_response[len(prompt):].strip()
        
        print(f"Output: {generated_part}")
        print(f"Inference time: {inference_time:.3f}s")
        
        # Show token details
        input_tokens = inputs['input_ids'].shape[1]
        output_tokens = outputs[0].shape[0]
        generated_tokens = output_tokens - input_tokens
        tokens_per_second = generated_tokens / inference_time if inference_time > 0 else 0
        
        print(f"Tokens: {input_tokens} input + {generated_tokens} generated = {output_tokens} total")
        print(f"Speed: {tokens_per_second:.1f} tokens/second")
        
        if torch.cuda.is_available():
            allocated = torch.cuda.memory_allocated(0) / 1e9
            print(f"GPU Memory: {allocated:.2f} GB")
    
    # Summary statistics
    avg_inference_time = total_inference_time / len(test_prompts)
    print(f"\n" + "="*70)
    print("PERFORMANCE SUMMARY")
    print("="*70)
    print(f"Total inference time: {total_inference_time:.3f}s")
    print(f"Average inference time: {avg_inference_time:.3f}s per prompt")
    print(f"Device used: {next(model.parameters()).device}")
    
    if torch.cuda.is_available():
        final_allocated = torch.cuda.memory_allocated(0) / 1e9
        final_reserved = torch.cuda.memory_reserved(0) / 1e9
        print(f"Final GPU Memory - Allocated: {final_allocated:.2f} GB, Reserved: {final_reserved:.2f} GB")
    
    # Clean up
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        print(f"GPU memory after cleanup: {torch.cuda.memory_allocated(0) / 1e9:.2f} GB")
    
    print(f"\n" + "="*70)
    print("ORIGINAL MODEL TEST COMPLETED")
    print("="*70)

if __name__ == "__main__":
    test_original_model_inference()