import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

def test_model():
    # Load base model and tokenizer
    base_model_name = "microsoft/DialoGPT-small"
    adapter_path = "./custom_lora_adapter"
    
    print("Loading base model...")
    tokenizer = AutoTokenizer.from_pretrained(base_model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    base_model = AutoModelForCausalLM.from_pretrained(
        base_model_name,
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        device_map="auto" if torch.cuda.is_available() else None,
    )
    
    print("Loading LoRA adapter...")
    model = PeftModel.from_pretrained(base_model, adapter_path)
    
    # Test prompts from our custom training data
    test_prompts = [
        "How do I create a Python list?",
        "What is overfitting in machine learning?",
        "What is ROI and how do you calculate it?",
        "What's the difference between append() and extend() in Python?",
        "When should I use Random Forest vs SVM?"
    ]
    
    print("\nTesting fine-tuned model:")
    print("=" * 50)
    
    for prompt in test_prompts:
        formatted_prompt = f"<|endoftext|>{prompt}<|endoftext|>"
        
        inputs = tokenizer(formatted_prompt, return_tensors="pt")
        if torch.cuda.is_available():
            inputs = {k: v.cuda() for k, v in inputs.items()}
        
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_length=inputs['input_ids'].shape[1] + 50,
                temperature=0.7,
                do_sample=True,
                pad_token_id=tokenizer.eos_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
        
        response = tokenizer.decode(outputs[0], skip_special_tokens=True)
        generated_part = response[len(formatted_prompt):].strip()
        
        print(f"Prompt: {prompt}")
        print(f"Response: {generated_part}")
        print("-" * 30)

if __name__ == "__main__":
    test_model()