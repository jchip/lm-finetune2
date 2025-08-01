import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

def test_model_with_instruct_format():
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
    
    # Test prompts using the training format
    test_prompts = [
        "How do I create a Python list?",
        "What is overfitting in machine learning?", 
        "What is ROI and how do you calculate it?",
    ]
    
    print("\nTesting fine-tuned model with instruction format:")
    print("=" * 60)
    
    for prompt in test_prompts:
        # Use the exact format from training data
        formatted_input = f"<s>[INST] {prompt} [/INST]"
        
        inputs = tokenizer(formatted_input, return_tensors="pt")
        if torch.cuda.is_available():
            inputs = {k: v.cuda() for k, v in inputs.items()}
        
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_length=inputs['input_ids'].shape[1] + 100,
                temperature=0.7,
                do_sample=True,
                pad_token_id=tokenizer.eos_token_id,
                eos_token_id=tokenizer.eos_token_id,
                repetition_penalty=1.1,
                top_p=0.9,
            )
        
        response = tokenizer.decode(outputs[0], skip_special_tokens=True)
        
        # Extract just the generated part after [/INST]
        inst_end = "[/INST]"
        if inst_end in response:
            generated_part = response.split(inst_end, 1)[1].strip()
            # Remove the </s> token if present
            if generated_part.endswith("</s>"):
                generated_part = generated_part[:-4].strip()
        else:
            generated_part = "No response generated"
        
        print(f"Question: {prompt}")
        print(f"Answer: {generated_part}")
        print("-" * 60)

def test_conversation_format():
    """Test with a more conversational approach"""
    base_model_name = "microsoft/DialoGPT-small"
    adapter_path = "./custom_lora_adapter"
    
    print("\n" + "="*60)
    print("TESTING CONVERSATIONAL FORMAT")
    print("="*60)
    
    tokenizer = AutoTokenizer.from_pretrained(base_model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    base_model = AutoModelForCausalLM.from_pretrained(
        base_model_name,
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        device_map="auto" if torch.cuda.is_available() else None,
    )
    
    model = PeftModel.from_pretrained(base_model, adapter_path)
    
    # Try simpler prompts
    simple_prompts = [
        "Python list",
        "machine learning overfitting", 
        "ROI calculation",
    ]
    
    for prompt in simple_prompts:
        inputs = tokenizer(prompt, return_tensors="pt")
        if torch.cuda.is_available():
            inputs = {k: v.cuda() for k, v in inputs.items()}
        
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_length=inputs['input_ids'].shape[1] + 50,
                temperature=0.8,
                do_sample=True,
                pad_token_id=tokenizer.eos_token_id,
                eos_token_id=tokenizer.eos_token_id,
                repetition_penalty=1.2,
            )
        
        response = tokenizer.decode(outputs[0], skip_special_tokens=True)
        generated_part = response[len(prompt):].strip()
        
        print(f"Input: {prompt}")
        print(f"Output: {generated_part}")
        print("-" * 40)

if __name__ == "__main__":
    test_model_with_instruct_format()
    test_conversation_format()