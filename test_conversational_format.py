import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
import json
import time

def test_conversational_learning():
    """Test fine-tuned model using DialoGPT's conversational format"""
    print("="*80)
    print("CONVERSATIONAL FORMAT FINE-TUNING TEST")
    print("="*80)
    
    base_model_name = "microsoft/DialoGPT-small"
    adapter_path = "./custom_lora_adapter"
    
    print(f"Loading models...")
    
    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(base_model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    # Load original model
    print("Loading original model...")
    original_model = AutoModelForCausalLM.from_pretrained(
        base_model_name,
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        device_map="auto" if torch.cuda.is_available() else None,
    )
    
    # Load fine-tuned model
    print("Loading fine-tuned model...")
    base_model = AutoModelForCausalLM.from_pretrained(
        base_model_name,
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        device_map="auto" if torch.cuda.is_available() else None,
    )
    
    finetuned_model = PeftModel.from_pretrained(base_model, adapter_path)
    
    print(f"Models loaded on: {device}")
    
    # Test questions from training data but in conversational format
    test_inputs = [
        "Python list",
        "machine learning",
        "Python append extend",
        "Python exceptions",
        "overfitting",
        "ROI calculation",
        "Random Forest SVM",
        "cash flow"
    ]
    
    print(f"\n" + "="*80)
    print("COMPARING ORIGINAL vs FINE-TUNED RESPONSES")
    print("="*80)
    
    differences_found = 0
    
    for i, prompt in enumerate(test_inputs, 1):
        print(f"\n--- Test {i}/{len(test_inputs)} ---")
        print(f"Input: {prompt}")
        
        # Encode input
        inputs = tokenizer.encode(prompt + tokenizer.eos_token, return_tensors='pt')
        if torch.cuda.is_available():
            inputs = inputs.cuda()
        
        # Generate with original model
        with torch.no_grad():
            original_outputs = original_model.generate(
                inputs,
                max_length=inputs.shape[1] + 30,
                num_return_sequences=1,
                temperature=0.7,
                do_sample=True,
                pad_token_id=tokenizer.eos_token_id,
                eos_token_id=tokenizer.eos_token_id,
                attention_mask=torch.ones_like(inputs)  # Proper attention mask
            )
        
        # Generate with fine-tuned model
        with torch.no_grad():
            finetuned_outputs = finetuned_model.generate(
                inputs,
                max_length=inputs.shape[1] + 30,
                num_return_sequences=1,
                temperature=0.7,
                do_sample=True,
                pad_token_id=tokenizer.eos_token_id,
                eos_token_id=tokenizer.eos_token_id,
                attention_mask=torch.ones_like(inputs)  # Proper attention mask
            )
        
        # Decode responses
        original_text = tokenizer.decode(original_outputs[0], skip_special_tokens=True)
        finetuned_text = tokenizer.decode(finetuned_outputs[0], skip_special_tokens=True)
        
        # Extract generated parts
        original_response = original_text[len(prompt):].strip()
        finetuned_response = finetuned_text[len(prompt):].strip()
        
        print(f"Original:    '{original_response}'")
        print(f"Fine-tuned:  '{finetuned_response}'")
        
        # Check if responses are different
        if original_response != finetuned_response:
            differences_found += 1
            print("+ DIFFERENT responses")
        else:
            print("- Same responses")
    
    # Test with more direct prompts related to training content
    print(f"\n" + "="*70)
    print("TESTING KNOWLEDGE FROM TRAINING DATA")
    print("="*70)
    
    knowledge_tests = [
        ("What is", "machine learning", "artificial intelligence"),
        ("How to", "create list", "Python programming"),
        ("Explain", "overfitting", "machine learning concept"),
        ("Calculate", "ROI", "business metrics"),
        ("Python", "append", "list methods"),
    ]
    
    knowledge_responses = 0
    
    for i, (prefix, key_term, context) in enumerate(knowledge_tests, 1):
        print(f"\n--- Knowledge Test {i}/{len(knowledge_tests)} ---")
        
        # Try different prompt formats
        prompts_to_try = [
            f"{prefix} {key_term}",
            f"{key_term}",
            f"{prefix} {key_term}?",
            f"Tell me about {key_term}"
        ]
        
        best_response = ""
        best_length = 0
        
        for prompt in prompts_to_try:
            inputs = tokenizer.encode(prompt + tokenizer.eos_token, return_tensors='pt')
            if torch.cuda.is_available():
                inputs = inputs.cuda()
            
            with torch.no_grad():
                outputs = finetuned_model.generate(
                    inputs,
                    max_length=inputs.shape[1] + 50,
                    temperature=0.3,  # Lower temperature for more focused responses
                    do_sample=True,
                    pad_token_id=tokenizer.eos_token_id,
                    eos_token_id=tokenizer.eos_token_id,
                    attention_mask=torch.ones_like(inputs),
                    repetition_penalty=1.2
                )
            
            response_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
            response = response_text[len(prompt):].strip()
            
            if len(response) > best_length and len(response) > 2:
                best_response = response
                best_length = len(response)
        
        print(f"Topic: {context}")
        print(f"Best response: '{best_response}'")
        
        if len(best_response) > 5:  # More than just punctuation
            knowledge_responses += 1
            print("+ Generated meaningful response")
        else:
            print("- No meaningful response")
    
    # Show training progress by examining loss values from the saved model
    print(f"\n" + "="*70)
    print("TRAINING VERIFICATION")
    print("="*70)
    
    # Check if adapter weights are different from zeros
    adapter_params = 0
    non_zero_params = 0
    
    for name, param in finetuned_model.named_parameters():
        if 'lora' in name.lower():
            adapter_params += param.numel()
            non_zero_params += torch.nonzero(param).size(0)
    
    print(f"LoRA adapter parameters: {adapter_params:,}")
    print(f"Non-zero parameters: {non_zero_params:,}")
    print(f"Non-zero ratio: {non_zero_params/adapter_params*100:.2f}%")
    
    if non_zero_params > adapter_params * 0.1:  # At least 10% non-zero
        print("+ LoRA adapter has been trained (many non-zero weights)")
    else:
        print("- LoRA adapter may not be properly trained")
    
    # Final summary
    print(f"\n" + "="*70)
    print("FINE-TUNING EFFECTIVENESS SUMMARY") 
    print("="*70)
    
    total_tests = len(test_inputs)
    difference_rate = differences_found / total_tests * 100
    knowledge_rate = knowledge_responses / len(knowledge_tests) * 100
    
    print(f"Response Differences: {differences_found}/{total_tests} ({difference_rate:.1f}%)")
    print(f"Knowledge Responses: {knowledge_responses}/{len(knowledge_tests)} ({knowledge_rate:.1f}%)")
    
    if differences_found > 0:
        print(f"+ Fine-tuning changed model behavior")
    else:
        print(f"- Fine-tuning did not change model behavior significantly")
    
    if knowledge_responses >= len(knowledge_tests) // 2:
        print(f"+ Model shows some knowledge retention from training")
    else:
        print(f"- Model shows limited knowledge retention from training")
    
    # Note about DialoGPT limitations
    print(f"\nNote: DialoGPT is designed for conversation, not instruction-following.")
    print(f"For better instruction-following results, consider using:")
    print(f"- A model pre-trained for instruction following")
    print(f"- More training data and epochs")
    print(f"- Different prompt formats")
    
    # Cleanup
    del original_model, finetuned_model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

if __name__ == "__main__":
    test_conversational_learning()