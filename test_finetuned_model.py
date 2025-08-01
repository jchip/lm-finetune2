import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
import json
import time

def load_training_data():
    """Load the training data to test if model learned it"""
    data = []
    with open("data/combined_training.jsonl", 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip():
                item = json.loads(line)
                # Extract question and answer from training format
                text = item['text']
                if '[INST]' in text and '[/INST]' in text:
                    question = text.split('[INST]')[1].split('[/INST]')[0].strip()
                    answer = text.split('[/INST]')[1].replace('</s>', '').strip()
                    data.append({'question': question, 'expected_answer': answer})
    return data

def test_finetuned_model():
    """Test the fine-tuned model and compare with training data"""
    print("="*80)
    print("FINE-TUNED MODEL INFERENCE TEST")
    print("="*80)
    
    # Model paths
    base_model_name = "microsoft/DialoGPT-small"
    adapter_path = "./custom_lora_adapter"
    
    print(f"Base model: {base_model_name}")
    print(f"LoRA adapter: {adapter_path}")
    print(f"CUDA Available: {torch.cuda.is_available()}")
    
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    
    # Load base model and tokenizer
    print(f"\nLoading base model...")
    tokenizer = AutoTokenizer.from_pretrained(base_model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    base_model = AutoModelForCausalLM.from_pretrained(
        base_model_name,
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        device_map="auto" if torch.cuda.is_available() else None,
    )
    
    # Load LoRA adapter
    print(f"Loading LoRA adapter...")
    model = PeftModel.from_pretrained(base_model, adapter_path)
    
    # Verify model is on GPU
    model_device = next(model.parameters()).device
    print(f"Model loaded on device: {model_device}")
    
    if torch.cuda.is_available():
        allocated = torch.cuda.memory_allocated(0) / 1e9
        print(f"GPU memory usage: {allocated:.2f} GB")
    
    # Load training data for comparison
    training_data = load_training_data()
    print(f"\nLoaded {len(training_data)} training examples for comparison")
    
    print(f"\n" + "="*80)
    print("TESTING WITH TRAINING DATA (Should show learning)")
    print("="*80)
    
    correct_responses = 0
    partial_responses = 0
    
    for i, item in enumerate(training_data[:8], 1):  # Test first 8 examples
        question = item['question']
        expected = item['expected_answer']
        
        print(f"\n--- Test {i}/8 ---")
        print(f"Question: {question}")
        print(f"Expected: {expected[:100]}..." if len(expected) > 100 else f"Expected: {expected}")
        
        # Format as instruction (same as training)
        formatted_input = f"<s>[INST] {question} [/INST]"
        
        inputs = tokenizer(formatted_input, return_tensors="pt")
        
        if torch.cuda.is_available():
            inputs = {k: v.cuda() for k, v in inputs.items()}
        
        # Generate response
        start_time = time.time()
        with torch.no_grad():
            outputs = model.generate(
                inputs['input_ids'],
                attention_mask=inputs['attention_mask'],
                max_length=inputs['input_ids'].shape[1] + 100,
                temperature=0.3,  # Lower temperature for more deterministic output
                do_sample=True,
                pad_token_id=tokenizer.eos_token_id,
                eos_token_id=tokenizer.eos_token_id,
                repetition_penalty=1.1,
                top_p=0.9,
                num_return_sequences=1
            )
        inference_time = time.time() - start_time
        
        # Decode response
        full_response = tokenizer.decode(outputs[0], skip_special_tokens=True)
        
        # Extract generated part after [/INST]
        if "[/INST]" in full_response:
            generated = full_response.split("[/INST]", 1)[1].strip()
        else:
            generated = full_response[len(formatted_input):].strip()
        
        print(f"Generated: {generated}")
        print(f"Time: {inference_time:.3f}s")
        
        # Simple similarity check
        if generated and expected:
            # Check if any key words from expected answer appear in generated
            expected_words = set(expected.lower().split())
            generated_words = set(generated.lower().split())
            common_words = expected_words.intersection(generated_words)
            
            if len(common_words) >= 3:  # At least 3 common words
                similarity = "HIGH"
                correct_responses += 1
            elif len(common_words) >= 1:
                similarity = "PARTIAL"
                partial_responses += 1
            else:
                similarity = "LOW"
            
            print(f"Similarity: {similarity} ({len(common_words)} common words)")
        else:
            print(f"Similarity: NO_RESPONSE")
    
    # Test with new questions (not in training data)
    print(f"\n" + "="*80)
    print("TESTING WITH NEW QUESTIONS (Generalization test)")
    print("="*80)
    
    new_questions = [
        "What is Python?",
        "How do you calculate profit?",
        "What is supervised learning?",
        "How do you debug code?",
        "What is a database?",
    ]
    
    for i, question in enumerate(new_questions, 1):
        print(f"\n--- New Question {i}/5 ---")
        print(f"Question: {question}")
        
        formatted_input = f"<s>[INST] {question} [/INST]"
        inputs = tokenizer(formatted_input, return_tensors="pt")
        
        if torch.cuda.is_available():
            inputs = {k: v.cuda() for k, v in inputs.items()}
        
        with torch.no_grad():
            outputs = model.generate(
                inputs['input_ids'],
                attention_mask=inputs['attention_mask'],
                max_length=inputs['input_ids'].shape[1] + 80,
                temperature=0.7,
                do_sample=True,
                pad_token_id=tokenizer.eos_token_id,
                eos_token_id=tokenizer.eos_token_id,
                repetition_penalty=1.1,
                top_p=0.9,
            )
        
        full_response = tokenizer.decode(outputs[0], skip_special_tokens=True)
        
        if "[/INST]" in full_response:
            generated = full_response.split("[/INST]", 1)[1].strip()
        else:
            generated = full_response[len(formatted_input):].strip()
        
        print(f"Generated: {generated}")
    
    # Compare with original model
    print(f"\n" + "="*80)
    print("COMPARISON WITH ORIGINAL MODEL")
    print("="*80)
    
    # Load original model for comparison
    print("Loading original model...")
    original_model = AutoModelForCausalLM.from_pretrained(
        base_model_name,
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        device_map="auto" if torch.cuda.is_available() else None,
    )
    
    test_question = "How do I create a Python list?"
    formatted_input = f"<s>[INST] {test_question} [/INST]"
    inputs = tokenizer(formatted_input, return_tensors="pt")
    
    if torch.cuda.is_available():
        inputs = {k: v.cuda() for k, v in inputs.items()}
    
    print(f"\nTest Question: {test_question}")
    
    # Original model response
    with torch.no_grad():
        outputs_orig = original_model.generate(
            inputs['input_ids'],
            max_length=inputs['input_ids'].shape[1] + 50,
            temperature=0.7,
            do_sample=True,
            pad_token_id=tokenizer.eos_token_id,
        )
    
    orig_response = tokenizer.decode(outputs_orig[0], skip_special_tokens=True)
    if "[/INST]" in orig_response:
        orig_generated = orig_response.split("[/INST]", 1)[1].strip()
    else:
        orig_generated = orig_response[len(formatted_input):].strip()
    
    # Fine-tuned model response
    with torch.no_grad():
        outputs_ft = model.generate(
            inputs['input_ids'],
            max_length=inputs['input_ids'].shape[1] + 50,
            temperature=0.7,
            do_sample=True,
            pad_token_id=tokenizer.eos_token_id,
        )
    
    ft_response = tokenizer.decode(outputs_ft[0], skip_special_tokens=True)
    if "[/INST]" in ft_response:
        ft_generated = ft_response.split("[/INST]", 1)[1].strip()
    else:
        ft_generated = ft_response[len(formatted_input):].strip()
    
    print(f"Original Model: {orig_generated}")
    print(f"Fine-tuned Model: {ft_generated}")
    
    # Summary
    print(f"\n" + "="*80)
    print("FINE-TUNING VERIFICATION SUMMARY")
    print("="*80)
    
    total_training_tests = len(training_data[:8])
    print(f"Training Data Tests:")
    print(f"  Total: {total_training_tests}")
    print(f"  High similarity: {correct_responses}")
    print(f"  Partial similarity: {partial_responses}")
    print(f"  Success rate: {(correct_responses + partial_responses)/total_training_tests*100:.1f}%")
    
    if torch.cuda.is_available():
        final_memory = torch.cuda.memory_allocated(0) / 1e9
        print(f"\nGPU memory usage: {final_memory:.2f} GB")
    
    if correct_responses > 0 or partial_responses > 0:
        print(f"\n+ Fine-tuning appears to be working - model shows similarity to training data")
    else:
        print(f"\n- Fine-tuning may not be effective - low similarity to training data")
    
    if ft_generated != orig_generated:
        print(f"+ Fine-tuned model generates different responses than original model")
    else:
        print(f"- Fine-tuned model generates same responses as original model")
    
    # Clean up
    del model, original_model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

if __name__ == "__main__":
    test_finetuned_model()