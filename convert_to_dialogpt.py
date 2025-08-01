import json
import re

def convert_instruction_to_dialogpt(text):
    """Convert instruction format to DialoGPT format"""
    # Extract instruction and response from instruction format
    pattern = r'<s>\[INST\]\s*(.*?)\s*\[/INST\]\s*(.*?)</s>'
    match = re.search(pattern, text, re.DOTALL)
    
    if match:
        instruction = match.group(1).strip()
        response = match.group(2).strip()
        
        # Convert to DialoGPT format
        dialogpt_text = f"User: {instruction} Bot: {response}"
        return dialogpt_text
    else:
        # If no match, return as is
        return text

def main():
    input_file = "dialogpt_data/training_data.jsonl"
    output_file = "dialogpt_data/dialogpt_training_data.jsonl"
    
    print(f"Converting {input_file} to DialoGPT format...")
    
    converted_count = 0
    
    with open(input_file, 'r', encoding='utf-8') as infile, \
         open(output_file, 'w', encoding='utf-8') as outfile:
        
        for line in infile:
            if line.strip():
                data = json.loads(line)
                original_text = data['text']
                converted_text = convert_instruction_to_dialogpt(original_text)
                
                # Write converted data
                converted_data = {"text": converted_text}
                outfile.write(json.dumps(converted_data, ensure_ascii=False) + '\n')
                converted_count += 1
                
                print(f"Converted sample {converted_count}:")
                print(f"  Original: {original_text[:100]}...")
                print(f"  Converted: {converted_text[:100]}...")
                print()
    
    print(f"Conversion completed! {converted_count} samples converted.")
    print(f"Output saved to: {output_file}")

if __name__ == "__main__":
    main()