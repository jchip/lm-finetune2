# DialoGPT Fine-Tune Usage Guide

This guide provides step-by-step instructions for setting up and using the DialoGPT fine-tuning pipeline.

## Prerequisites

- Python 3.8+
- NVIDIA GPU with CUDA support (recommended: RTX 4090 with 16GB+ VRAM)
- Git

## 1. Setup Project

### Clone and Install Dependencies

```bash
# Clone the repository
git clone <your-repo-url>
cd lm-finetune2
```

### Option A: Automated Setup (Recommended)

```bash
# Run the automated setup script
python setup.py
```

This will automatically:
- Install all required Python packages (core and optional)
- Check CUDA availability and GPU information
- Create sample training data
- Set up llama.cpp for GGUF conversion
- Provide a setup summary

### Option B: Manual Setup

Or you can manually do the setup yourself:

```bash
# Install PyTorch with CUDA support
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

# Install core ML/AI dependencies
pip install transformers>=4.35.0 datasets>=2.14.0 peft>=0.6.0 accelerate>=0.23.0

# Install quantization and optimization libraries
pip install bitsandbytes>=0.41.0 scipy>=1.11.0

# Install tokenizer and model utilities
pip install tokenizers>=0.14.0 safetensors>=0.3.0 huggingface-hub>=0.17.0

# Install optional dependencies
pip install tiktoken sentencepiece protobuf trl psutil

# Create required directories
mkdir -p dialogpt_data dialogpt_logs

# Create sample training data (optional)
cat > dialogpt_data/sample_training.jsonl << 'EOF'
{"text": "User: What is machine learning? Bot: Machine learning is a subset of artificial intelligence that enables computers to learn from data."}
{"text": "User: Explain neural networks briefly. Bot: Neural networks are computational models inspired by the human brain, consisting of interconnected nodes."}
EOF
```

### Verify CUDA Installation

```bash
python -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}'); print(f'GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else \"None\"}')"
```

Expected output:
```
CUDA available: True
GPU: NVIDIA GeForce RTX 4090 Laptop GPU
```

## 2. Verify Conversation with Original Model

### Test Original Model Responses

```bash
# Test the original DialoGPT model with default prompts
python dialogpt_tester_clean.py
```

This will:
- Load the original `microsoft/DialoGPT-medium` model
- Test with 8 default prompts from `dialogpt_data/test_prompts.json`
- Show GPU memory usage and generation speed
- Save results to `dialogpt_logs/original_responses_YYYYMMDD_HHMMSS.json`

### Custom Test Prompts

Create your own test prompts file:

```bash
# Create custom test prompts
cat > dialogpt_data/custom_test_prompts.json << 'EOF'
[
  "What is machine learning?",
  "How do I write clean Python code?",
  "Explain the concept of recursion."
]
EOF

# Test with custom prompts (modify the script to use your file)
```

## 3. Prepare Data for Fine-Tuning

### Data Format Requirements

Training data must be in JSONL format with conversational structure:

```json
{"text": "User: Your question here Bot: The response here"}
```

### Create Training Data

#### Option A: Use Provided Sample Data

The project includes sample data in `dialogpt_data/training_data.jsonl` with 13 examples.

#### Option B: Create Custom Training Data

```bash
# Create your custom training data file
cat > dialogpt_data/my_training_data.jsonl << 'EOF'
{"text": "User: What is Python? Bot: Python is a high-level programming language known for its simplicity and readability. It's widely used for web development, data science, automation, and AI applications."}
{"text": "User: How do I create a function in Python? Bot: To create a function in Python, use the 'def' keyword followed by the function name and parameters. For example: def my_function(param1, param2): return param1 + param2"}
{"text": "User: What are Python decorators? Bot: Decorators are a way to modify or extend the behavior of functions or classes without permanently modifying their code. They use the @decorator_name syntax above the function definition."}
EOF
```

#### Option C: Convert from Instruction Format

If you have data in instruction format (e.g., `<s>[INST]...[/INST]...`), convert it:

```bash
# Convert instruction format to DialoGPT format
python convert_to_dialogpt.py
```

### Data Storage Locations

- **Training Data**: Place JSONL files in `dialogpt_data/` directory
- **Test Prompts**: Place JSON files in `dialogpt_data/` directory
- **Logs**: Results saved automatically in `dialogpt_logs/` directory

## 4. Start Fine-Tuning a Model

### Basic Fine-Tuning

```bash
# Fine-tune with default settings (2 epochs, batch size 1)
python dialogpt_finetune_pipeline.py --data_path "dialogpt_data/training_data.jsonl"
```

### Custom Fine-Tuning Parameters

```bash
# Fine-tune with custom parameters
python dialogpt_finetune_pipeline.py \
  --data_path "dialogpt_data/my_training_data.jsonl" \
  --epochs 3 \
  --batch_size 2 \
  --learning_rate 1e-4
```

### Fine-Tuning Parameters

- `--data_path`: Path to your JSONL training data file
- `--epochs`: Number of training epochs (default: 3)
- `--batch_size`: Training batch size per device (default: 1)
- `--learning_rate`: Learning rate (default: 2e-4)

### Monitor Training Progress

During training, you'll see:
```
================================================================================
STARTING DIALOGPT FINE-TUNING
================================================================================
GPU: NVIDIA GeForce RTX 4090 Laptop GPU
Initial GPU memory: 0.51 GB / 17.2 GB
Trainable parameters: 25,165,824 (10.9897%)
Training on 13 samples for 2 epochs
Starting training...
100%|██████████| 4/4 [00:09<00:00,  2.50s/it]
Training completed successfully!
Final loss: 10.4095
+ Model saved to: ./mistral_lora_adapter
```

### Training Output Files

After successful training:
- **Model weights**: Saved to `./dialogpt_lora_adapter/`
- **Training logs**: `dialogpt_logs/training_results_YYYYMMDD_HHMMSS.json`
- **GPU monitoring**: Included in training results JSON

## 5. Verify Conversation with Fine-Tuned Model

### Test Fine-Tuned Model Only

```bash
# Test only the fine-tuned model
python dialogpt_conversation_tester.py --test_type finetuned
```

### Compare Original vs Fine-Tuned

```bash
# Run side-by-side comparison
python dialogpt_conversation_tester.py --test_type compare
```

### Custom Adapter Path

```bash
# Test with custom adapter path
python dialogpt_conversation_tester.py --test_type finetuned --adapter_path "./my_dialogpt_adapter"
```

### Expected Comparison Output

```
--- ORIGINAL MODEL RESPONSE 1 ---
Prompt: Explain how to implement a binary search algorithm in Python.
Response: The article says so.
Time: 0.62s, Tokens/sec: 9.8

--- FINE-TUNED MODEL RESPONSE 1 ---
Prompt: Explain how to implement a binary search algorithm in Python.
Response: :D
Time: 0.12s, Tokens/sec: 25.2
Similarity: 0.00 (0=different, 1=identical)
```

## Configuration Customization

### Model Configuration

Edit `dialogpt_config.py` to customize:

```python
# Change base model
model_name: str = "microsoft/DialoGPT-medium"  # or DialoGPT-small, DialoGPT-large

# Adjust LoRA parameters
lora_r: int = 64          # LoRA rank
lora_alpha: int = 16      # LoRA alpha
lora_dropout: float = 0.1 # LoRA dropout

# Training parameters
num_train_epochs: int = 3
per_device_train_batch_size: int = 1
learning_rate: float = 2e-4
```

## Troubleshooting

### Common Issues

1. **CUDA Out of Memory**
   ```bash
   # Reduce batch size
   python dialogpt_finetune_pipeline.py --batch_size 1
   ```

2. **Model Loading Errors**
   ```bash
   # Install missing dependencies
   pip install tiktoken sentencepiece
   ```

3. **Wandb Errors**
   - Wandb is automatically disabled in the pipeline
   - If you see wandb errors, ensure `os.environ['WANDB_DISABLED'] = 'true'` is set

4. **Low GPU Utilization**
   - This is normal for small models like DialoGPT-medium
   - For larger models, GPU utilization will be higher

### Performance Tips

1. **Increase batch size** if you have more GPU memory
2. **Use gradient accumulation** for effective larger batches
3. **Monitor GPU memory** usage during training
4. **Adjust LoRA rank** (r) based on your dataset complexity

## File Structure

```
lm-finetune2/
├── dialogpt_config.py             # Configuration settings
├── dialogpt_model_loader.py       # Model loading utilities
├── dialogpt_finetune_pipeline.py  # Fine-tuning pipeline
├── dialogpt_tester_clean.py       # Original model tester
├── dialogpt_conversation_tester.py     # Fine-tuned model tester
├── convert_to_dialogpt.py         # Data format converter
├── dialogpt_data/                 # Training data directory
│   ├── training_data.jsonl
│   ├── test_prompts.json
│   └── sample_data.json
├── dialogpt_logs/                 # Results and logs directory
├── dialogpt_lora_adapter/         # Fine-tuned model weights
└── USAGE.md                       # This file
```

## Next Steps

1. **Scale Up**: Try with larger models (DialoGPT-large) or other architectures
2. **More Data**: Expand your training dataset for better results
3. **Evaluation**: Implement automated evaluation metrics
4. **Deployment**: Convert to GGUF format for efficient inference