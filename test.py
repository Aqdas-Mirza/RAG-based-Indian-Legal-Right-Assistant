from transformers import AutoTokenizer, AutoModelForCausalLM
import torch

model_id = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"

print("Downloading and loading tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(model_id)

print("Downloading and loading model (this can take 10–20 minutes the first time)...")
model = AutoModelForCausalLM.from_pretrained(
    model_id,
    torch_dtype=torch.float32,  # CPU-friendly
)

print("Model loaded successfully!")