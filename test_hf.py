# test_hf.py
from huggingface_hub import InferenceClient
import os
from dotenv import load_dotenv

load_dotenv()

HF_TOKEN = os.getenv("HF_TOKEN")
if not HF_TOKEN:
    raise RuntimeError("Set HF_TOKEN in your environment or .env file before running this script.")

client = InferenceClient("mistralai/Mistral-7B-Instruct-v0.3", token=HF_TOKEN)

out = client.text_generation(
    "Say 'Hello from Hugging Face' and nothing else.",
    max_new_tokens=20,
    temperature=0.2,
)

print(repr(out))
