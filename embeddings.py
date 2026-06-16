# embeddings.py
from sentence_transformers import SentenceTransformer

embed_model = SentenceTransformer("BAAI/bge-m3")

def embed_text(text: str):
    # normalize for cosine similarity
    vec = embed_model.encode(text, normalize_embeddings=True)
    return vec.tolist()

if __name__ == "__main__":
    v = embed_text("test")
    print(len(v))  # should be 1024