# retrieval.py
from es_client import es
from embeddings import embed_text

def retrieve_docs(question: str, k: int = 5):
    query_vec = embed_text(question)

    resp = es.search(
        index="indian_law",
        knn={
            "field": "embedding",
            "query_vector": query_vec,
            "k": k,
            "num_candidates": 50
        },
        _source=["text", "source", "section"]
    )
    hits = resp["hits"]["hits"]
    return [h["_source"] for h in hits]

if __name__ == "__main__":
    docs = retrieve_docs("What does Article 21 guarantee?")
    for d in docs:
        print(d["source"], d["section"])
        print(d["text"])
        print("-----")