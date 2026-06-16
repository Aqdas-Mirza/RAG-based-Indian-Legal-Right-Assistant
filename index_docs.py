# index_docs.py
from es_client import es
from embeddings import embed_text

def index_sample_docs():
    docs = [
        {
            "text": "Article 21 of the Constitution of India guarantees the right to life and personal liberty.",
            "source": "Constitution of India",
            "section": "Article 21"
        },
        {
            "text": "Section 24 of the Hindu Marriage Act, 1955 provides for maintenance pendente lite and expenses of proceedings.",
            "source": "Hindu Marriage Act, 1955",
            "section": "Section 24"
        }
    ]

    actions = []
    for doc in docs:
        vec = embed_text(doc["text"])
        body = {
            "text": doc["text"],
            "source": doc["source"],
            "section": doc["section"],
            "embedding": vec
        }
        actions.append({"index": {"_index": "indian_law"}})
        actions.append(body)

    resp = es.bulk(body=actions, refresh=True)
    print(resp)

if __name__ == "__main__":
    index_sample_docs()