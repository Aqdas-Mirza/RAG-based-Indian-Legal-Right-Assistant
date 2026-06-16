# es_client.py
import os
from dotenv import load_dotenv
from elasticsearch import Elasticsearch

load_dotenv()

es = Elasticsearch(
    cloud_id=os.environ["ELASTIC_CLOUD_ID"],
    api_key=os.environ["ELASTIC_API_KEY"],
)

def test_connection():
    info = es.info()
    print(info)

if __name__ == "__main__":
    test_connection()