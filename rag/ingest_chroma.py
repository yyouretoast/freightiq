import json
import os

import chromadb

import config
from rag.reranker import get_embed_model
from rag.utils import format_carrier_document


def ingest_chroma(force=False):
    json_path = config.CARRIERS_JSON_PATH
    if not os.path.exists(json_path):
        raise FileNotFoundError(f"Source carriers.json not found at {json_path}. Run generate_carriers.py first.")

    with open(json_path, encoding="utf-8") as f:
        carriers = json.load(f)

    # Initialize a single client instance reused for both the idempotency check and the upsert
    os.makedirs(config.CHROMA_PATH, exist_ok=True)
    chroma_client = chromadb.PersistentClient(path=config.CHROMA_PATH)

    # Idempotency check: skip re-encoding only if collection count matches source data (unless force=True)
    if force:
        try:
            chroma_client.delete_collection(name=config.CHROMA_COLLECTION_NAME)
            print(f"Force re-ingest: deleted existing Chroma collection '{config.CHROMA_COLLECTION_NAME}'.")
        except Exception as del_e:
            print(f"Force re-ingest: no existing collection to delete ({del_e}).")
    else:
        try:
            collection = chroma_client.get_collection(name=config.CHROMA_COLLECTION_NAME)
            if collection.count() == len(carriers):
                print(f"Chroma collection already populated with {len(carriers)} documents. Skipping embedding ingestion...")
                return
            if collection.count() > 0:
                print(f"Chroma collection document count mismatch ({collection.count()} vs {len(carriers)}). Re-ingesting...")
                chroma_client.delete_collection(name=config.CHROMA_COLLECTION_NAME)
        except Exception as e:
            print(f"Collection not found ({e}). Proceeding to ingest...")

    documents = [format_carrier_document(c) for c in carriers]
    ids = [c['dot_number'] for c in carriers]
    metadatas = [{
        "dot_number": c["dot_number"],
        "carrier_name": c["carrier_name"],
        "hq_state": c["hq_state"],
        "safety_rating": c["safety_rating"]
    } for c in carriers]

    print(f"Loading ONNX embedding model '{config.EMBEDDING_MODEL_NAME}'...")
    model = get_embed_model()

    print("Generating vector embeddings...")
    embeddings = model.encode(documents, show_progress_bar=True, convert_to_numpy=True).tolist()

    collection = chroma_client.get_or_create_collection(name=config.CHROMA_COLLECTION_NAME)

    print("Upserting documents to ChromaDB...")
    batch_size = 128
    for start in range(0, len(ids), batch_size):
        end = start + batch_size
        collection.upsert(
            ids=ids[start:end],
            embeddings=embeddings[start:end],
            documents=documents[start:end],
            metadatas=metadatas[start:end],
        )

    print(f"Successfully ingested {len(carriers)} documents into ChromaDB.")

if __name__ == "__main__":
    ingest_chroma()
