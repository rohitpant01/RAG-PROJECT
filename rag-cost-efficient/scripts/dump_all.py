from app.config.settings import get_settings
from app.retrieval.vector_store import ChromaVectorStore
import os

vs = ChromaVectorStore(get_settings())
res = vs._collection.get(include=['metadatas', 'documents'])
os.makedirs('data', exist_ok=True)
with open('data/chunks_map.txt', 'w', encoding='utf-8') as f:
    for cid, doc, meta in zip(res['ids'], res['documents'], res['metadatas']):
        first_line = doc.split('\n')[0].strip()
        if not first_line:
            first_line = doc[:60].replace('\n', ' ').strip()
        f.write(f"{cid} | {meta.get('filename')} | {first_line}\n")
print(f"Wrote {len(res['ids'])} chunks to data/chunks_map.txt")
