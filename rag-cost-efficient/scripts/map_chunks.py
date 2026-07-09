from app.config.settings import get_settings
from app.retrieval.vector_store import ChromaVectorStore

vs = ChromaVectorStore(get_settings())
res = vs._collection.get(include=['metadatas', 'documents'])
for cid, doc, meta in zip(res['ids'], res['documents'], res['metadatas']):
    first_line = doc.split('\n')[0].strip()
    if not first_line:
        first_line = doc[:60].replace('\n', ' ').strip()
    print(f"{cid} | {meta.get('filename')} | {first_line}")
