"""See embeddings and vector search in action:   python -m rag.demo"""

import numpy as np

from rag.chunkers import chunk_corpus
from rag.embed import FastEmbedder
from rag.index import VectorIndex

emb = FastEmbedder()

print("1) A text becomes 384 numbers")
v = emb.embed_documents(["The Trail Runner runs about half a size small."])[0]
print(f"   shape {v.shape}, length {np.linalg.norm(v):.2f}, first 6: {np.round(v[:6], 3)}\n")

print("2) Similar MEANING -> high similarity, even with different words")
q = "Do the trail runners run small?"
texts = ["Most customers order half a size up from their usual sneaker size.",
         "The Trail Runner fits half a size small because of its snug toe box.",
         "Standard shipping takes 3-5 business days.",
         "Wool coats should be dry cleaned only."]
qv, tv = emb.embed_query(q), emb.embed_documents(texts)
print(f'   question: "{q}"')
for t, s in sorted(zip(texts, tv @ qv), key=lambda x: -x[1]):
    print(f"   {s:.3f}  {t}")

print("\n3) Search the knowledge base (heading chunks)")
index = VectorIndex(chunk_corpus("heading"), emb)
for question in ["do the shoes fit big or small?", "how do I wash my linen dress",
                 "I received the wrong item", "can I pay with apple pay"]:
    print(f'\n   Q: "{question}"')
    for h in index.search(question, k=3):
        print(f"   #{h.rank} {h.score:.3f}  [{h.chunk.citation}]")
