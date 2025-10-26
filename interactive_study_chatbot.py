from transformers import pipeline
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np

documents = [
    "Newton's first law states that objects at rest stay at rest.",
    "The mitochondria is the powerhouse of the cell.",
    "The capital of Japan is Tokyo."
]

embedder = SentenceTransformer('all-MiniLM-L6-v2')
doc_embeddings = embedder.encode(documents)
index = faiss.IndexFlatL2(doc_embeddings.shape[1])
index.add(np.array(doc_embeddings))

def answer_query(query):
    query_embedding = embedder.encode([query])
    D, I = index.search(np.array(query_embedding), k=1)
    context = documents[I[0][0]]
    generator = pipeline("text-generation", model="gpt2")
    prompt = f"Context: {context}\nQ: {query}\nA:"
    answer = generator(prompt, max_length=50)[0]['generated_text']
    return answer

if __name__ == "__main__":
    query = "What is Newton's first law?"
    response = answer_query(query)
    print("Chatbot Response:", response)
