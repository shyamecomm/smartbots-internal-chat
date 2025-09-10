from fastapi.middleware.cors import CORSMiddleware
from fastapi import FastAPI
import os
from dotenv import load_dotenv
import pinecone
from pinecone import ServerlessSpec
from openai import OpenAI

# Load environment variables
load_dotenv()

# OpenAI and Pinecone initialization
openai_client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
pc = pinecone.Pinecone(api_key=os.environ["PINECONE_API_KEY"])
index_name = "org-knowledge-base"
index = pc.Index(index_name)

app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],  # allow your frontend origin
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def get_embedding(text, model="text-embedding-ada-002"):
    response = openai_client.embeddings.create(input=[text], model=model)
    return response.data[0].embedding

@app.get("/")
async def root():
    return {"status": "Chatbot API is running 🚀"}

@app.get("/search/")
async def semantic_search(query: str, top_k: int = 3):
    print(f"🔍 Received query: {query}")
    query_embedding = get_embedding(query)
    
    results = index.query(
        vector=query_embedding,
        top_k=top_k
    )
    
    matches = [{"id": match.id, "score": match.score} for match in results.matches]

    return {"query": query, "matches": matches}
