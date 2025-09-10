from fastapi.middleware.cors import CORSMiddleware
from fastapi import FastAPI
import os
from dotenv import load_dotenv
from pinecone import Pinecone
from openai import OpenAI
import tiktoken

# Load environment variables
load_dotenv()

openai_client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
pc = Pinecone(api_key=os.getenv("PINECONE_API_KEY"))
index = pc.Index("org-knowledge-base")

app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],  # allow your frontend origin
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# Function to get embeddings
def get_embedding(text, model="text-embedding-ada-002"):
    response = openai_client.embeddings.create(input=[text], model=model)
    return response.data[0].embedding

# Retrieve content from docs
def retrieve_document(doc_id):
    doc_path = os.path.join("chunked_docs", f"{doc_id}.md")
    if not os.path.exists(doc_path):
        return ""
    with open(doc_path, "r", encoding="utf-8") as file:
        return file.read()

# Count tokens clearly
def num_tokens(text, model_name='gpt-4'):
    encoding = tiktoken.encoding_for_model(model_name)
    return len(encoding.encode(text))

@app.get("/")
async def root():
    return {"status": "Intelligent Chatbot API is running 🚀"}

@app.get("/ask/")
async def ask(query: str, top_k: int = 5):
    max_context_tokens = 6000  # safely within GPT-4 limit (8192 tokens)

    query_embedding = get_embedding(query)
    results = index.query(vector=query_embedding, top_k=top_k)

    context_texts = []
    total_tokens = 0

    # Dynamically control the length of context
    for match in results.matches:
        doc_content = retrieve_document(match.id)
        doc_tokens = num_tokens(doc_content)

        if total_tokens + doc_tokens > max_context_tokens:
            break  # Stop adding more context if we exceed the token limit
        context_texts.append(doc_content)
        total_tokens += doc_tokens

    combined_context = "\n\n---\n\n".join(context_texts)

    prompt = f"""
    You are an intelligent assistant for an organization. 
    Clearly answer based ONLY on the context provided.
    If the answer isn't available in the provided context, politely respond:
    'Sorry, I don't have information on that.'

    Context:
    {combined_context}

    User question:
    {query}
    """

    completion = openai_client.chat.completions.create(
        model="gpt-4",
        messages=[{"role": "user", "content": prompt}],
        max_tokens=500,
        temperature=0.2,
    )

    response_text = completion.choices[0].message.content.strip()
    print("🧪 FINAL RESPONSE:", response_text)

    return {
        "question": query,
        "answer": response_text
    }

# allowed_origin = os.getenv("ALLOWED_ORIGIN", "http://localhost:3000")
# app.add_middleware(
#     CORSMiddleware,
#     allow_origins=[allowed_origin],
#     allow_credentials=True,
#     allow_methods=["*"],
#     allow_headers=["*"],
# )
