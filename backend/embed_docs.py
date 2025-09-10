import os
import pinecone
from pinecone import ServerlessSpec
from openai import OpenAI
import markdown
from dotenv import load_dotenv
from pathlib import Path

# Load environment variables
load_dotenv()

# Initialize OpenAI client (new method)
openai_client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

# Initialize Pinecone client
pc = pinecone.Pinecone(api_key=os.getenv("PINECONE_API_KEY"))
pinecone_environment = os.getenv("PINECONE_ENVIRONMENT")
index_name = "org-knowledge-base"

# Create Pinecone index if not exists
if index_name not in pc.list_indexes().names():
    pc.create_index(
        name=index_name,
        dimension=1536,
        metric='cosine',
        spec=ServerlessSpec(cloud='aws', region=pinecone_environment)
    )

index = pc.Index(index_name)

# Function to get embeddings (new OpenAI v1.0+ style)
def get_embedding(text, model="text-embedding-ada-002"):
    response = openai_client.embeddings.create(input=[text], model=model)
    return response.data[0].embedding

# Process markdown files and upsert embeddings
docs_path = Path("chunked_docs")
for md_file in docs_path.glob("*.md"):
    with open(md_file, "r", encoding="utf-8") as file:
        markdown_content = file.read()
        # Convert markdown to plain text
        plain_text = markdown.markdown(markdown_content)

        # Get embeddings from OpenAI
        embedding = get_embedding(plain_text)

        # Upsert embeddings into Pinecone
        index.upsert([(md_file.stem, embedding)])
        print(f"✅ Embedded and stored: {md_file.stem}")

print("🎉 All documents embedded and stored successfully!")
