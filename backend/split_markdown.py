import os
import tiktoken
from pathlib import Path

# Configure your token limit (use ~6000 tokens safely)
TOKEN_LIMIT = 6000  

def num_tokens_from_string(string: str, encoding_name="cl100k_base") -> int:
    encoding = tiktoken.get_encoding(encoding_name)
    return len(encoding.encode(string))

def split_text(text, token_limit):
    words = text.split()
    chunks, current_chunk = [], []

    current_tokens = 0
    for word in words:
        word_tokens = num_tokens_from_string(word)
        if current_tokens + word_tokens > token_limit:
            chunks.append(" ".join(current_chunk))
            current_chunk = [word]
            current_tokens = word_tokens
        else:
            current_chunk.append(word)
            current_tokens += word_tokens

    if current_chunk:
        chunks.append(" ".join(current_chunk))

    return chunks

# Path for your markdown files
docs_path = Path("docs")

# Path for chunked files
chunked_docs_path = Path("chunked_docs")
chunked_docs_path.mkdir(exist_ok=True)

# Process and split markdown files
for md_file in docs_path.glob("*.md"):
    with open(md_file, "r", encoding="utf-8") as file:
        content = file.read()
    
    chunks = split_text(content, TOKEN_LIMIT)
    
    for i, chunk in enumerate(chunks):
        chunk_filename = f"{md_file.stem}_part{i+1}.md"
        with open(chunked_docs_path / chunk_filename, "w", encoding="utf-8") as chunk_file:
            chunk_file.write(chunk)
        print(f"✅ Created chunk: {chunk_filename}")

print("🎉 Splitting complete!")
