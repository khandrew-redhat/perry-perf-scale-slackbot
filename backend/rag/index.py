# backend/rag/index.py

import os

from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from rag.loader import load_from_mcp, load_from_confluence

def create_vectorstore():
    # Confluence configuration
    confluence_url = "https://spaces.redhat.com/spaces/PerfScale/pages/103427457/PerfScaleEng+Home"
        confluence_token = os.environ.get("CONFLUENCE_TOKEN")    
    # Load documents from Confluence (main page and all subpages)
    print("Loading Confluence pages...")
    confluence_docs = load_from_confluence(confluence_url, confluence_token)
    print(f"Loaded {len(confluence_docs)} Confluence documents")
    
    # Optionally load from other URLs (only if MCP server is running)
    urls = [
        "https://www.redhat.com/en/blog/red-hat-performance-and-scale-engineering"
    ]
    web_docs = load_from_mcp(urls)
    if web_docs:
        print(f"Loaded {len(web_docs)} web documents")
    else:
        print("Skipping web documents (MCP server not available)")
    
    # Combine all documents
    docs = confluence_docs + web_docs
    print(f"Total documents: {len(docs)}")

    # Use HuggingFace embeddings (local, no external service needed)
    embeddings = HuggingFaceEmbeddings(
        model_name="all-MiniLM-L6-v2",
        model_kwargs={'device': 'cpu'}
    )

    vectordb = Chroma.from_documents(
        docs,
        embedding=embeddings,
        persist_directory="chroma_db"
    )
    
    print("Vectorstore created successfully!")

if __name__ == "__main__":
    create_vectorstore()
