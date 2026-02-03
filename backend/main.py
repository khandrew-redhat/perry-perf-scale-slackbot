# backend/main.py

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from rag.qa import get_qa_chain, create_llm_for_model
from models import get_available_models
from langchain_core.prompts import ChatPromptTemplate

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
    allow_methods=["*"],
    allow_headers=["*"],
)

retriever, _ = get_qa_chain()  # Get retriever, but we'll create LLM per request

# Create prompt template for QA
prompt = ChatPromptTemplate.from_messages([
    ("system", "Use the following pieces of context to answer the question. If you don't know the answer, just say that you don't know, don't try to make up an answer.\n\nContext: {context}"),
    ("human", "{question}")
])

class Question(BaseModel):
    question: str
    model_id: str = None  # Optional model ID

@app.get("/models")
def get_models():
    """Get list of available models from models.corp."""
    try:
        models = get_available_models()
        return {"models": models}
    except Exception as e:
        return {"models": [], "error": str(e)}

@app.post("/ask")
def ask(q: Question):
    query = q.question
    model_id = q.model_id

    # Get top docs with scores
    results_with_scores = retriever.vectorstore.similarity_search_with_score(query, k=4)
    

    # Accept all results and let the LLM handle relevance
    relevant_docs = [doc for doc, score in results_with_scores]

    if not relevant_docs:
        return {
            "answer": "❌ Sorry, I couldn't find any relevant information from Perf & Scale resources.",
            "sources": []
        }

    # Format context from documents
    context = "\n\n".join([doc.page_content for doc in relevant_docs])
    
    # Create LLM for the selected model (or use default)
    llm = create_llm_for_model(model_id)
    
    # Create chain using LCEL (LangChain Expression Language)
    chain = prompt | llm
    response = chain.invoke({"context": context, "question": query})
    
    # Extract answer from response
    answer = response.content if hasattr(response, 'content') else str(response)

    return {
        "answer": answer,
        "sources": [{"source": doc.metadata.get("source")} for doc in relevant_docs]
    }
