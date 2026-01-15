from fastapi import FastAPI
from pydantic import BaseModel
from rag.retrieval import get_rag_chain
from ingestion.data_ingestion import get_vector_store

app = FastAPI(title="RAG Chatbot Backend")

# Initialize vector store and RAG chain
vstore = get_vector_store()
chain = get_rag_chain()

class Query(BaseModel):
    message: str
    session_id: str

@app.post("/get")
def chat(query: Query):
    if not query.message or not query.session_id:
        return {"response": "Missing message or session_id."}

    result = chain.invoke(
        {"input": query.message},
        config={"configurable": {"session_id": query.session_id}}
    )["answer"]

    return {"response": result}
