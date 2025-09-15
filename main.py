from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import SentenceTransformerEmbeddings
from langchain_community.llms import Ollama
from langchain.chains import RetrievalQA

app = FastAPI()

# Enable CORS for frontend access
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # For local testing only; restrict in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Input data format from frontend
class QuestionRequest(BaseModel):
    question: str

# Load Chroma DB + embedding model once
embedding_model = SentenceTransformerEmbeddings(model_name="all-MiniLM-L6-v2")
vectordb = Chroma(persist_directory="db", embedding_function=embedding_model)
retriever = vectordb.as_retriever()

# Connect to local LLaMA 3.2 via Ollama
llm = Ollama(model="llama3.2")

# QA Chain with retrieval
qa_chain = RetrievalQA.from_chain_type(llm=llm, retriever=retriever, return_source_documents=True )

# Route for answering questions
@app.post("/ask")
def ask_question(data: QuestionRequest):
    result = qa_chain(data.question)  

    answer = result["result"]
    sources = []

    for doc in result["source_documents"]:
        source = doc.metadata.get("source", "Unknown source")
        if source not in sources:
            sources.append(source)

    return {
        "answer": answer,
        "sources": sources,
       
    }

#Qdrant, in collection, to optimise 
