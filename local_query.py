
from langchain.vectorstores import Chroma
from langchain.embeddings import SentenceTransformerEmbeddings
from langchain.llms import Ollama
from langchain.chains import RetrievalQA

embedding_model = SentenceTransformerEmbeddings(model_name="all-MiniLM-L6-v2")
vectordb = Chroma(persist_directory="db", embedding_function=embedding_model)
retriever = vectordb.as_retriever()
llm = Ollama(model="llama3.2")

qa_chain = RetrievalQA.from_chain_type(
    llm=llm,
    retriever=retriever,
    return_source_documents=True
)

while True:
    query = input("\nAsk a question (or type 'exit'): ")
    if query.lower() == "exit":
        break

    result = qa_chain(query)

    print("\n Response:")
    print(result["result"])
    print("\n Sources:")
    for doc in result["source_documents"]:
        print("-", doc.metadata.get("source", "No source"))
