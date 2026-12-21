import os
import re
from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain_chroma import Chroma
from langchain_classic.retrievers import EnsembleRetriever
from langchain_community.document_loaders import DirectoryLoader, PyPDFLoader
from langchain_community.retrievers import BM25Retriever
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_google_genai.embeddings import GoogleGenerativeAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langsmith import traceable
from langsmith.run_trees import RunTree
import tempfile
from langsmith import Client

load_dotenv()

os.environ["LANGSMITH_TRACING"] ="true"
print(list(Client().list_projects(limit=1)))
embeddings_model = GoogleGenerativeAIEmbeddings(model="gemini-embedding-001")


def create_hybrid_retriever():
    #loader = PyPDFLoader("./src/rag2/docs/scifib.pdf")
    #docs = loader.load()
    loader = DirectoryLoader(
        path="./src/rag2/docs",
        glob="*.pdf",
        loader_cls=PyPDFLoader,
    )
    docs = loader.load()
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    chunks = splitter.split_documents(docs)

    # Vector retriever
    vector_store = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings_model,
        persist_directory=tempfile.mkdtemp(),
    )
    vector_retriever = vector_store.as_retriever(search_kwargs={"k": 4})

    # BM25 retriever
    def preprocess(text):
       return re.findall(r"\w+", text.lower())
    bm25_retriever = BM25Retriever.from_documents(chunks, preprocess_func=preprocess)
    bm25_retriever.k = 4

    # Hybrid
    return EnsembleRetriever(
        retrievers=[bm25_retriever, vector_retriever],
        weights=[0.5, 0.5],
    )

@traceable(name ="basic_chaining")
def build_rag_chain():
    retriever = create_hybrid_retriever()
    llm = init_chat_model(model="gemini-3.5-flash-lite", model_provider="google_genai")

    prompt = ChatPromptTemplate.from_template(
        """Answer the question using only the context below.
            If the context does not contain the answer, say "I don't know."
            For every claim, cite the exact source from the context and cite its document page. Do not invent sources

            Context:
            {context}

            Question: {question}
        """
    )

    def format_docs(docs) -> str:
        return "\n\n".join(doc.page_content for doc in docs)

    return (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )


def demo_basic_rag():
    rag_chain = build_rag_chain()
    print("===== RAG =====")
    while True:
        q = input("Question: ").strip()
        if q.lower() == "exit":
            break
        if q == "":
            continue
        print(f"Answer: {rag_chain.invoke(q)}\n")

if __name__ == "__main__":
    build_rag_chain()
    demo_basic_rag()