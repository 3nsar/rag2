import tempfile

from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_google_genai.embeddings import GoogleGenerativeAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter


load_dotenv()

KNOWLEDGE_BASE = """
LangChain is an open-source framework for building applications powered by large
language models (LLMs). It provides abstractions for prompts, models, output
parsers, retrievers and vector stores, so that developers can combine them into
chains and agents.

The main functionality of LangChain is to connect LLMs with external data and
tools. A typical use case is Retrieval-Augmented Generation (RAG): documents are
split into chunks, embedded, stored in a vector database, and the most relevant
chunks are retrieved to give the LLM context for answering a question.

LangGraph is a related library for building stateful, multi-step agent
workflows as graphs.
"""

embeddings_model = GoogleGenerativeAIEmbeddings(model="gemini-embedding-001")

def create_kb():
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    doc = Document(page_content=KNOWLEDGE_BASE, metadata={"source": "demo"})
    chunks = splitter.split_documents([doc])

    return Chroma.from_documents(
        documents=chunks,
        embedding=embeddings_model,
        persist_directory= tempfile.mkdtemp()
    )

def demo_basic_rag():
    vector_store = create_kb()
    retriever = vector_store.as_retriever(search_type="similarity", search_kwargs={"k": 2})
    llm = init_chat_model(model="gemini-3.5-flash-lite", model_provider="google_genai")

    prompt = ChatPromptTemplate.from_template(
        """Answer the question correctly.
           Context: {context}
           Question: {question}
           If you do not know the answer, just answer with "I don't know".
        """
    )

    def format_docs(docs) -> str:         
        return "\n\n".join(doc.page_content for doc in docs)

    rag_chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )


    print("===== RAG =====")
    while True:
        q = input("Question: ").strip()

        if q.lower() in ("exit"):
            break
        if not q:
            continue

        result = rag_chain.invoke(q)
        print(f"Answer: {result}\n")

if __name__ == "__main__":
 demo_basic_rag()