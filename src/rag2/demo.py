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
from langchain_community.document_loaders import TextLoader, PyPDFLoader

load_dotenv()


embeddings_model = GoogleGenerativeAIEmbeddings(model="gemini-embedding-001")

def create_kb():
    loader = PyPDFLoader("./src/rag2/docs/scifib.pdf")
    docs = loader.load()
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    chunks = splitter.split_documents(docs)

    return Chroma.from_documents(
        documents=chunks,
        embedding=embeddings_model,
        persist_directory= tempfile.mkdtemp()
    )

def demo_basic_rag():
    vector_store = create_kb()
    retriever = vector_store.as_retriever(search_kwargs={"k": 2})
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
        if q == "":
            continue

        result = rag_chain.invoke(q)
        print(f"Answer: {result}\n")

if __name__ == "__main__":
 demo_basic_rag()