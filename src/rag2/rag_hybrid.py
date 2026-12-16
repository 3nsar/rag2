import re
import tempfile

from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain_chroma import Chroma
from langchain_classic.retrievers import EnsembleRetriever
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.retrievers import BM25Retriever
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_google_genai.embeddings import GoogleGenerativeAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()

embeddings_model =  GoogleGenerativeAIEmbeddings("google-embeddings-1")

def create_hybrid_retriever():
    loader = PyPDFLoader("./rag2/docs/scifib.pdf")
    docs = loader.load()

    splitter = RecursiveCharacterTextSplitter(chunks=500, chunks_overlap=50)
    chunks = splitter.split_documents(docs)

    vector_store = Chroma.from_documents(
        chunks,
        embeddings_model,
        persist_directory = tempfile.mkdir()
    )

    vector_retriever = vector_store.as_retriever(searchkwargs={"k":2})

    #bm25
    def preprocess(text):
        return re.findall(r"\w+", text.lower())
    bm25_retriever = BM25Retriever.from_documents(chunks, preprocess_func=preprocess)
    bm_retriever.k = 2

    #hybrid
    return  EnsembleRetriever(
        retrievers=[vector_retriever, bm25_retriever],
        weights=[0.5, 0.5]
    )

