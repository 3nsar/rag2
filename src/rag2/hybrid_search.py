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
from langchain_community.retrievers import BM25Retriever
load_dotenv()


embeddings_model = GoogleGenerativeAIEmbeddings(model="gemini-embedding-001")

loader = PyPDFLoader("./src/rag2/docs/scifib.pdf")
docs = loader.load()
chunks = splitter.split_documents(docs)

bm25_retriever = BM25Retriever.from_documents(chunks)
bm25_retriever.k = 4 


# the 3 retrievers
bm25_retriever = BM25Retriever.from_documents(chunks)
bm25_retriever.k = 4

vector_store = Chroma.from_documents(
    chunks,
    embeddings_model,
    collection_name="hybrid_test",
)
vector_retriever = vector_store.as_retriever(search_kwargs={"k": 4})

hybrid_retriever = EnsembleRetriever(
    retrievers=[bm25_retriever, vector_retriever],
    weights=[0.5, 0.5],
)
