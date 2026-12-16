from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_google_genai.embeddings import GoogleGenerativeAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.retrievers import BM25Retriever
from langchain_classic.retrievers import EnsembleRetriever
import re

load_dotenv()



embeddings_model = GoogleGenerativeAIEmbeddings(model="gemini-embedding-001")


 # the 3 retrievers 
 #------------------------ 1 -------------------------------------
loader = PyPDFLoader("./src/rag2/docs/scifib.pdf")
docs = loader.load()
splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
chunks = splitter.split_documents(docs)

vector_store = Chroma.from_documents(
    chunks,
    embeddings_model,
    collection_name="hybrid_test",
)
vector_retriever = vector_store.as_retriever(search_kwargs={"k": 2})

#------------------------ 2 -------------------------------------
def preprocess(text):
    return re.findall(r"\w+", text.lower())

bm25_retriever = BM25Retriever.from_documents(chunks, preprocess_func=preprocess)
bm25_retriever.k = 2

#------------------------ 3 -------------------------------------
hybrid_retriever = EnsembleRetriever(
    retrievers=[bm25_retriever, vector_retriever],
    weights=[0.5, 0.5],
)


#for testing
def show(name, retriever, query):
    print(f"\n[{name}]")
    for d in retriever.invoke(query):
        page = d.metadata.get("page")
        print(f"  S.{page}: {d.page_content[:400]!r}")

if __name__ == "__main__":
    while True:
        q = input("\Question: ").strip()
        if q.lower()=="exit":
            break
        if not q:
            continue
        print(f"\n===== {q} =====")
        show("BM25", bm25_retriever, q)
        show("VECTOR", vector_retriever, q)
        show("HYBRID", hybrid_retriever, q)
