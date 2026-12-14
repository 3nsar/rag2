from langchain_text_splitters import (
    RecursiveCharacterTextSplitter,
    CharacterTextSplitter,
    TokenTextSplitter,
    MarkdownHeaderTextSplitter,
    Language)
from langchain_core.documents import Document
from langchain_chroma import Chroma
from langchain_community.document_loaders import TextLoader, PyPDFLoader
from dotenv import load_dotenv

load_dotenv()

def recursive_splitter():
    loader = PyPDFLoader("./src/rag2/docs/scifib.pdf")
    docs = loader.load()
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50,
        separators=["\n\n", "\n", " ",""],
    )
    chunks = splitter.split_documents(docs)

    print(f"Pages: {len(docs)}")
    print(f"Total chars: {sum(len(d.page_content) for d in docs)}")
    print(f"Number of chunks: {len(chunks)}")
    print(f"Chunk sizes: {[len(c.page_content) for c in chunks]}")
    print(f"\nFirst chunk preview:\n{chunks[0].page_content[:200]}...")


    
if __name__ == "__main__":
 recursive_splitter()