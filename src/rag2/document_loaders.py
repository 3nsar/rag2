import os
import tempfile
from pathlib import Path

from dotenv import load_dotenv
from langchain_community.document_loaders import TextLoader, PyPDFLoader

load_dotenv()


def load_text_file():
    with tempfile.NamedTemporaryFile(delete=False, suffix=".txt") as temp_file:
        temp_file.write(b"This is a sample text file for testing.")
        temp_file_path = Path(temp_file.name)

    
    try:
        loader = TextLoader(str(temp_file_path))
        documents = loader.load()

        for doc in documents:
            print(doc)
            print(f"Document content: {doc.page_content}")
    finally:
        os.remove(temp_file_path)  

def load_pdf_file(pdf_path: str):
    loader = PyPDFLoader(pdf_path)
    documents = loader.load()

    print(f"Loaded {len(documents)} documents from the PDF file.")
    for i, doc in enumerate(documents):
        print(f"Document {i + 1}: Content Preview: {doc.page_content[:100]}...")  # Print first 100 characters
        print(doc)
        print(f"Metadata: {doc.metadata}")


if __name__ == "__main__":
    load_text_file()
    load_pdf_file("./src/rag2/docs/demoCt.pdf")