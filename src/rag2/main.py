from dotenv import load_dotenv
load_dotenv()

from langchain_core import _version_ as core_version
from langgraph import _version_ as lg_version
from langchain_openai import ChatOpenAI
from langchain_google_genai import ChatGoogleGenerativeAI

def main():
    #Test google generative AI

llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite",temperature=0)

if __name__ == "__main__":
    main()