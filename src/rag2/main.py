from dotenv import load_dotenv
load_dotenv()

from importlib.metadata import version
from langchain_google_genai import ChatGoogleGenerativeAI

def main():
    print(f"langchain-core: {version('langchain-core')}")
    print(f"langgraph: {version('langgraph')}")

    # Test Google Generative AI
    llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite", temperature=0)
    response = llm.invoke("Write a short poem about the beauty of nature.")
    print(f"Google Generative AI Response: {response.content}")
    print("Setup complete.")

if __name__ == "__main__":
    main()