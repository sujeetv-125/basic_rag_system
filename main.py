from dotenv import load_dotenv
import os
import warnings
warnings.filterwarnings("ignore", category=DeprecationWarning)


from langchain_mistralai import MistralAIEmbeddings
from langchain_chroma import Chroma
from langchain_mistralai import ChatMistralAI
from langchain_core.prompts import ChatPromptTemplate

load_dotenv()

if not os.getenv("MISTRAL_API_KEY"):
    raise SystemExit(
        "MISTRAL_API_KEY not found. Add it to a .env file next to main.py before continuing."
    )

embedding_model = MistralAIEmbeddings(model="mistral-embed")

vectorstore = Chroma(persist_directory="chrome-db", embedding_function=embedding_model)


retriever = vectorstore.as_retriever(
    search_type="mmr",
    search_kwargs={"k": 4, "fetch_k": 10, "lambda_mult": 0.5}
)

llm = ChatMistralAI(model="mistral-small-2506")


prompt = ChatPromptTemplate.from_messages([
    ("system", """You are a helpful assistant.
      use only the provided context to answer the question.
     if the answer is not contained within the context, say "I could not find an answer in the provided context."."
     
     """),
    ("human", """ context: {context} 
     question: {question}""")
])


print ("rag system created successfully")

print ("press 0 to exit")

while True:
    query = input("Enter your question: ")
    if query == "0":
        break
    if not query.strip():
        continue

    try:
        docs = retriever.invoke(query)
        context = "\n\n".join([doc.page_content for doc in docs])

        final_prompt = prompt.invoke({"context": context, "question": query})

        response = llm.invoke(final_prompt)
        print(f"\n AI : {response.content}\n")
    except Exception as e:
        print(f"\n⚠️  Something went wrong answering that question: {e}\n")
