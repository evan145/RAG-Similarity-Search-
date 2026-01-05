from langchain_text_splitters import RecursiveCharacterTextSplitter # type: ignore
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_ollama import OllamaEmbeddings
from langchain_ollama.chat_models import ChatOllama
import os 
from colorama import Fore, Style

# Open the text document
with open("sotu.txt", "r") as f:
    sotu = f.read()

# Set up the text splitter
text_splitter = RecursiveCharacterTextSplitter(
    # Set a really small chunk size, just to show.
    chunk_size=500,
    chunk_overlap=20,
)

# Set up the embedder
embeddings = OllamaEmbeddings(
    model="nomic-embed-text"
)

# load the document
load_doc = text_splitter.create_documents([sotu])

# make the chunks
chunks = text_splitter.split_text(sotu)

# put chunks and embeddings in vector store
vector_store = InMemoryVectorStore.from_texts(
        chunks, embeddings
)

# set up retriever
retriever = vector_store.as_retriever(
    k=3
    # k refers to the number of citations
)

# run program
while True: 
    # clear screen
    os.system("clear")
    
    # get user input
    query = input(Fore.RED + "Enter your questions about the syllabus for Calc 222: " + Style.RESET_ALL)
    
    # retrieve texts
    retrieved_text = retriever.invoke(query)
    
    # set up llm
    llm = ChatOllama(
        model = "llama3.2"
    )
    
    # message template
    messages = [
        (
            # this is the behind the scenes context the ai is given
            "system",
        f"You are a helpful assistant that answers questions about the syllabus for a college math class titled: Math 222 - Calculus and Analytic Geometry II. Use the following pieces of retrieved context to answer the questions. If you don't know the answer, just say that you don't know. Use three sentences maximum and keep the answer concise. Here is the relevent context: {retrieved_text}"
        ),
        ( 
            "user", 
            query 
        )
    ]
    # get llm results
    results = llm.invoke(messages) 
    
    # print llm results
    print(Fore.LIGHTWHITE_EX + results.content + Style.RESET_ALL)
    
    # ask user if they want sources
    sources = input("Would you like sources (y/n) ")
    
    # if yes, give three sources
    if sources.lower()=="y":
        print("======"*8)
        print("Sources: ")
        print(Fore.LIGHTYELLOW_EX + Style.DIM + f"(1) {retrieved_text[0].page_content}")
        print("------"*8)
        print(f"(2) {retrieved_text[1].page_content}")
        print("------"*8)
        print(f"(3) {retrieved_text[2].page_content}" + Style.RESET_ALL)
    
    # ask user to do again
    exit_q = input("Again (y/n)? ")
    
    # if no, exit
    if exit_q.lower()=="n":
        break   
    else:
        pass 

# exit message
print("Adios")
