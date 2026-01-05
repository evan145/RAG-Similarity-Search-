
# RAG Demo 

This is my independent study project 

## Installation 

- create new directory 
- create new virtual enviornment 

# RAG Demo

This is an independent study project demonstrating a retrieval augmented generation (RAG) tool using a language model.

## Installation

1. Create a new directory for the project.
2. Create a new virtual environment using `pip install uv` and run `uv venv [project_name]`.
3. Activate the virtual environment by running `source [project_name]/bin/activate`.
4. Navigate to your project directory using `cd [project_name]`.
5. Run the code using `uv run [project_file].py`.

## Usage

1. Run the script and follow the prompts.
2. Enter a question about the State of the Union Address.
3. The RAG tool will retrieve relevant text from the document and generate an answer using the LLM.
4. You can view the retrieved text and sources (if available) by selecting 'y' when prompted.
5. Continue asking questions until you're ready to exit.

## Roadmap 

- If we were doing a larger document, I would need to store the data in a vector store like qdrant 
- The code has an issue with generic questions, but this will be resolved with better chunking 
- If I were to scale this project up, I would need a more efficient chunking system like agentic chunking
- I would also like to do a multi-modal chunking that involves taking inputs from image sources and tables in addition to text 

## Requirements

* Python 3.x
* langchain_text_splitters
* langchain_core.vectorstores
* langchain_ollama
* colorama

## Further refrences 

- https://python.langchain.com/v0.1/docs/modules/data_connection/document_transformers/ (text splitter)
- https://python.langchain.com/docs/integrations/chat/ollama/ (ChatOllama)
- https://js.langchain.com/docs/integrations/vectorstores/memory/ (in memory vector store)
- https://python.langchain.com/docs/integrations/retrievers/knn/ (KNN)