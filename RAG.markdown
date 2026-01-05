Cactus.markdown

Cactus RAG
============ 
### What is this?   
Cactus RAG is a retrieval augementented generation tool that take a document text file and feeds it into a LLM which then answers soley using the text.
### Purpose 
The purpose of this is to make it easier to recieve expert advise from an LLM that is much more reliable and makes far less hallucinations. This will make it easier for students to understand material and to learn because they don't have to worry about trusting the authenticity of the LLM. 
### How it works 
![alt text](image.png)
---
## Installation
###### In the terminal type in the following commands to install the required packages for the code to run
###### You will first need to create a project file in VSCode and name your project 
### Code:
This is fast python package installer that is useful to have but not necessary
<br>
`pip install uv`

Create a virtual enviornment (this is a place where you can temporarily download packages)
<br>
`uv venv [cactus]` 

Activating the venv: 
<br>
`source [name]/bin/activate`

Navigating to your project file
<br>
`cd [folder name]` | `(if you dont know) ls`

Running the code 
<br>
`uv run [name of project file].py`
