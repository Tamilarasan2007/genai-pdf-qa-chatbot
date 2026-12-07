## Development of a PDF-Based Question-Answering Chatbot Using LangChain

### AIM:
To design and implement a question-answering chatbot capable of processing and extracting information from a provided PDF document using LangChain, and to evaluate its effectiveness by testing its responses to diverse queries derived from the document's content.

### PROBLEM STATEMENT:
To develop a PDF-based question-answering chatbot that allows users to upload PDF documents and ask questions about their content. The system uses LangChain, HuggingFace embeddings, FAISS vector database, and Groq LLM to retrieve relevant information and generate answers through an interactive Panel interface.

### DESIGN STEPS:

#### STEP 1:
Load the PDF document using PyPDFLoader and split its content into smaller chunks using RecursiveCharacterTextSplitter. Generate embeddings using HuggingFaceEmbeddings.

#### STEP 2:
Store the document embeddings in a FAISS vector database and create a retriever to find the top 4 relevant document chunks based on the user's question.

#### STEP 3:
Pass the retrieved context, chat history, and user question to the Groq language model using PromptTemplate. Generate answers and display them through the Panel GUI along with source documents.

### PROGRAM:
```python
# Name: Tamilarasan R
# Reg No: 212225040459

from langchain_groq import ChatGroq
from langchain_community.document_loaders import PyMuPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

# Groq LLM
llm = ChatGroq(
    model="openai/gpt-oss-120b",
    api_key="**********"
)

# Load PDF
loader = PyMuPDFLoader("sample1.pdf")
documents = loader.load()

# Split PDF into chunks
splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=100
)

chunks = splitter.split_documents(
    [doc for doc in documents if doc.page_content.strip()]
)

print("Total chunks:", len(chunks))


# Create embeddings and vector database
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

db = FAISS.from_documents(chunks, embeddings)
retriever = db.as_retriever(search_kwargs={"k": 3})

# Ask questions
def ask_question(question):
    docs = retriever.invoke(question)
    context = "\n".join(doc.page_content for doc in docs)

    prompt = f"""
    Answer the question using the given PDF context.

    Context:
    {context}

    Question: {question}

    Answer:
    """

    response = llm.invoke(prompt)
    return response.content

# Chatbot
while True:
    question = input("You: ")

    if question.lower() == "exit":
        break

    print("Chatbot:", ask_question(question))
```

### OUTPUT:
<img width="1535" height="818" alt="image" src="https://github.com/user-attachments/assets/5cdc6716-e5e9-46cb-80eb-c38d7039db13" />


### RESULT:
Thus, a PDF-based question-answering chatbot was successfully developed using LangChain, HuggingFace embeddings, FAISS vector database, and Groq LLM. The application processes PDF documents, retrieves relevant information, generates answers to user queries, and displays the responses through an interactive Panel interface.
