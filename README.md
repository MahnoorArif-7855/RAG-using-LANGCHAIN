# Retrieval-Augmented Generation (RAG) with YouTube Transcripts using LangChain

## 📌 Overview

This project implements a **Retrieval-Augmented Generation (RAG)**
pipeline using **LangChain**, designed specifically for answering
questions from **YouTube video transcripts**.\
It automatically fetches a video transcript, processes it, stores it in
a vector database, and enables **question answering** through an LLM
with context-aware responses.

The notebook (`RAG_using_LangChain.ipynb`) demonstrates the complete
workflow from transcript extraction to retrieval-based question
answering.

------------------------------------------------------------------------

## ⚙️ Workflow

### 1. **Environment Setup**

-   Installs required dependencies:\
    `langchain`, `langchain-openai`, `faiss-cpu`, `tiktoken`,
    `python-dotenv`, `youtube-transcript-api`\
-   Configures the **OpenAI API key** for embeddings and LLM access.

### 2. **Transcript Extraction**

-   Fetches transcripts from YouTube using the `youtube-transcript-api`.
-   Converts transcript chunks into a single structured text corpus.

### 3. **Text Splitting**

-   Splits the transcript into overlapping chunks with
    `RecursiveCharacterTextSplitter`.
-   Ensures each chunk is small enough for embeddings and semantic
    search.

### 4. **Embedding Generation & Vector Store**

-   Generates embeddings using `OpenAIEmbeddings`
    (`text-embedding-3-small` model).
-   Stores document chunks in a **FAISS vector database** for fast
    similarity search.

### 5. **Retriever Setup**

-   Converts the FAISS index into a retriever with similarity search
    (`k=4`).
-   Retrieves the most relevant transcript chunks for each query.

### 6. **LLM & Prompt Engineering**

-   Uses **ChatOpenAI** (GPT-based models) to generate natural language
    answers.
-   Custom `PromptTemplate` guides the LLM to provide grounded
    responses.

### 7. **Question Answering Chain**

-   Combines the retriever and LLM into a **QA chain**
    (`load_qa_chain`).
-   Accepts user queries, retrieves context, and generates accurate
    answers.

------------------------------------------------------------------------

## 🛠️ Tech Stack

-   **LangChain** -- Orchestration framework\
-   **FAISS** -- Vector store for semantic search\
-   **OpenAI (Embeddings + LLM)** -- Provides embeddings and natural
    language responses\
-   **YouTube Transcript API** -- Extracts transcripts from YouTube
    videos\
-   **Python (Jupyter Notebook)** -- Development environment

------------------------------------------------------------------------

## 🚀 Usage

1.  Clone the repository and open the notebook:

    ``` bash
    git clone <your-repo-url>
    cd <repo-folder>
    jupyter notebook RAG_using_LangChain.ipynb
    ```

2.  Add your **OpenAI API key** in the notebook or as an environment
    variable.

3.  Replace the `video_id` with the YouTube video you want to analyze.

4.  Run cells sequentially to:

    -   Fetch transcript\
    -   Build embeddings + vector store\
    -   Ask questions with RAG-powered Q&A

------------------------------------------------------------------------

## 📊 Example

**Input Query:**\
\> "What is the main topic of the YouTube video?"

**Pipeline Process:**\
1. Retrieves transcript chunks most relevant to the query.\
2. Passes context to the LLM.\
3. Generates a concise, fact-grounded answer.

**Output Response (Sample):**\
The video discusses \[summary of video based on transcript\].

------------------------------------------------------------------------

## 🔮 Future Improvements

-   Support for multiple video transcripts.\
-   Hybrid retrievers (BM25 + dense retrieval).\
-   Real-time video/audio integration.\
-   Evaluation metrics for QA accuracy.

