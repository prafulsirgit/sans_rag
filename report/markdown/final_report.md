# Sanskrit RAG Question-Answering Chatbot

## Final Project Report

**Project Title:** Sanskrit RAG-based Question Answering System  
**Assigned By:** ImmverseAI
**Intern Name:** Praful Nayak
**Date:** March 2025  
**Course:** Natural Language Processing / Information Retrieval

---

# 1. Introduction

This project implements a **Question-Answering (QA) system for Sanskrit** using the **Retrieval-Augmented Generation (RAG)** approach.

Sanskrit is an ancient language with a vast collection of texts such as the **Ramayana, Mahabharata, and Upanishads**. However, searching and retrieving information from these texts using natural language queries is difficult.

The goal of this project is to build a system that can:

- Accept Sanskrit questions from the user
- Retrieve relevant information from Sanskrit documents
- Generate an answer using a large language model
- Restrict answers strictly to Sanskrit

The system combines **document retrieval techniques** with **modern Large Language Models (LLMs)** to create an intelligent question-answering chatbot.

---

# 2. Project Objectives

The main objectives of this project are:

1. Build a **Sanskrit question answering system**
2. Use **Retrieval-Augmented Generation (RAG)** for accurate responses
3. Support both **Devanagari and IAST (Roman transliteration)**
4. Reduce hallucination by forcing answers from retrieved context
5. Provide a **simple web interface**
6. Evaluate system performance using basic QA metrics

---

# 3. System Architecture

The system follows the **RAG pipeline** shown below:
![Flow RAG](./images/flow_diagram.png)

### Key Steps

1. **Document Ingestion**
   - Sanskrit texts are loaded and split into smaller chunks.

2. **Embedding Generation**
   - Each chunk is converted into a vector representation.

3. **Index Creation**
   - FAISS is used for semantic search.
   - BM25 is used for keyword search.

4. **Hybrid Retrieval**
   - Results from both FAISS and BM25 are combined.

5. **Answer Generation**
   - Retrieved context is passed to the LLM to generate the final answer.

---

# 4. Project Folder Structure

```
RAG_Sanskrit_Praful/

data/                     Sanskrit source documents
embeddings/               Generated FAISS and BM25 indexes

.env                      Environment variables (API keys)

bm25_index.py             BM25 keyword search
chunker.py                Document chunking logic
config.py                 Project configuration
document_loader.py        Loads text, pdf, docx files

embedder.py               Embedding generation
generator.py              LLM answer generation
retriever.py              Hybrid retrieval logic
transliteration.py        IAST ↔ Devanagari conversion

ingest.py                 Document ingestion pipeline
main.py                   FastAPI server

eval_dataset.json         Evaluation dataset
evaluator.py              Evaluation metrics
run_eval.py               Runs evaluation tests

index.html                Simple chatbot interface
requirements.txt          Python dependencies
README.md                 Project documentation

```

---

# 5. Technologies Used

| Component            | Technology                      |
| -------------------- | ------------------------------- |
| Programming Language | Python                          |
| Web Framework        | FastAPI                         |
| Embedding Model      | multilingual-e5-base            |
| Vector Search        | FAISS                           |
| Keyword Search       | BM25 (rank-bm25)                |
| LLM                  | LLaMA 3.1 (via Groq API)        |
| Transliteration      | indic-transliteration           |
| Document Parsing     | pypdf, python-docx              |
| Evaluation           | Exact Match, F1, Context Recall |

---

# 6. How to Run the Project

## Step 1 — Install Dependencies

```
pip install -r requirements.txt

```

## Step 2 — Add Groq API Key

Create a `.env` file:

```
GROQ_API_KEY=your_api_key_here

```

## Step 3 — Add Sanskrit Documents

Place Sanskrit text files in the **data/** folder.

Example:

- ramayana.txt
- mahabharata.txt
- upanishads.txt

## Step 4 — Run Document Ingestion

```
python ingest.py

```

This will generate:

```
embeddings/faiss_index
embeddings/bm25_index.pkl
embeddings/chunks.pkl

```

## Step 5 — Start the Chatbot Server

```
python main.py

```

Open browser:

```
[http://127.0.0.1:8000](http://127.0.0.1:8000)

```

---

# 7. Evaluation Metrics

## The system is evaluated using the following metrics.

### Exact Match (EM)

Checks if the generated answer exactly matches the reference answer.

### Token F1 Score

Measures word overlap between generated and correct answers.

### Context Recall

Checks whether the retrieved context contains the correct answer.

### LLM-as-Judge

A language model scores the answer quality on a scale from **0 to 5**.

---

# 8. Important Design Decisions

Several design decisions were made during development.

### Hybrid Retrieval

Using **FAISS + BM25 together** improves retrieval accuracy.

- FAISS → semantic similarity
- BM25 → keyword matching

### Sanskrit-only Responses

The system prompt forces the model to answer only in Sanskrit.

### Hallucination Prevention

If the answer is not present in the retrieved context, the system returns:

```
न ज्ञायते

```

### Transliteration Support

Users can ask questions using:

- Devanagari script
- Roman transliteration (IAST)

---

# 9. Limitations

Despite successful implementation, some limitations exist.

- Works best with high-quality Sanskrit source texts
- Evaluation dataset is small
- No conversational memory
- No advanced reranking model
- Performance depends on Groq API speed and limits

---

# 10. Future Improvements

Possible improvements for future work include:

- Adding more Sanskrit corpora (Puranas, Vedas, commentaries)
- Using a Sanskrit-specific embedding model
- Adding a cross-encoder reranker
- Implementing multi-turn conversation
- Building a more advanced web interface (React or Streamlit)
- Expanding the evaluation dataset

---

# 11. Conclusion

This project demonstrates how **modern AI techniques such as Retrieval-Augmented Generation (RAG)** can be applied to **ancient and low-resource languages like Sanskrit**.

By combining:

- document retrieval
- vector embeddings
- keyword search
- and large language models

the system can answer Sanskrit questions using information from classical texts.

The project shows the potential of AI systems for **digital preservation and accessibility of ancient knowledge**.

---

# References

1. Lewis, P. et al. (2020). Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks.
2. FAISS Library – Facebook AI Research.
3. Groq API Documentation.
4. Indic Transliteration Library.
