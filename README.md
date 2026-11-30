# Mini-Q-A-over-My-Notes

A lightweight **Retrieval-Augmented Generation (RAG) application** that allows users to ask questions about their own notes and receive context-aware answers.

Built using **LangChain, FAISS, Hugging Face embeddings, and Flan-T5**, this project demonstrates an end-to-end RAG pipeline covering document chunking, semantic retrieval, relevance filtering, and grounded answer generation.

## Live Demo

Try the application: [Mini-Q-A-over-My-Notes – Streamlit](https://mini-q-a-over-my-notes-yonjq535fdrp4qgiirsoyo.streamlit.app)

## Features

- **Document Chunking:** Splits text into smaller, overlapping chunks using `RecursiveCharacterTextSplitter` to preserve contextual information.
- **Semantic Embeddings:** Generates 384-dimensional embeddings using the Hugging Face `all-MiniLM-L6-v2` model.
- **Vector Search:** Stores and retrieves relevant document chunks using FAISS with cosine similarity.
- **Relevance Filtering:** Applies a configurable similarity threshold to filter irrelevant chunks, with a best-match fallback when no chunk meets the threshold.
- **Context-Grounded Generation:** Uses the locally executed `google/flan-t5-base` model to generate answers based on retrieved context.
- **Hallucination Reduction:** Uses a grounding prompt that instructs the model to answer from the provided context or respond with "I don't know" when the information is unavailable.
- **Interactive Interface:** Provides a Streamlit interface for uploading/working with notes and asking questions.
- **Efficient Caching:** Uses Streamlit's `@st.cache_resource` and content-hash-based cache invalidation to avoid unnecessarily rebuilding the embedding model and FAISS index on every interaction.

## Technology Stack

| Component | Technology |
|---|---|
| Programming Language | Python |
| RAG Framework | LangChain |
| Vector Store | FAISS |
| Embedding Model | all-MiniLM-L6-v2 |
| Generation Model | google/flan-t5-base |
| Model Library | Hugging Face Transformers |
| Deep Learning Framework | PyTorch |
| Frontend | Streamlit |
| Similarity Metric | Cosine Similarity |

## System Architecture

The application follows a three-stage Retrieval-Augmented Generation pipeline.

### 1. Document Ingestion and Indexing

- Loads the source text from the knowledge base (`notes.txt`).
- Splits the document using `RecursiveCharacterTextSplitter`.
- Generates embeddings for each chunk using `all-MiniLM-L6-v2`.
- Stores the resulting vectors and associated text in a FAISS vector index.

### 2. Semantic Retrieval

- Converts the user's question into an embedding using the same embedding model.
- Performs similarity search against the FAISS index.
- Retrieves the top-k relevant chunks (default: 3).
- Calculates cosine similarity and applies a relevance threshold of 0.5.
- Uses the best-matching chunk as a fallback if no retrieved chunk meets the threshold.

### 3. Answer Generation

- Combines the retrieved context, user question, and grounding instructions into a prompt.
- Tokenizes the input using the Flan-T5 tokenizer.
- Generates an answer using the model's `generate()` method.
- Decodes the generated output and returns a context-aware response.

### Pipeline Overview

```text
                 Source Notes
                      |
                      v
               Text Chunking
          (300 characters, overlap 100)
                      |
                      v
             Hugging Face Embeddings
                (MiniLM-L6-v2)
                      |
                      v
                FAISS Index
                      |
                      |
User Question         |
      |               |
      v               |
  Query Embedding     |
      |               |
      v               |
  FAISS Similarity Search
      |
      v
  Top-k Retrieval (k=3)
      |
      v
 Relevance Filtering
 (Threshold + Fallback)
      |
      v
  Retrieved Context + Question
      |
      v
       Flan-T5
  (Local Generation)
      |
      v
    Final Answer
```

## Configuration

The following parameters are used in the current implementation:

| Parameter | Value |
|---|---|
| Embedding Model | all-MiniLM-L6-v2 |
| Embedding Dimensions | 384 |
| Generator Model | google/flan-t5-base |
| Generator Parameters | Approximately 250M |
| Chunking Strategy | RecursiveCharacterTextSplitter |
| Chunk Size | 300 characters |
| Chunk Overlap | 100 characters |
| Retrieval Top-k | 3 |
| Similarity Threshold | 0.5 |
| Similarity Metric | Cosine Similarity |
| Maximum New Tokens | 250 |
| Encoder Input Limit | 512 tokens |
| Caching | @st.cache_resource + MD5 content hash |

**Note:** Flan-T5 is an encoder-decoder (Seq2Seq) model. Its encoder input limit and decoder generation budget are separate. The current configuration uses a 512-token input limit and allows up to 250 new output tokens.

## Engineering Challenges and Improvements

During development and testing, several implementation issues were identified and resolved.

**1. Unnecessary FAISS Index Rebuilding**

- Problem: Streamlit reruns the application script after user interactions, causing the embedding model and FAISS index to be rebuilt repeatedly.
- Solution: Implemented `@st.cache_resource` with content-hash-based cache invalidation. The pipeline is reused unless the underlying notes change.

**2. Flan-T5 Generation Pipeline Mismatch**

- Problem: Using the `text-generation` pipeline caused the model to echo the input prompt rather than generate an independent answer.
- Solution: Replaced the high-level pipeline with direct tokenizer encoding, `model.generate()`, and tokenizer decoding.

**3. Missing Generation Return Statement**

- Problem: The generation function constructed a prompt but did not return the generated response.
- Solution: Added the model generation call and an explicit return statement containing the decoded answer.

**4. Incorrect Relevance Scores**

- Problem: LangChain's `similarity_search_with_relevance_scores()` returned unexpected negative scores when used with a custom cosine distance strategy.
- Solution: Used `similarity_search_with_score()` and manually converted normalized L2 distance into cosine similarity:

```python
cosine_similarity = 1 - (l2_distance ** 2) / 2
```

**5. False "I Don't Know" Responses**

- Problem: Relevant chunks occasionally fell just below the configured similarity threshold and were discarded.
- Solution: Implemented a best-match fallback that retains the highest-scoring chunk when no result meets the threshold.

**6. Poor Chunk Boundaries**

- Problem: Fixed character-based splitting could combine unrelated sentences or break important contextual information.
- Solution: Switched to `RecursiveCharacterTextSplitter`, which prioritizes natural paragraph and sentence boundaries.

## Evaluation Results

The RAG application was evaluated using a categorized test set of **18 questions across 7 categories**, derived from the actual knowledge base.

| Evaluation Category | Result |
|---|---:|
| Direct Factual Questions | 5/5 |
| Indirect Phrasing | 3/3 |
| Comparison Questions | 0/2 |
| Multi-part Questions | 2/2 |
| Inferential Questions | 0/1 |
| Out-of-scope Questions | 3/3 |
| Adversarial / Tricky Wording | 2/2 |
| **Overall Automated Score** | **15/18 (83.3%)** |

**Manual Evaluation:** Approximately 16–17 out of 18 answers were considered correct after reviewing borderline cases.

The automated evaluation used keyword matching against retrieved context. Two cases marked incorrect by the script contained semantically correct answers that the keyword-based scoring mechanism could not recognize.

This highlighted an important limitation of simple automated evaluation and the potential value of semantic evaluation frameworks such as RAGAS.

## Current Limitations and Future Improvements

The current implementation is a lightweight, in-memory RAG prototype. Potential improvements for a production-ready application include:

- **Persistent Vector Storage:** Use `FAISS.save_local()` and `FAISS.load_local()` to retain the index across application restarts.
- **Metadata and Source Traceability:** Introduce a PostgreSQL metadata layer to associate retrieved chunks with their source documents and page numbers.
- **Incremental Indexing:** Use `FAISS.add_texts()` to add new documents without rebuilding the entire index.
- **Multi-user Data Isolation:** Introduce user permissions and metadata-based retrieval filtering.
- **Advanced Evaluation:** Integrate RAGAS to evaluate faithfulness, answer relevancy, and context precision/recall.
- **Improved Retrieval and Generation:** Experiment with semantic chunking, alternative embedding models, and larger language models.

## Installation and Local Setup

**1. Clone the repository**

```bash
git clone https://github.com/Harithalakshmikt/Mini-Q-A-over-My-Notes.git

cd Mini-Q-A-over-My-Notes
```

**2. Install dependencies**

```bash
pip install -r requirements.txt
```

**3. Run the Streamlit application**

```bash
python -m streamlit run app.py
```

Open the local URL displayed in the terminal to interact with the application.

## Example Workflow

1. Load your notes into the knowledge base.
2. The application splits the text into chunks and generates embeddings.
3. FAISS indexes the embeddings for semantic retrieval.
4. Enter a question related to the notes.
5. The system retrieves relevant context and generates an answer using Flan-T5.

## License

This project is licensed under the [MIT License](LICENSE).
