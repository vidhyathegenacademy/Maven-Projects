# Architecture Overview: Customer Support Knowledge Base

This project implements an intelligent Support Agent using a **Hybrid Retrieval-Augmented Generation (RAG)** architecture orchestrated by **LangGraph**.

## 1. Core Design Philosophy
The system is designed for **high reliability** and **anti-hallucination**. It uses a multi-stage pipeline where the model's confidence is assessed before an answer is generated, with a graceful fallback to human support.

## 2. Technical Stack
| Component | Implementation |
| :--- | :--- |
| **Orchestration** | LangGraph (StateGraph) |
| **LLMs** | GPT-4o-mini (Answer & Judge) |
| **Embeddings** | HuggingFace (`all-MiniLM-L6-v2`) |
| **Vector Store** | FAISS |
| **Retrievers** | BM25 + FAISS (Hybrid) |
| **Merging** | EnsembleRetriever (RRF) |

## 3. The LangGraph Pipeline
The system follows a directed graph flow: `START -> retrieve -> grade -> [answer | escalate] -> END`.

### Nodes
- **`retrieve`**: Uses `EnsembleRetriever` to pull context from both keyword-based (BM25) and semantic (FAISS) indexes. It also computes a numeric confidence score.
- **`grade`**: A critical decision node.
    - **High Score**: Directly to `answer`.
    - **Low Score**: Directly to `escalate`.
    - **Borderline**: Uses an **LLM-as-judge** node to determine if the retrieved context is relevant enough.
- **`answer`**: Generates a concise, grounded response with inline source citations.
- **`escalate`**: Packages the user's query and the closest found context for a human support agent.

## 4. Key LangChain Features Used
- **`EnsembleRetriever`**: Combines multiple retrieval strategies using Reciprocal Rank Fusion.
- **`StateGraph`**: Manages complex routing logic and state persistence between steps.
- **Hybrid Retrieval**: Balances exact keyword matches (for technical terms) with semantic understanding.
- **Strict Grounding**: System prompts ensure the LLM never invents information outside the provided context.
