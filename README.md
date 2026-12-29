# Hospital Help Desk Assistant (RAG)

A demo chatbot that answers questions from a fictional hospital's patient
handbook and cites page numbers.

## Features
- Hybrid search (dense embeddings + BM25) with cross-encoder reranking
- Page citations and follow-up questions
- Prompt rules against medical advice and for emergencies
- Streamlit web interface

## Tech stack
Python, LangChain, Ollama (EmbeddingGemma 2), Qdrant,
Amazon Bedrock (Kimi K2.5), Streamlit

## Run it
1. `python -m venv venv` and activate it
2. `pip install -r requirements.txt`
3. `ollama pull embeddinggemma-2:740m`
4. Add `aws_api_key=your_key` to a `.env` file
5. `streamlit run app.py`