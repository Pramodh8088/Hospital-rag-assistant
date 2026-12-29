import os
from dotenv import load_dotenv
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser
from langchain_core.documents import Document
from langchain_core.messages import AIMessage, HumanMessage
from langchain_qdrant import QdrantVectorStore, RetrievalMode, FastEmbedSparse
from qdrant_client import QdrantClient
from sentence_transformers import CrossEncoder
import pdfplumber

PDF_PATH = "kaveri-hospital-handbook.pdf"
DB_PATH = "QdrantStore"
COLLECTION = "kaveri_hospital"

load_dotenv()
api_key = os.getenv("aws_api_key")
if not api_key:
    raise SystemExit("aws_api_key is missing from .env")

embedding_model = OllamaEmbeddings(model="embeddinggemma-2:740m")
sparse_model = FastEmbedSparse(model_name="Qdrant/bm25")



def load_chunks():
    with pdfplumber.open(PDF_PATH) as pdf:
        docs = [Document(page_content=page.extract_text() or "",
                         metadata={"page_number": number})
                for number, page in enumerate(pdf.pages, start=1)]
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    return splitter.split_documents(docs)

def get_vector_store():
    client = QdrantClient(path=DB_PATH)
    if client.collection_exists(COLLECTION) and client.count(COLLECTION).count > 0:
        return QdrantVectorStore(
            client=client,
            collection_name=COLLECTION,
            embedding=embedding_model,
            sparse_embedding=sparse_model,
            retrieval_mode=RetrievalMode.HYBRID,
        )
    client.close()
    print("Indexing the PDF...")
    return QdrantVectorStore.from_documents(
        documents=load_chunks(),
        path=DB_PATH,
        collection_name=COLLECTION,
        embedding=embedding_model,
        sparse_embedding=sparse_model,
        retrieval_mode=RetrievalMode.HYBRID,
    )


vector_store = get_vector_store()
reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
llm = ChatOpenAI(
    model="moonshotai.kimi-k2.5",
    base_url="https://bedrock-mantle.ap-south-1.api.aws/v1",
    api_key=api_key,
    temperature=0,
)

rewrite_chain = ChatPromptTemplate.from_messages([
    ("system", "Rewrite the question so it makes sense without the chat history. "
               "Do not answer it. Return only the question."),
    MessagesPlaceholder("chat_history"),
    ("human", "{question}"),
]) | llm | StrOutputParser()

answer_chain = ChatPromptTemplate.from_messages([
    ("system", "You are a help desk assistant for Kaveri Hospital.\n"
               "Answer using ONLY the context below and cite pages like [page 3].\n"
               "If the answer is not there, say \"I don't know based on the document.\"\n"
               "Never diagnose or suggest medicines.\n"
               "For an emergency, tell the person to call 112 or go to the nearest "
               "emergency room.\n\nContext:\n{context}"),
    MessagesPlaceholder("chat_history"),
    ("human", "{question}"),
]) | llm | StrOutputParser()


def rerank(question, docs, top_n=6):
    scores = reranker.predict([(question, d.page_content) for d in docs])
    ranked = sorted(zip(docs, scores), key=lambda pair: pair[1], reverse=True)
    return [doc for doc, _ in ranked[:top_n]]

if __name__ == "__main__":
    chat_history = []
    while True:
        query = input("You: ").strip()
        if query.lower() in ("exit", "quit"):
            break
        if not query:
            continue

        search_query = query
        if chat_history:
            search_query = rewrite_chain.invoke(
                {"chat_history": chat_history, "question": query})

        docs = rerank(search_query, vector_store.similarity_search(search_query, k=25))
        context = "\n\n".join(
            f"[page {d.metadata.get('page_number', 0)}]\n{d.page_content}" for d in docs)

        print("Assistant: ", end="", flush=True)
        response = ""
        for chunk in answer_chain.stream(
                {"context": context, "chat_history": chat_history, "question": search_query}):
            print(chunk, end="", flush=True)
            response += chunk
        print("\n")

        chat_history += [HumanMessage(query), AIMessage(response)]
        chat_history = chat_history[-10:]