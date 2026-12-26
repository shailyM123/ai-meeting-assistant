"""RAG pipeline using ChromaDB, HuggingFace embeddings, and LangChain LCEL."""

import uuid
from typing import Sequence

from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import Runnable, RunnablePassthrough
from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.analyzer import get_gemini_llm
from src.config import CHROMA_PERSIST_DIR, DEFAULT_GEMINI_MODEL, EMBEDDING_MODEL_NAME


def split_transcript(
    transcript: str,
    chunk_size: int = 800,
    chunk_overlap: int = 150,
) -> list[Document]:
    """Split a meeting transcript into overlapping Document chunks."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    return splitter.create_documents([transcript])


def format_docs(docs: Sequence[Document]) -> str:
    """Join retrieved document chunks into a single context string."""
    return "\n\n---\n\n".join(doc.page_content for doc in docs)


def build_vector_store(
    transcript: str,
    embedding_model_name: str = EMBEDDING_MODEL_NAME,
    collection_name: str | None = None,
):
    """Embed transcript chunks with HuggingFace and store them in ChromaDB."""
    from langchain_chroma import Chroma
    from langchain_huggingface import HuggingFaceEmbeddings

    docs = split_transcript(transcript)
    embeddings = HuggingFaceEmbeddings(model_name=embedding_model_name)

    CHROMA_PERSIST_DIR.mkdir(parents=True, exist_ok=True)
    col_name = collection_name or f"meeting_{uuid.uuid4().hex[:10]}"

    vector_store = Chroma.from_documents(
        documents=docs,
        embedding=embeddings,
        collection_name=col_name,
        persist_directory=str(CHROMA_PERSIST_DIR),
    )
    return vector_store


def build_rag_chain(vector_store, llm: Runnable, k: int = 4) -> Runnable:
    """Build a LangChain LCEL RAG chain over the ChromaDB retriever."""
    retriever = vector_store.as_retriever(search_kwargs={"k": k})

    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You are a helpful AI Meeting Assistant. Answer the user's question "
                "using ONLY the provided meeting transcript context. If the answer "
                "is not in the context, say that it was not mentioned in the meeting.\n\n"
                "Context:\n{context}",
            ),
            ("human", "{question}"),
        ]
    )

    return (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )


def create_meeting_rag_chain(
    transcript: str,
    api_key: str,
    model: str = DEFAULT_GEMINI_MODEL,
) -> Runnable:
    """Create an end-to-end ChromaDB + HuggingFace + Gemini LCEL RAG chain."""
    vector_store = build_vector_store(transcript)
    llm = get_gemini_llm(api_key=api_key, model=model)
    return build_rag_chain(vector_store, llm)
