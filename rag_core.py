from pathlib import Path
from langchain_community.document_loaders import PyPDFLoader, Docx2txtLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from config import *

def load_files(file_paths: list[str]) -> list:
    all_docs = []
    for path_str in file_paths:
        path = Path(path_str)
        if not path.exists():
            print(f"Файл не найден: {path}")
            continue

        ext = path.suffix.lower()
        try:
            if ext == ".pdf":
                loader = PyPDFLoader(str(path))
            elif ext == ".docx":
                loader = Docx2txtLoader(str(path))
            else:
                continue
            docs = loader.load()
            docs = [doc for doc in docs if doc.page_content.strip()]
            all_docs.extend(docs)
            print(f"Загружен {path.name}, фрагментов: {len(docs)}")
        except Exception as e:
            print(f"Ошибка при чтении {path.name}: {e}")
    return all_docs

def split_documents(docs):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    return splitter.split_documents(docs)

def get_vector_store():
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
    client = QdrantClient(path=QDRANT_PATH)

    if not client.collection_exists(COLLECTION_NAME):
        client.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config=VectorParams(size=EMBEDDING_DIM, distance=Distance.COSINE),
        )

    return QdrantVectorStore(
        client=client,
        collection_name=COLLECTION_NAME,
        embedding=embeddings,
    )

def index_documents(file_paths: list[str]):
    print("Старт индексации...")
    docs = load_files(file_paths)
    if not docs:
        print("Нет документов для индексации.")
        return

    chunks = split_documents(docs)
    print(f"Всего получено чанков: {len(chunks)}")

    vector_store = get_vector_store()
    vector_store.add_documents(chunks)
    print("Индексация завершена! База знаний обновлена.")

def ask(question: str) -> str:
    vector_store = get_vector_store()
    found_docs = vector_store.similarity_search(question, k=TOP_K)

    if not found_docs:
        return "В документах нет информации об этом."

    context = "\n\n---\n\n".join(doc.page_content for doc in found_docs)

    system_prompt = (
        "Ты — помощник, который отвечает на вопросы строго по документам.\n"
        "Используй ТОЛЬКО предоставленный контекст.\n"
        "Если в контексте нет ответа — скажи: 'В документах нет информации об этом'.\n"
        "Не выдумывай факты."
    )

    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("human", "Контекст:\n{context}\n\nВопрос: {question}"),
    ])

    llm = ChatOpenAI(
        model=LLM_MODEL,
        api_key=OPENROUTER_API_KEY,
        base_url=LLM_BASE_URL,
        temperature=0,
    )

    response = llm.invoke(prompt.format(context=context, question=question))
    return response.content
