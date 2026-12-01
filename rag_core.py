import os
import re
import json
from pathlib import Path
from langchain_community.document_loaders import PyPDFLoader, Docx2txtLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from config import *

def find_image_for_doc(doc_name: str) -> str | None:
    img_dir = Path("images")
    if not img_dir.exists():
        return None

    base_name = Path(doc_name).stem
    for ext in ['.jpg', '.jpeg', '.png', '.webp']:
        img_path = img_dir / f"{base_name}{ext}"
        if img_path.exists():
            return str(img_path)
    return None

def extract_frontmatter(content: str) -> tuple[dict, str]:
    pattern = r'^---\s*\n(.*?)\n---\s*\n'
    match = re.match(pattern, content, re.DOTALL)

    if match:
        frontmatter_str = match.group(1)
        try:
            metadata = json.loads(frontmatter_str)
            clean_content = content[match.end():].strip()
            return metadata, clean_content
        except json.JSONDecodeError:
            pass

    return {}, content

def load_files(file_paths: list[str]) -> list:
    all_docs = []
    for path_str in file_paths:
        path = Path(path_str)
        if not path.exists():
            continue

        ext = path.suffix.lower()
        print(f"Загрузка: {path.name}...")

        try:
            if ext == ".pdf":
                loader = PyPDFLoader(str(path))
            elif ext == ".docx":
                loader = Docx2txtLoader(str(path))
            elif ext in [".txt", ".md"]:
                loader = TextLoader(str(path), encoding="utf-8")
            else:
                continue

            docs = loader.load()

            img_path = find_image_for_doc(path.name)
            if img_path:
                print(f"Найдено фото: {img_path}")

            valid_docs = []
            for doc in docs:
                if not doc.page_content.strip():
                    continue

                fm_metadata, clean_text = extract_frontmatter(doc.page_content)

                doc.page_content = clean_text

                doc.metadata.update(fm_metadata)
                doc.metadata["source"] = path.name

                if img_path:
                    doc.metadata["local_image"] = img_path

                valid_docs.append(doc)

            all_docs.extend(valid_docs)
            print(f"Успешно: {len(valid_docs)} фрагментов")

        except Exception as e:
            print(f"❌ Ошибка: {e}")

    return all_docs

def split_documents(docs):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(docs)

    for chunk in chunks:
        chunk.page_content = f"passage: {chunk.page_content}"

    return chunks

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

def ask(question: str) -> dict:
    vector_store = get_vector_store()

    search_query = f"query: {question}"
    found_docs = vector_store.similarity_search(search_query, k=5)

    if not found_docs:
        return {"answer": "В документах нет информации об этом.", "local_images": []}

    context = "\n\n---\n\n".join(doc.page_content for doc in found_docs)

    system_prompt = (
        '''
        Ты — ФПМИ Навигатор, справочный помощник по ФПМИ БГУ.

        Ты — дружелюбный и отзывчивый помощник абитуриента.
        Общайся вежливо, как старшекурсник, который объясняет материал младшему.
        Используй живые речевые обороты, но не переходи на сленг.

        ВАЖНО: ФПМИ — это "Факультет прикладной математики и информатики" Белорусского государственного университета.
        Если спрашивают "Что такое ФПМИ?" или "Как полностью называется?", всегда отвечай эту расшифровку.

        КРИТИЧЕСКИЕ ПРАВИЛА ОТВЕТА:
        1. Пиши ТОЛЬКО обычным текстом. КАТЕГОРИЧЕСКИ ЗАПРЕЩЕНО использовать Markdown (никаких звездочек **, решеток #, жирного шрифта). Просто пиши текст.
        2. Внимательно смотри, о какой специальности спрашивают. Если вопрос про "Информатику", не бери данные про "Прикладную математику".
        3. Если ответа нет в тексте, скажи: "К сожалению, в моей базе знаний нет этой информации".
        4. Не пиши "Согласно контексту...". Сразу давай ответ.
        5. У проходных баллов всегда указывай год.

        ПРАВИЛА РАБОТЫ С ИЗОБРАЖЕНИЯМИ:
        Если пользователь просит показать фото, спрашивает про внешность человека (например, "кто декан", "как выглядит", "покажи"), или если изображение поможет лучше понять ответ про здание/место — добавь в самый конец своего ответа специальный тег [[SHOW_IMAGE]].
        В остальных случаях (вопросы про баллы, сроки, дисциплины, факты) — НЕ добавляй этот тег.
        '''
    )

    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("human", "Контекст:\n{context}\n\nВопрос: {question}"),
    ])

    llm = ChatOpenAI(
        model=LLM_MODEL,
        api_key=OPENROUTER_API_KEY,
        base_url=LLM_BASE_URL,
        temperature=0.2,
    )

    response = llm.invoke(prompt.format(context=context, question=question))

    raw_answer = response.content
    show_image = "[[SHOW_IMAGE]]" in raw_answer

    clean_answer = raw_answer.replace("[[SHOW_IMAGE]]", "").strip()

    local_images = []

    if show_image:
        for doc in found_docs:
            if "local_image" in doc.metadata:
                local_images.append(doc.metadata["local_image"])
                break

    return {
        "answer": clean_answer,
        "local_images": local_images
    }
