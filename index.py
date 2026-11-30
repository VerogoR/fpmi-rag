from pathlib import Path
from rag_core import index_documents

if __name__ == "__main__":
    docs_dir = Path("docs")
    docs_dir.mkdir(exist_ok=True)

    files_to_load = [
        str(p) for p in docs_dir.glob("*")
        if p.suffix.lower() in (".pdf", ".docx", ".txt", ".md")
    ]

    if not files_to_load:
        print("Папка 'docs' пуста. Положите туда файлы.")
    else:
        print(f"Найдено файлов: {len(files_to_load)}")
        index_documents(files_to_load)
