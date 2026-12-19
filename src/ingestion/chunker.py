from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.core.config import settings


def chunk(documents: list[dict], chunk_size: int | None = None, chunk_overlap: int | None = None) -> list[dict]:
    if not documents:
        return []
    chunk_size = chunk_size or settings.chunk_size
    chunk_overlap = settings.chunk_overlap if chunk_overlap is None else chunk_overlap

    separators = ["\n\n", "\n", "• ", ". ", " ", ""]
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=separators,
    )
    all_chunks = []

    for document in documents:
        text = document["text"]
        chunks = splitter.split_text(text)

        for index, chunk_text in enumerate(chunks):
            all_chunks.append({
                "text": chunk_text,
                "metadata": {
                    **document["metadata"],
                    "chunk": index,
                },
            })
    return all_chunks