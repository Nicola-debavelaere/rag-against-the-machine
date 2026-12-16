from pathlib import Path
from chonkie import RecursiveChunker
from src.minimal_source import MinimalSource


def chunk_markdown(dir_path: str, k: int) -> list[dict]:
    path = Path(dir_path)
    all_chunks: list[dict] = []
    chunk_size = 1900 if k > 1900 else k
    chunker = RecursiveChunker(chunk_size=chunk_size)
    for file_name in path.rglob("*.md"):
        if file_name.is_file():
            try:
                content = file_name.read_text("utf-8")

                chunks = chunker.chunk(content)
                cursor = 0
                for chunk in chunks:
                    text = chunk.text if hasattr(chunk, 'text') else str(chunk)
                    start_idx = content.find(text, max(0, cursor - 150))
                    end_idx = start_idx + len(text)
                    if start_idx == -1:
                        start_idx = cursor
                    cursor = start_idx + max(1, len(text) - 100)
                    all_chunks.append({
                        "text": text,
                        "source": MinimalSource(
                                file_path=str(file_name),
                                first_character_index=start_idx,
                                last_character_index=end_idx)}
                                )

            except KeyboardInterrupt:
                print("\nChunking stopped")
            except Exception as e:
                print(f"Can't open the file {file_name} : {e}")

    return all_chunks
