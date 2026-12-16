from pathlib import Path
from src.minimal_source import MinimalSource
from chonkie import RecursiveChunker

import ast


class PythonChunker(ast.NodeVisitor):
    def __init__(self, file_path: Path, chunk_size: int):
        self.file_path = file_path
        self.lines = file_path.read_text(encoding="utf-8").splitlines()
        self.chunk_size = chunk_size
        self.chunker = RecursiveChunker(chunk_size=chunk_size)
        self.current_class: str | None = None
        self.old_class: str | None = None
        self.chunks: list[dict] = []

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        self.old_class = self.current_class
        self.current_class = node.name
        self.generic_visit(node)
        self.current_class = self.old_class

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self.visit_FunctionDef(node)

    def visit_Module(self, node: ast.Module) -> None:
        """Chunk text appearing before the first top-level AST node."""

        if node.body:
            first_node = node.body[0]

            if first_node.lineno > 1:
                end = sum(
                    len(line) + 1
                    for line in self.lines[:first_node.lineno - 1]
                )

                text = "\n".join(
                    self.lines[:first_node.lineno - 1]
                )

                start = 0

                while start < len(text):
                    chunk_text = text[
                        start:start + self.chunk_size
                    ]

                    self.chunks.append({
                        "text": chunk_text,
                        "source": MinimalSource(
                            file_path=str(self.file_path),
                            first_character_index=start,
                            last_character_index=min(
                                start + len(chunk_text),
                                end,
                            ),
                        ),
                    })

                    start += len(chunk_text)

        self.generic_visit(node)

    def visit_FunctionDef(
        self, node: ast.FunctionDef | ast.AsyncFunctionDef
    ) -> None:
        current_chunk = "\n".join(
            self.lines[node.lineno - 1: node.end_lineno]
        )

        header = f"File name: {self.file_path}\n"

        if self.current_class:
            header += f"Class name: {self.current_class}\n"

        header += f"Function name: {node.name}\n"

        text = header + current_chunk

        start, end = self.get_indice(node)

        if len(text) < self.chunk_size:
            self.chunks.append({
                "text": text,
                "source": MinimalSource(
                    file_path=str(self.file_path),
                    first_character_index=start,
                    last_character_index=end,
                ),
            })
        else:
            chunks = self.chunker.chunk(text)

            cursor = start

            for chunk in chunks:
                chunk_start = text.find(
                    chunk.text,
                    max(0, cursor - start - 150),
                )

                if chunk_start == -1:
                    chunk_start = 0

                absolute_start = start + chunk_start
                absolute_end = absolute_start + len(chunk.text)

                self.chunks.append({
                    "text": chunk.text,
                    "source": MinimalSource(
                        file_path=str(self.file_path),
                        first_character_index=absolute_start,
                        last_character_index=absolute_end,
                    ),
                })

                cursor = absolute_end

        self.generic_visit(node)

    def get_indice(self, node: ast.AST) -> tuple[int, int]:
        lineno = getattr(node, "lineno", 1)
        end_lineno = getattr(node, "end_lineno", 1)
        start = sum(len(line) + 1 for line in self.lines[: lineno - 1])
        end = sum(len(line) + 1 for line in self.lines[: end_lineno])
        return start, end


def chunk_py(dir_path: str, k: int) -> list[dict]:
    path = Path(dir_path)
    all_chunks: list[dict] = []

    if k > 1900:
        k = 1900
    for file_name in path.rglob("*"):
        if file_name.is_file() and file_name.suffix == ".py":
            try:
                content = file_name.read_text(encoding="utf-8")

                tree = ast.parse(content)
                file = PythonChunker(file_name, chunk_size=k)
                file.visit(tree)
                if file.chunks:
                    all_chunks.extend(file.chunks)

            except KeyboardInterrupt:
                print("\nChunking stopped")
            except Exception as e:
                print(f"Impossible de lire le fichier {file_name} : {e}")

    return all_chunks
