import bm25s
import shutil
from pathlib import Path
import json
import uuid

from tqdm import tqdm
from src.minimal_source import MinimalSource
from src.search_results_and_answers import MinimalSearchResults, MinimalAnswer
from src.rag_dataset import RagDataset
from src.student_results import StudentSearchResultsAndAnswer
from src.chunk_markdown import chunk_markdown
from src.chunk_python import chunk_py
from typing import Any
from src.utils import load_chunks, build_source_map, get_text_from_source
from src.utils import clean_answer, check_overlap
from transformers import AutoTokenizer, AutoModelForCausalLM
from src.utils import create_prompt
from src.student_results import StudentSearchResults


class CLI:
    def __init__(self) -> None:
        self.all_chunks: list[dict] = []
        self.texts: list[str] = []
        self.retriever: Any = None
        self.tokenizer: Any = None
        self.model: Any = None

    def index(
        self,
        raw_dir: str = "data/raw",
        processed_dir: str = "data/processed",
        max_chunk_size: int = 2000,
    ) -> None:
        """
        Ingest data/raw/ and build the index under data/processed/.
        """
        try:
            self.all_chunks = []
            self.texts = []

            if max_chunk_size <= 0 or max_chunk_size > 2000:
                if max_chunk_size <= 0:
                    print("max_chunk_size must be greater than 0.")
                else:
                    print("max_chunk_size must be lower or equal than 2000.")
                return

            processed_path = Path(processed_dir)

            if processed_path.exists():
                shutil.rmtree(processed_path)

            processed_path.mkdir(parents=True)

            # Chunking with progress bar for long-running operation
            md_chunks = chunk_markdown(raw_dir, max_chunk_size)
            py_chunks = chunk_py(raw_dir, max_chunk_size)
            self.all_chunks = md_chunks + py_chunks

            for chunk in tqdm(self.all_chunks, desc="Indexing chunks"):
                if isinstance(chunk, dict):
                    self.texts.append(chunk["text"])
                else:
                    self.texts.append(chunk.text)

            corpus_tokens = bm25s.tokenize(self.texts)

            self.retriever = bm25s.BM25(corpus=self.texts)
            self.retriever.index(corpus_tokens)
            self.retriever.save(str(processed_path / "bm25"))
            print(
                f"Ingestion complete! Indexed {len(self.texts)} "
                f"chunks under {processed_dir}."
            )
            path = processed_path / "chunks.json"

            serializable_chunks = [
                {
                    "text": chunk["text"],
                    "source": chunk["source"].model_dump(),
                }
                for chunk in self.all_chunks
            ]
            with open(path, "w", encoding="utf-8") as f:
                json.dump(serializable_chunks, f, indent=4, ensure_ascii=False)
            # ensure_ascii=False keeps non-ascii characters as-is in UTF-8

        except KeyboardInterrupt:
            print("\nIndexing stopped")
        except FileNotFoundError:
            print(f"{raw_dir} don't exist")
        except Exception as e:
            print(e)

            return

    def _search(
        self, query: str, k: int,
        question_id: str | uuid.UUID | None = None,
        processed_dir: str = "data/processed"
    ) -> MinimalSearchResults:
        """
        Return the top-k sources for a single query.
        search <query> -k <int>
        """
        if question_id is None:
            question_id = str(uuid.uuid4())

        # Degenerate input: empty query
        if not query or not query.strip():
            print("Please enter a non-empty query.")
            return MinimalSearchResults(
                question_id=str(question_id),
                question=query,
                retrieved_sources=[],
            )

        processed_path = Path(processed_dir)

        chunks_path = processed_path / "chunks.json"
        bm25_path = processed_path / "bm25"

        if not chunks_path.exists() or not bm25_path.exists():
            print("Index not found. Run `index` first.")
            return MinimalSearchResults(
                question_id=str(question_id),
                question=query,
                retrieved_sources=[],
            )

        # load chunks with error handling
        try:
            with open(chunks_path, "r", encoding="utf-8") as f:
                chunks = json.load(f)
        except (json.JSONDecodeError, UnicodeDecodeError, OSError) as e:
            print(f"Can't read chunks : {e}")
            return MinimalSearchResults(
                question_id=str(question_id),
                question=query,
                retrieved_sources=[],
            )

        if not chunks:
            print("There is no index.")
            return MinimalSearchResults(
                question_id=str(question_id),
                question=query,
                retrieved_sources=[],
            )

        # Load B25
        try:
            retriever = bm25s.BM25.load(str(bm25_path))
        except Exception as e:
            print(f"Can't load BM25 index : {e}")
            return MinimalSearchResults(
                question_id=str(question_id),
                question=query,
                retrieved_sources=[],
            )

        if k <= 0 or k > 2000:
            if k <= 0:
                print("k must be greater than 0.")
            else:
                print("k must be lower or equal than 2000.")

            return MinimalSearchResults(
                question_id=str(question_id),
                question=query,
                retrieved_sources=[],
            )
        k = min(k, len(chunks))
        query_tokens = bm25s.tokenize(query)

        try:
            docs, scores = retriever.retrieve(
                query_tokens,
                k=k,
            )
        except Exception as e:
            print(f"Error BM25 search : {e}")
            return MinimalSearchResults(
                question_id=str(question_id),
                question=query,
                retrieved_sources=[],
            )

        retrieved_sources = []

        for i in range(k):
            try:
                chunk_index = docs[0, i]
                source = MinimalSource.model_validate(
                    chunks[chunk_index]["source"]
                )
                retrieved_sources.append(source)
            except (IndexError, KeyError, TypeError) as e:
                print(f"Error on the source {i}: {e}")
                continue

        result = MinimalSearchResults(
            question_id=str(question_id),
            question=query,
            retrieved_sources=retrieved_sources,
        )

        return result

    def search_dataset(
        self,
        dataset_path: str = "datasets_public/public/UnansweredQuestions",
        save_directory: str = "data/output/search_results",
        k: int = 5,
    ) -> None:
        """
        Run retrieval on every question of the dataset
        and save the output JSON.
        """
        input_path = Path(dataset_path)

        if not input_path.exists():
            print(f"Infindable dataset: {input_path}")
            return

        try:
            k = int(k)
        except (ValueError, TypeError):
            print("k must be a valid integer.")
            return

        if k <= 0:
            print("k must be greater than 0.")
            return

        all_search_results: list[MinimalSearchResults] = []

        files = ([input_path]
                 if input_path.is_file()
                 else list(input_path.rglob("*.json")))

        try:
            for file in files:
                try:
                    with open(file, "r", encoding="utf-8") as f:
                        data = json.load(f)

                    dataset = RagDataset.model_validate(data)

                    for question in tqdm(dataset.rag_questions,
                                         desc="Searching dataset"):
                        results = self._search(
                            query=question.question,
                            question_id=question.question_id,
                            k=k,
                        )
                        all_search_results.append(results)

                except Exception as e:
                    print(f"Error on {file} file: {e}")

        except KeyboardInterrupt:
            print("\nsearch_dataset stopped")

        out_dir = Path(save_directory)
        out_dir.mkdir(parents=True, exist_ok=True)

        output_file = (out_dir / (input_path.name if input_path.is_file()
                                  else "dataset.json"))

        final_output = StudentSearchResults(
            search_results=all_search_results,
            k=k
        )

        with open(output_file, "w", encoding="utf-8") as f:
            f.write(final_output.model_dump_json(indent=2))

        print(f"\nFile successfully save  : {output_file}")

    def _answer(
        self, query: str, k: int = 1, question_id: str | None = None
    ) -> MinimalAnswer:
        """
        Answer a single query using the retrieved context.
        """
        import torch
        if question_id is None:
            question_id = str(uuid.uuid4())

        try:
            self.tokenizer = AutoTokenizer.from_pretrained(
                "Qwen/Qwen3-0.6B"
            )
            self.model = AutoModelForCausalLM.from_pretrained(
                "Qwen/Qwen3-0.6B",
                dtype=torch.bfloat16,
                device_map="auto",
            )
            self.model.eval()
        except KeyboardInterrupt:
            print("\nModel loading stopped.")
            raise
        except Exception as e:
            print(f"Failed to load model: {e}")
            raise

        result = self._search(query, k, question_id=question_id)

        try:
            chunks = load_chunks()
        except Exception as e:
            print(f"Chunks loading forbid : {e}")
            raise

        source_map = build_source_map(chunks)

        context = ""
        for source in result.retrieved_sources:
            text = get_text_from_source(source, source_map)
            if text:
                context += f"SOURCE:\n{text}\n\n"

        prompt = create_prompt(result.question, context)

        inputs = self.tokenizer(
            prompt, return_tensors="pt").to(self.model.device)

        try:
            with torch.no_grad():
                outputs = self.model.generate(
                    **inputs, max_new_tokens=128,
                    do_sample=False, use_cache=True,
                )
        except KeyboardInterrupt:
            print("\nGeneration stopped")
            raise

        input_length = inputs["input_ids"].shape[1]
        generated_tokens = outputs[0][input_length:]
        answer_text = self.tokenizer.decode(
            generated_tokens, skip_special_tokens=True
        ).strip()
        answer_text = clean_answer(answer_text)

        return MinimalAnswer(
            question_id=result.question_id,
            question=result.question,
            retrieved_sources=result.retrieved_sources,
            answer=answer_text,
        )

    def answer_dataset(
            self,
            student_search_results_path:
            str = "data/output/search_results/dataset.json",
            save_directory: str = "data/output",
    ) -> None:
        """
        Generate answers for a dataset, producing a
        StudentSearchResultsAndAnswer JSON file.
        """
        results_path = Path(student_search_results_path)

        if not results_path.exists():
            print(f"File not found: {student_search_results_path}")
            return

        try:
            import torch
            with open(results_path, "r", encoding="utf-8") as f:
                data = json.load(f)

            student_results = StudentSearchResults.model_validate(data)
            answers = []

            self.tokenizer = AutoTokenizer.from_pretrained(
                "Qwen/Qwen3-0.6B"
            )
            self.model = AutoModelForCausalLM.from_pretrained(
                "Qwen/Qwen3-0.6B",
                dtype=torch.bfloat16,
                device_map="auto",
            )
            self.model.eval()

            chunks = load_chunks()
            source_map = build_source_map(chunks)

            try:
                for item in tqdm(
                        student_results.search_results, desc="Answering"):
                    context = ""
                    for source in item.retrieved_sources:
                        text = get_text_from_source(source, source_map)
                        if text:
                            context += f"SOURCE:\n{text[:1500]}\n\n"
                    context = context[:6000]

                    prompt = create_prompt(item.question, context)
                    inputs = self.tokenizer(
                        prompt, return_tensors="pt").to(self.model.device)
                    with torch.no_grad():
                        outputs: Any = self.model.generate(
                            **inputs, max_new_tokens=128,
                            do_sample=False, use_cache=True,
                        )

                    input_length = inputs["input_ids"].shape[1]
                    generated_tokens = outputs[0][input_length:]
                    answer_text = self.tokenizer.decode(
                        generated_tokens, skip_special_tokens=True
                    ).strip()
                    answer_text = clean_answer(answer_text)
                    del inputs, outputs
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()

                    answers.append(
                        MinimalAnswer(
                            question_id=item.question_id,
                            question=item.question,
                            retrieved_sources=item.retrieved_sources,
                            answer=answer_text,
                        )
                    )
            except KeyboardInterrupt:
                print("\nGeneration of answers stopped")

            out_dir = Path(save_directory)
            out_dir.mkdir(parents=True, exist_ok=True)

            output_file = out_dir / results_path.name

            final_output = StudentSearchResultsAndAnswer(
                search_results=answers, k=student_results.k
            )

            with open(output_file, "w", encoding="utf-8") as f:
                f.write(final_output.model_dump_json(indent=2))

            print(f"Saved student_search_results_and_answer to {output_file}")
        except Exception as e:
            print(f"Error during answer_dataset: {e}")

    @staticmethod
    def _categorize(
        gt_file: Path,
        sources: list[MinimalSource],
    ) -> str:
        """
        Return the category ("docs" or "code") of a ground-truth question.

        The dataset file the question comes from is the authoritative
        category (dataset_docs_public.json vs dataset_code_public.json).
        When the file name says nothing, fall back on the extension of the
        cited source.
        """
        name = gt_file.name.lower()
        if "docs" in name:
            return "docs"
        if "code" in name:
            return "code"

        if not sources:
            return "code"

        primary_path = sources[0].file_path.lower()
        if ".md" in primary_path or "docs/" in primary_path:
            return "docs"
        return "code"

    def evaluate(
        self,
        student_search_results_path:
            str = "data/output/search_results/dataset.json",
        dataset_path: str = "datasets_public/public/AnsweredQuestions",
    ) -> None:
        """
        Report recall@k against a ground-truth dataset,
        separated by docs and code.

        The denominator is the number of ground-truth questions, exactly
        like the official moulinette: a question missing from the student
        file counts as a miss instead of being ignored.
        """
        path_results = Path(student_search_results_path)
        path_gt = Path(dataset_path)

        if not path_results.exists() or not path_gt.exists():
            print("Files or directory infindable for evaluation.")
            return

        try:
            with open(path_results, "r", encoding="utf-8") as f:
                data_results = json.load(f)
            student_results = StudentSearchResults.model_validate(data_results)
        except (json.JSONDecodeError, UnicodeDecodeError, OSError) as e:
            print(f"Can't read research results : {e}")
            return
        except Exception as e:
            print(f"Error while results loading: {e}")
            return

        # Index of the student predictions, by question_id.
        predicted: dict[str, list[MinimalSource]] = {
            str(item.question_id): item.retrieved_sources
            for item in student_results.search_results
        }

        # Ground truth: question_id -> sources, and question_id -> category.
        gt_files = ([path_gt] if path_gt.is_file()
                    else sorted(path_gt.rglob("*.json")))

        gt_map: dict[str, list[MinimalSource]] = {}
        gt_category: dict[str, str] = {}

        for gt_file in gt_files:
            try:
                with open(gt_file, "r", encoding="utf-8") as f:
                    data_gt = json.load(f)
                gt_dataset = RagDataset.model_validate(data_gt)

                for q in gt_dataset.rag_questions:
                    q_id = str(q.question_id)
                    sources = getattr(q, "sources", None) or []
                    gt_map[q_id] = sources
                    gt_category[q_id] = self._categorize(gt_file, sources)
            except Exception as e:
                print(
                    "Error : "
                    f"{gt_file}: {e}")

        if not gt_map:
            print("Any reference question found.")
            return

        # The moulinette truncates the retrieved sources to k before matching.
        k = student_results.k

        docs_total = 0
        docs_hits = 0
        code_total = 0
        code_hits = 0
        missing = 0
        unknown = len(set(predicted) - set(gt_map))

        try:
            for q_id, gt_sources in gt_map.items():
                category = gt_category.get(q_id, "code")
                pred_sources = predicted.get(q_id, [])[:k]

                if not pred_sources:
                    missing += 1

                # A question is a hit as soon as one ground-truth source is
                # overlapped by one retrieved source (IoU >= 0.05).
                found = any(
                    check_overlap(pred_src, gt_src)
                    for pred_src in pred_sources
                    for gt_src in gt_sources
                )

                if category == "docs":
                    docs_total += 1
                    docs_hits += int(found)
                else:
                    code_total += 1
                    code_hits += int(found)
        except KeyboardInterrupt:
            print("\nEvaluation stopped")
            return

        total = docs_total + code_total
        if total == 0:
            print("Any question to evaluate.")
            return

        docs_recall = docs_hits / docs_total if docs_total > 0 else 0.0
        code_recall = code_hits / code_total if code_total > 0 else 0.0
        overall_recall = (docs_hits + code_hits) / total

        print(f"\nEvaluation Results (k={k})")
        print("=" * 55)
        if docs_total > 0:
            print(
                f"Documentation Questions ({docs_total:3d}) -> "
                f"Recall: {docs_recall * 100:6.2f}% "
                f"(Objectif: >= 80%) "
                f"{'PASS' if docs_recall >= 0.8 else 'FAIL'}"
                )
        if code_total > 0:
            print(
                f"Code Questions          ({code_total:3d}) -> "
                f"Recall: {code_recall * 100:6.2f}% "
                f"(Objectif: >= 50%) "
                f"{'PASS' if code_recall >= 0.5 else 'FAIL'}"
            )
        print("-" * 55)
        print(f"Overall Recall@{k}: {overall_recall * 100:.2f}%")
        if missing:
            print(
                f"Warning: {missing} question(s) missing from the student "
                "file (counted as failures)."
            )
        if unknown:
            print(
                f"Warning: {unknown} question(s) in the student file are "
                "absent from the ground truth (ignored)."
            )

    def search(
        self, query: str, k: int,
        question_id: str | uuid.UUID | None = None,
        processed_dir: str = "data/processed"
    ) -> None:
        """
        Affichage CLI : path [start:end] pour chaque source trouvee.
        """
        try:
            result = self._search(
                query, k, question_id=question_id, processed_dir=processed_dir)
        except KeyboardInterrupt:
            print("\nRecherche interrompue par l'utilisateur (Ctrl+C).")
            return

        if isinstance(result, list):
            print("Aucun resultat.")
            return

        for src in result.retrieved_sources:
            print(
                f"{src.file_path} [{src.first_character_index}:"
                f"{src.last_character_index}]")

    def answer(
        self, query: str, k: int = 1, question_id: str | None = None
    ) -> None:
        """
        Affichage CLI : question -> reponse (texte uniquement).
        """
        if not query or not query.strip():
            print("Please enter a question")
            return
        if k <= 0:
            print("k must be greater than 0")
            return
        try:
            result = self._answer(query, k, question_id=question_id)
        except KeyboardInterrupt:
            print("\nReponse interrompue par l'utilisateur (Ctrl+C).")
            return
        print(f"{result.question} -> {result.answer}")


cli = CLI()
