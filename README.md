*This project has been created as part of the 42 curriculum by ndebavel.*

# RAG against the machine

A Retrieval-Augmented Generation (RAG) system that answers technical questions
about the vLLM codebase. The pipeline ingests and indexes a codebase, retrieves
the most relevant snippets for a question, hands them to a small local model to
generate a grounded answer, and measures retrieval quality with recall@k.

## Description

This project implements a full RAG pipeline on the vLLM 0.10.1 repository:

1. **Indexing** – ingests Markdown and Python files from `data/raw/`, chunks them
   with two distinct strategies (one for code, one for text), and persists a
   searchable index under `data/processed/`.
2. **Retrieval** – given a question, returns the top-k most relevant source
   locations (file path + character range) using BM25 lexical search.
3. **Answer generation** – feeds the retrieved snippets to Qwen/Qwen3-0.6B to
   produce a short, grounded answer.
4. **Evaluation** – reports recall@k against a ground-truth dataset, separated
   by documentation and code questions.

The system is driven by a Python Fire CLI and must reach at least 80% recall@5
on docs questions and 50% on code questions.

## Table of contents

- [Requirements](#requirements)
- [Installation](#installation)
- [Usage](#usage)
- [Example usage](#example-usage)
- [System architecture](#system-architecture)
- [Chunking strategy](#chunking-strategy)
- [Retrieval method](#retrieval-method)
- [Performance analysis](#performance-analysis)
- [Design decisions](#design-decisions)
- [Challenges faced](#challenges-faced)
- [Resources](#resources)

> Note: the vLLM corpus, public datasets and evaluation tooling are not included in this repository. Place a corpus under `data/raw/` to run the pipeline.

## Requirements

- Python 3.12+
- [uv](https://github.com/astral-sh/uv) (project and package manager)
- Enough disk space for the deep-learning stack and model weights (several GB)

Dependencies are declared in `pyproject.toml` and locked in `uv.lock`.

## Installation

```bash
uv sync --python 3.12
```

The Makefile exposes the standard targets:

```bash
make install   # install dependencies with uv
make lint      # flake8 + mypy checks
make clean     # remove __pycache__, .mypy_cache, .pyc
```

## Usage

Every command runs through `uv run python -m src <command> [options]`.

| Command | Purpose |
|---------|---------|
| `index` | Ingest `data/raw/` and build the index under `data/processed/` |
| `search` | Return top-k sources for a single query |
| `search_dataset` | Run search over a whole dataset, write `StudentSearchResults` JSON |
| `answer` | Answer a single query using retrieved context |
| `answer_dataset` | Generate answers for a dataset, write `StudentSearchResultsAndAnswer` JSON |
| `evaluate` | Report your own recall@k against a ground-truth dataset (self-testing) |

All input and output paths are configurable CLI arguments; nothing is hard-coded.

### Example usage

Index the corpus once:

```bash
uv run python -m src index --max_chunk_size 2000
```

Search a dataset (scope `--save_directory` by dataset to avoid overwriting):

```bash
uv run python -m src search_dataset \
  --dataset_path datasets_public/public/UnansweredQuestions/dataset_docs_public.json \
  --k 5 \
  --save_directory data/output/search_results/docs
```

Score with the official moulinette:


Generate answers:

```bash
uv run python -m src answer_dataset \
  --student_search_results_path data/output/search_results/docs/dataset_docs_public.json \
  --save_directory data/output/answers-docs
```

Evaluate answers with the moulinette:


Self-evaluate with the `evaluate` command. Always evaluate the docs and the
code datasets **separately**: the two sets have different objectives (80% and
50%), so a merged report is not comparable to them.

```bash
uv run python -m src evaluate \
  --student_search_results_path data/output/search_results/docs/dataset_docs_public.json \
  --dataset_path datasets_public/public/AnsweredQuestions/dataset_docs_public.json

uv run python -m src evaluate \
  --student_search_results_path data/output/search_results/code/dataset_code_public.json \
  --dataset_path datasets_public/public/AnsweredQuestions/dataset_code_public.json
```

The command follows the official moulinette semantics: the denominator is the
number of ground-truth questions, a question missing from the student file
counts as a miss, and the docs/code split comes from the dataset file the
question belongs to.

## System architecture

The project is organized as a Python package under `src/`, runnable as
`uv run python -m src <command>`.

- `src/CLI.py` – Python Fire CLI orchestrating every stage (`index`, `search`,
  `search_dataset`, `answer`, `answer_dataset`, `evaluate`).
- `src/utils.py` – I/O helpers (`load_chunks`, `build_source_map`,
  `get_text_from_source`), prompt building (`create_prompt`), answer cleanup
  (`clean_answer`), and source overlap checking (`check_overlap`).
- `src/chunk_markdown.py` – Markdown/text chunking using `chonkie.RecursiveChunker`.
- `src/chunk_python.py` – Python code chunking using the `ast` module
  (class/function-aware, with file/class/function headers).
- `src/minimal_source.py` – Pydantic `MinimalSource` model
  (`file_path`, `first_character_index`, `last_character_index`).
- `src/search_results_and_answers.py` – Pydantic `MinimalSearchResults` and
  `MinimalAnswer` models.
- `src/student_results.py` – Pydantic `StudentSearchResults` and
  `StudentSearchResultsAndAnswer` models.
- `src/rag_dataset.py` – Pydantic `RagDataset` model for question datasets.

Data flows: `index` → `data/processed/` (BM25 index + `chunks.json`) →
`search`/`search_dataset` → `data/output/search_results/` → `answer_dataset` →
`data/output/answers-*`.

## Chunking strategy

Two distinct strategies are implemented, because code and text do not break
apart the same way:

- **Markdown/text** – `chunk_markdown.py` uses `chonkie.RecursiveChunker` with
  a configurable `chunk_size` (default 2000, capped at 1900 to stay under the
  moulinette `max_context_length` of 2000 characters). Each chunk keeps its
  source file path and character span.
- **Python code** – `chunk_python.py` uses Python's `ast` module to split on
  class and function boundaries. Each chunk is prefixed with a header
  (`File name`, `Class name`, `Function name`) so the model receives structural
  context. Chunks longer than `chunk_size` are recursively re-chunked with
  `chonkie`.

The index is persisted under `data/processed/` as a BM25 index plus a
`chunks.json` mapping each chunk to its text and source location.

## Retrieval method

Retrieval uses **BM25** (lexical, term-frequency based) via the `bm25s`
library:

- The corpus is tokenized and indexed once at indexing time.
- A query is tokenized and matched against the index; the top-k results are
  returned ranked by BM25 score.
- Each result is a `MinimalSource` with `file_path` and the exact character
  range it covers. The path must match the corpus verbatim (e.g.
  `data/raw/vllm-0.10.1/docs/features/lora.md`), because the grader compares
  paths exactly.
- Overlap with ground truth is measured with IoU >= 0.05: retrieving a chunk
  that covers the right region of the right file is enough.

## Performance analysis

Measured on the public reference datasets with `k = 5`:

| Set | Questions | Recall@5 | Objective | Status |
|-----|-----------|----------|-----------|--------|
| Docs | 100 | 81.00% | >= 80% | ✅ |
| Code | 99 | 59.6% | >= 50% | ✅ |

- Indexing time: well under the 5-minute limit for the whole corpus.
- Retrieval throughput: well under 90 seconds for 200 questions (BM25 is fast;
  the bottleneck is answer generation with Qwen/Qwen3-0.6B, ~16-18s per
  question).
- Answer generation was capped at `max_new_tokens=128` and context truncated
  to 1500 chars per source / 6000 chars total to avoid GPU OOM on the campus
  4GB GPU.

## Design decisions

- **BM25 over TF-IDF**: simple, fast, effective for keyword-heavy technical
  questions about code identifiers and docs.
- **ast-based Python chunking**: preserves class/function structure so the
  model can ground answers in the right symbol rather than raw text windows.
- **Qwen/Qwen3-0.6B**: mandatory model per the subject; small enough to run on
  the campus GPU, with known reasoning limits that motivated the concise
  1-3 sentence prompt style.
- **Pydantic data models**: `MinimalSource`, `MinimalSearchResults`,
  `MinimalAnswer`, `StudentSearchResults`, `StudentSearchResultsAndAnswer`,
  `RagDataset` enforce type safety between stages as required by the subject.
- **Python Fire CLI**: single entry point `uv run python -m src <command>` with
  configurable arguments for every path.
- **tqdm progress bars**: on `search_dataset` and `answer_dataset` for
  long-running operations.

## Challenges faced

- **GPU memory (OOM)**: generating answers with full source context caused CUDA
  allocation failures on the 4GB GPU. Fixed by capping context per source
  (1500 chars) and total context (6000 chars), plus `torch.cuda.empty_cache()`
  between questions.
- **Qwen reasoning tags**: the model emitted `<|...|>` reasoning traces instead
  of direct answers. Fixed by cleaning the output (`clean_answer`) and adding
  `/no_think` to the prompt.
- **Empty / "insufficient context" answers**: the first prompt version forced
  the model to refuse when context seemed incomplete, producing 0 valid answers.
  Relaxed the prompt to answer from docs + code without an imposed refusal.
- **Path matching**: `file_path` must match the corpus exactly; any prefix
  difference invalidates the whole output.
- **Moulinette compatibility**: the official binary expects `k` consistency
  between the student file and the grading call, and `AnsweredQuestions`
  (ground truth) vs `UnansweredQuestions` (to solve) must not be mixed.

## Resources

- [RAG introduction – Stéphane Robert](https://blog.stephane-robert.info/docs/developper/programmation/python/rag-introduction/)
- [RAG chunking – Stéphane Robert](https://blog.stephane-robert.info/docs/developper/programmation/python/rag-chunking/)
- [Embeddings – Stéphane Robert](https://blog.stephane-robert.info/docs/developper/programmation/python/embeddings/)
- [Qwen/Qwen3-0.6B on Hugging Face](https://huggingface.co/Qwen/Qwen3-0.6B)
- [bm25s](https://github.com/xlg-team/bm25s)
- [chonkie](https://github.com/dave1010/chonkie)
- [Python Fire](https://github.com/google/python-fire)
- [Pydantic](https://docs.pydantic.dev/)

### Use of AI

AI tools were used as coding assistance, in line with the 42 learner rules:

- **Drafting and refining the RAG pipeline** (`CLI.py`, `chunk_markdown.py`,
  `chunk_python.py`, `utils.py`) – structure, type hints, error handling.
- **Prompt engineering** – rewriting `create_prompt` and `clean_answer` to get
  grounded, concise answers from Qwen instead of reasoning traces or refusals.
- **Debugging** – fixing OOM, mypy/flake8 lint errors, and moulinette format
  mismatches (`k`, `file_path`, dataset scoping).
- **README writing** – this document was drafted with AI assistance and reviewed
  manually.

All AI-generated code was read, tested, and understood before being kept. No
AI-generated content was copied without verification.
