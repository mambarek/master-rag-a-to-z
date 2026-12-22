# Master RAG from A to Z

Code for the Udemy course **"RAG from A to Z: Master Retrieval-Augmented Generation"**.

In the course you build, step by step, an assistant that answers questions about your own documents: with
sources, with an honest "That is not in the handbook" and with measurable quality. The example is the handbook of
the fictional company Northwind.

Every folder belongs to a lesson and contains the code from the video, an exercise and the solution.

## Setup (lesson 1.2)

1. **Install uv** ([instructions](https://docs.astral.sh/uv/getting-started/installation/)):

   Mac and Linux:
   ```bash
   curl -LsSf https://astral.sh/uv/install.sh | sh
   ```
   Windows (PowerShell):
   ```powershell
   powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
   ```

2. **Get the code and create the environment:**
   ```bash
   git clone https://github.com/mambarek/master-rag-a-to-z.git
   cd master-rag-a-to-z
   uv sync
   ```

3. **Choose a language model**, local or in the cloud. The code speaks the OpenAI-compatible interface, so both
   work the same way.

   *Local with [Ollama](https://ollama.com/download)* (recommended: 16 GB of RAM):
   ```bash
   ollama pull qwen3:8b
   ```
   Set the context length to 4,096 tokens (4k), as measured in the course: in the Ollama app under Settings with
   the slider, or when you start it in the terminal with `OLLAMA_CONTEXT_LENGTH=4096 ollama serve`. Otherwise newer
   versions choose more depending on your graphics memory, and your results differ from the measurements.

4. **Set environment variables** (they only apply in the current terminal).

   Mac and Linux, local with Ollama:
   ```bash
   export LLM_BASE_URL=http://localhost:11434/v1
   export LLM_MODEL=qwen3:8b
   export LLM_API_KEY=ollama
   ```
   Windows (PowerShell):
   ```powershell
   $env:LLM_BASE_URL="http://localhost:11434/v1"
   $env:LLM_MODEL="qwen3:8b"
   $env:LLM_API_KEY="ollama"
   ```
   Ollama does not need a key, but the library expects some text. In the cloud you set the address, the model name
   and the key of your provider. **Never write the key into the code or commit it.**

   More convenient, because it applies in every terminal and in the notebooks: the file `.env`. Copy the template
   and enter your values; the code loads them with `load_dotenv()` from the package `python-dotenv`.
   ```bash
   cp .env.example .env
   ```
   Windows (PowerShell): `Copy-Item .env.example .env`. The file `.env` is listed in `.gitignore` and never goes
   into the repository. Variables set in the terminal take precedence over the file.

   Optional: `LLM_EXTRA_BODY` as JSON for special settings of your server. In `.env.example` it switches off the
   thinking phase of qwen3 on Ollama, so that small local models answer fluently. Not needed if your server already
   runs the model without a thinking phase; leave it out for the cloud.

5. **Check:**
   ```bash
   uv run 01-setup/check.py
   ```
   On the first start the embedding model [`BAAI/bge-m3`](https://huggingface.co/BAAI/bge-m3) downloads (MIT
   license, a little over 2 GB). If everything works, you see an answer from the language model and
   "Embedding model: 1024 numbers".

## Qdrant (from lesson 4.1)

From section 4 on, the vectors live in the vector database [Qdrant](https://qdrant.tech/documentation/). It runs
locally in [Docker](https://docs.docker.com/get-started/get-docker/). Everything it needs is in
`docker-compose.yml`; start it in the course folder:
```bash
docker compose up -d
```
Then Qdrant is at `http://localhost:6333` and its web interface at `http://localhost:6333/dashboard`. Stop it with
`docker compose stop`, continue with `docker compose start`; the data stays in the volume `qdrant_data`. If Qdrant
runs somewhere else, set `QDRANT_URL` (in the terminal or in `.env`).

## Models in section 4

From lesson 4.4 on, the reranker [`BAAI/bge-reranker-v2-m3`](https://huggingface.co/BAAI/bge-reranker-v2-m3)
(Apache-2.0, a little over 2 GB) joins in. It downloads on its first start.

Lesson 4.6 compares more models; each downloads on its first start:
[`Qwen/Qwen3-Embedding-0.6B`](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B) and
[`Qwen/Qwen3-Reranker-0.6B`](https://huggingface.co/Qwen/Qwen3-Reranker-0.6B) (Apache-2.0, about 1.2 GB each),
[`sentence-transformers/paraphrase-MiniLM-L12-v2`](https://huggingface.co/sentence-transformers/paraphrase-MiniLM-L12-v2)
(Apache-2.0) and [`intfloat/e5-small-v2`](https://huggingface.co/intfloat/e5-small-v2) (MIT), about 0.13 GB each.
[`Qwen/Qwen3-Embedding-4B`](https://huggingface.co/Qwen/Qwen3-Embedding-4B) (Apache-2.0, 8 GB, needs more than
8 GB of free memory) is optional. Without a graphics unit the 4B model and the Qwen3 reranker are slow; a run can
take several minutes. Every model gets its own collection in Qdrant (`handbook-<model>`); to tidy up, delete them in
the dashboard (http://localhost:6333/dashboard). Keep `handbook` itself, later lessons need it.

## Vector databases (lesson 4.7)

Lesson 4.7 compares vector databases. Doing Chroma and pgvector yourself is optional; watching is enough for the
comparison. If you join in, you need the group `vector-databases`: FAISS, Chroma and the access to Postgres with
pgvector, 40 packages. Get them with `uv sync --extra vector-databases`. `uv sync` removes every extra you don't name;
if you do other optional lessons as well, name all groups. Without `sync`, `uv run --extra vector-databases python …`
works every time. FAISS 1.15.1 runs on macOS from version 14. Chroma stores its data in the folder `chroma_data/` of
the lesson (not in the repository); the script switches off the usage data that older versions of Chroma send. For
pgvector there is a `docker-compose.yml` of its own in the lesson folder; start it there:
```bash
docker compose up -d
```
Then Postgres 18 with pgvector 1.0.0 runs, reachable only on your computer, on port 5433 (in case a Postgres already
runs on 5432). The image needs a little over 500 MB. User, password and database are called `course`, only for the
course. If your Postgres runs somewhere else, set `PG_URL` (line in `.env.example`). Stop it with
`docker compose stop`, delete everything with `docker compose down -v`, both in the lesson folder; Qdrant stays
untouched. If you go on measuring with psycopg yourself: from the sixth run on, psycopg prepares a query on the
server. In our test a later `SET enable_seqscan = off` on the same connection then had no effect any more.
`with_pgvector.py` therefore sets its settings right when connecting, with a connection of its own per setting.

## Hybrid search in Qdrant (lesson 4.8)

Lesson 4.8 creates a second collection `handbook_hybrid` in Qdrant (`uv run python index.py` in the lesson folder);
`handbook` stays as it is. The Qdrant server computes BM25 itself, so no further package is needed. Part 7 uses the
learned weights of bge-m3: on its first start `m3_sparse.py` loads the file `sparse_linear.pt` (3.5 KB) from the
official model repository, once, with a network. If you have set `HF_HUB_OFFLINE=1`, start this first run without
the variable. Depending on your computer (graphics unit or only CPU), single ranks and with them the numbers can
differ by one question.
Part 6 is optional and shows word forms in OpenSearch. It runs in Docker with a `docker-compose.yml` of its own in
the lesson folder; start `docker compose up -d` there. The image needs a little over 1.3 GB, the server 512 MB of
memory for Java. It is reachable only on your computer (port 9200) and runs without sign-in, only for the course. If
OpenSearch runs somewhere else, set `OPENSEARCH_URL` (line in `.env.example`). Stop it with `docker compose stop`,
delete everything with `docker compose down`, both in the lesson folder; Qdrant stays untouched.

## Chunking (lesson 4.9)

Lesson 4.9 works with a second collection of texts: eight British employment laws from
[legislation.gov.uk](https://www.legislation.gov.uk), turned into Markdown, in the folder `laws/` of the lesson
(version dates and origin in `SOURCE.txt`; Open Government Licence v3.0; practice text, not legal advice). The
questions in `test_set_laws.jsonl` fit exactly these versions; they are worded automatically, and evidence and anchor
stand word for word in the law. `uv run python fetch_laws.py` loads the current versions into `laws_new/` and reports
what has changed; `laws/` stays as it is. The measurements create the collection `law_chunks` in Qdrant and overwrite
it with every command; `handbook` and `handbook_hybrid` stay as they are. Every command of `measure.py` embeds its
variants anew, which takes a few seconds per variant, a little over 20 for the semantic ones. `with_frameworks.py`
needs the extra `frameworks` (`uv sync --extra frameworks`).

Lesson 4.10 uses the laws, the test set and the code from 4.9; its measurements create the collections `law_units`,
`law_children` and `law_parents` in Qdrant and overwrite them with every command. The context sentences are ready in
`contexts.jsonl`, generated automatically with qwen3:8b and not checked by hand. If you generate them anew with your
own model (`uv run python context_sentences.py generate`, with `LLM_*` from `.env`), you get a file of its own per
model, such as `contexts_qwen3-8b.jsonl`; after an interruption it goes on with the missing ones. The measurements
always use `contexts.jsonl`: copy your file over it to measure with it; `git checkout contexts.jsonl` in the lesson
folder brings back the included one.

Lesson 4.11 creates the collection `rewrite_measure` in Qdrant. The rewrites of the questions are ready in
`rewrites.jsonl`, generated automatically with qwen3:8b and not checked by hand. `uv run python rewrite.py generate`
writes a file of its own with your model (`LLM_*`), such as `rewrites_qwen3-8b.jsonl`; measure it with
`REWRITES=rewrites_qwen3-8b.jsonl uv run python compare.py hyde`.

Lesson 4.12 creates the collection `after_retrieval` in Qdrant. The answers are ready in `answers.jsonl` (generated
automatically with qwen3:8b, not checked by hand), the judgments in `judgments.jsonl` (judge: a larger local
model). `uv run python after_retrieval.py generate` writes a file of its own with your model, such as
`answers_qwen3-8b.jsonl`; after an interruption it goes on with the missing ones. `uv run python judge.py judge`
judges the answers with the model from `JUDGE_MODEL` (see `.env.example`) and writes `judgments_<judge>.jsonl`;
beforehand it checks whether the judge reads the longest message whole. To measure, write `ANSWERS=…` and
`JUDGMENTS=…` in front of `uv run python compare.py`; only `compare.py costs` works without judgments.

From lesson 6.1 on, the assistant runs as a web API. It needs two keys of your own in `.env`, `API_KEY_EVERYONE` and
`API_KEY_HR`; how to create them is in `.env.example`.

Lesson 6.4 is optional: Langfuse needs about 4 GB of memory. If you want to join in, get the package with
`uv sync --extra langfuse` and, in the folder `06-production/6.4-langfuse`, first run `uv run python set_up.py`,
then `docker compose up -d`. Everything else is in `docker-compose.yml`.

In lesson 6.5, `timing.py` and `models.py` need Ollama: the times come from Ollama's own interface, the
OpenAI-compatible one does not deliver them. The answer cache lives in Qdrant in the collection `answer_cache`;
`uv run python measure_cache.py clear` empties it. The measurements in `measure_cache.py` write to a collection of
their own, `answer_cache_measurement`; the API never reads it. For `models.py` you get the two smaller models with
`ollama pull qwen3:4b-instruct-2507-q4_K_M` and `ollama pull qwen3:1.7b` (together about 4 GB, `ollama rm` removes
them again). `tools.py` (optional) needs the extra `frameworks` (`uv sync --extra frameworks`).

In lesson 6.6, `timing_attack.py` needs the running API (port 8080) and `vector_leak.py` the collection
`answer_cache`; `timing_attack.py` first deletes all points in it, the collection stays. `erase.py` asks for the
search terms instead of taking them as an argument, and erases only while the API is stopped. Part 7 is optional:
Presidio needs numpy below 2.5 and therefore runs in an environment of its own, in the folder of the lesson with
`uv run --no-project --python 3.12 --with-requirements presidio.txt python measure_detection.py presidio` (the first
time about 50 packages, among them the English model of spaCy). Both sets with personal data were generated by a
language model; all items are made up: emails under `example.com` and `example.org`, phone numbers from the ranges
Ofcom keeps for TV and radio drama, IBANs with `XXXX` as the bank code or the well-known example IBAN.

In lesson 6.7 the folder starts with the test set from 6.6, so that in part 5 you see the same numbers as in the
video. The corrected version is in `correction/test_set.jsonl`; part 5 copies it over `test_set.jsonl` and creates the
new reference with `uv run python gate.py --reference --run run_before.json`. Runs (`run*.json`) and the reference
stay local. Part 3 briefly changes `handbook/work.md` (from `06-production/6.3-tracing-evals/change/`); afterwards you
restore the file in the folder of the lesson with `git checkout -- ../../handbook/work.md`, without indexing again.
Part 6 changes one line in `RULES` (`assistant.py`); the repository keeps the old line, and the exercise starts from
the state without this change (`git checkout -- assistant.py`).

In lesson 7.3 a second program uses our MCP server: [ollmcp](https://github.com/jonigl/mcp-client-for-ollama), a chat
in the terminal for Ollama. It is not part of the project. Start it in the folder `07-agents/7.3-mcp-server` with
`uvx --from mcp-client-for-ollama==0.35.1 ollmcp --servers-json ollmcp.json --model qwen3:8b` and then type `/tm`:
it switches off the thinking phase, as `reasoning_effort` does in our own code.

Lesson 8.4 is optional and needs a few things more:
- **Packages:** `uv sync --extra multimodal`. If you also do 6.4: `uv sync --extra langfuse --extra multimodal`,
  because `uv sync` removes every extra you don't name. Without `sync`, `uv run --extra multimodal python …` works
  every time too.
- **Tesseract** for the OCR, with the English language data that comes with it:
  macOS with [Homebrew](https://brew.sh): `brew install tesseract`.
  Linux (Debian, Ubuntu): `sudo apt install tesseract-ocr`.
  Windows: the [installer from UB Mannheim](https://github.com/UB-Mannheim/tesseract/wiki).
  If the program is not in the `PATH`, put its path into your `.env` as `TESSERACT` (line in `.env.example`).
  Not tried on Windows.
- **The vision model:** `ollama pull qwen3-vl:8b-instruct` (6.2 GB, Apache-2.0). It runs in the same server as the
  text model, that is at the address from `LLM_BASE_URL`; with a cloud provider 8.4 does not work like this.
- **The model for the search in the page image:** [`perplexity-ai/pplx-embed-v2-late-0.6b`](https://huggingface.co/perplexity-ai/pplx-embed-v2-late-0.6b)
  (MIT license, 2.4 GB). Copy the line `PAGE_MODEL` from `.env.example` into your `.env`. It downloads at the
  first `index`. Without graphics acceleration it needs about 5 to 7 seconds per page, so a good minute for the
  twelve pages.
- **With 16 GB of memory**, start Ollama with `OLLAMA_MAX_LOADED_MODELS=1`, so that only one model is in memory:
  `OLLAMA_CONTEXT_LENGTH=4096 OLLAMA_MAX_LOADED_MODELS=1 ollama serve`. Windows (PowerShell):
  `$env:OLLAMA_CONTEXT_LENGTH=4096; $env:OLLAMA_MAX_LOADED_MODELS=1; ollama serve`.
- **Docling** (`docling_trial.py`) runs in an environment of its own; the packages are named at the top of the file.
  Start it in the folder of the lesson with `uv run docling_trial.py`, about 1.1 GB of packages. On the first start
  Docling downloads its layout models from Hugging Face (`docling-project/docling-layout-heron`,
  `docling-project/docling-models`) and the models of its OCR from ModelScope (`modelscope.cn/models/RapidAI/RapidOCR`,
  about 60 MB).
- The twelve pages are ready-made PNGs in `images/`. `make_images.py` shows how they were made; it draws with a font
  of your system, there is no font file in the repository.
- **Clean-up:** `uv run --extra multimodal python multimodal.py clean-up` deletes the three collections of 8.4 in
  Qdrant.

Lesson 8.5 is optional and needs nothing new. `cag.py` checks whether the handbook fits into the 4,096 tokens you
set in the setup; if you set more, also change `CONTEXT` in `cag.py`. From the second question on, Ollama does not
compute the same start again; it reports this as `cached_tokens`. Some cloud providers only cache from a minimum
length of the prompt, and then it says 0 there. The profiles from `user_profile.py` are in the folder `profiles/` of
the lesson and do not go into the repository.

Lesson 9.1 needs the extra `frameworks`: LlamaIndex and LangChain with fixed versions, 43 packages. Get them with
`uv sync --extra frameworks`; if you also do 4.7, 6.4 and 8.4, name them all: `uv sync --extra vector-databases
--extra langfuse --extra multimodal --extra frameworks`. In the folder of the lesson, `uv run python
with_llamaindex.py index` creates a collection of its own, `handbook_llamaindex`, in Qdrant; `uv run python
with_llamaindex.py clean-up` deletes it again. `five_lines.py` writes the path of your files into every prompt; your
numbers can therefore differ a little from the video.

Lesson 9.2 is optional and needs the extra `haystack-dspy`: Haystack and DSPy with fixed versions, 21 packages. Get
them with `uv sync --extra haystack-dspy`; if you do everything, name all five: `uv sync --extra vector-databases
--extra langfuse --extra multimodal --extra frameworks --extra haystack-dspy`. Both tools go to the internet on their
own: Haystack sends usage data, DSPy loads a price list on the first call. The scripts of the lesson switch both off
themselves before the import (the two variables are in `.env.example`). In the folder of the lesson, `uv run python
with_haystack.py index` creates a collection of its own, `handbook_haystack`, in Qdrant; `uv run python
with_haystack.py clean-up` deletes it again. `optimize.py` runs for up to half an hour, for us 14 minutes (17 with
loading); `optimized.json` and `proposals.json` from the run in the video are already in the folder, a new run
overwrites them. `where_to.py` shows what happens without the two variables; it only starts when `HTTPS_PROXY` and
`HTTP_PROXY` point to the network guard (`uv run python net_guard.py --log measurements/net.log` in a second
terminal), which refuses every connection.

Lesson 10.1 needs nothing new. `uv run python reading.py --cost` works out the costs without a model. The
measurement sets the window for each request itself (up to 32,768 tokens); the 4,096 from your setup stay as they
are. It needs Ollama and takes us almost six minutes; with 16 GB of memory use `--up-to 14000`. The laws from 4.9
serve as filler text; `purchasing.md` with the injected text from 5.3 does not go to the model.

Lesson 10.2 needs nothing new. In the lesson folder you build once what 6.7 and 8.2 needed:
`uv run python check.py`, `uv run python index.py`, `uv run python database.py` and `uv run python courses.py
--create`. Then the API starts with `uv run uvicorn api:app --port 8080`, and `uv run python chat.py` asks it in the
terminal. `measure.py` needs the same steps, but no running API. A run over all 209 cases takes us 7.5 to 14 minutes
per variant, all four with `security` about 46 minutes. `measure.py checkpoint` compares with your runs from 8.2:
there `measure.py run cascade` and `measure.py run cascade --old` must have run once. Project ideas and the list of
what you change for your own data are in `project_ideas.md` and `exercise.md`.

## Notebooks

Open the folder `master-rag-a-to-z` in VS Code and choose the environment `.venv` as the notebook kernel. The
notebooks are in the folder of their lesson; files like `handbook/` are right next to them.

## Lessons

| Lesson | Folder | Content |
|---|---|---|
| 1.2 Setup | `01-setup` | `check.py`: checks the language model and the embedding model |
| 1.3 What RAG is and what it's for | `01-setup` | `terms.py`: tokens, context window, temperature, knowledge cutoff and hallucination on your own model (the first start downloads the tokenizer of qwen3, about 11 MB) |
| 1.4 Architecture and building blocks | `01-setup` | `building_blocks.py`: `pipelines` builds the index once and then answers questions, with the time per stage; `models` shows what a different embedding model does (the first time `--download`, about 620 MB) |
| 2.1 Why models make up facts | `02-rag-by-hand/2.1-why-rag` | `context.py`: the same question without and with knowledge |
| 2.2 Embeddings and similarity search | `02-rag-by-hand/2.2-embeddings` | measure similarity, search the handbook |
| 2.3 Loading and splitting documents | `02-rag-by-hand/2.3-documents` | split by headings and by sentences, with overlap |
| 2.4 Prompt, answer, sources | `02-rag-by-hand/2.4-answer` | `rag.py`: the first knowledge assistant with sources |
| 2.5 Tokens and the context budget | `02-rag-by-hand/2.5-context-budget` | `budget.py`: `count` shows where the tokens in the prompt go (counted locally, checked by the server); `chunks`, `time`; `too-long` shows what happens when the answer has no room left; `budget` reserves room for the answer and fills the rest with the best chunks |
| 2.6 Loading other sources | `02-rag-by-hand/2.6-other-sources` | `sources.py`: clean and measure a PDF (`pdf`, `measure`, with the test set from 3.1); Word, HTML, database and table as sections with metadata (`files`); a small website with robots.txt, crawler and API (`web`); everything together without duplicates (`all`); optional `with_docling.py` (about 1.1 GB of packages) |
| 3.1 Building a test set | `03-measure-first/3.1-test-set` | test questions by hand and from the model (`suggest.py`), check script `check_test_set.py` |
| 3.2 Measuring retrieval | `03-measure-first/3.2-retrieval` | `measure.py`: hit rate, MRR and nDCG; test set with everyday questions |
| 3.3 Grading answers with an LLM judge | `03-measure-first/3.3-answers` | model as judge, judgment checked with Pydantic, checking the judge itself |
| 3.4 Eval terms and tools | `03-measure-first/3.4-eval-terms` | optional with their own environment: `with_ragas.py` (four ragas metrics, `statements` shows the steps in between), `with_deepeval.py` (answers as pytest tests, five metrics); `side_by_side.py` compares judge, ragas and deepeval (results in `example/`, runs without the packages) |
| 4.1 A vector database with Qdrant | `04-improving-retrieval/4.1-qdrant` | store points, search just as well, search with filters |
| 4.2 Structure-aware chunking with provenance | `04-improving-retrieval/4.2-structure-chunking` | cut at headings, measure honestly against fixed length, answer with the source |
| 4.3 Hybrid search | `04-improving-retrieval/4.3-hybrid-search` | BM25 by hand, measure RRF and weighted fusion, find identifiers like F-24 |
| 4.4 Reranking with a cross-encoder | `04-improving-retrieval/4.4-reranking` | a cross-encoder by hand, reorder the first 10 candidates, measure Hit@1 and time |
| 4.5 Comparing experiments, spotting noise | `04-improving-retrieval/4.5-experiments` | log every run with its settings, compare runs question by question, spot chance with a bootstrap |
| 4.6 Choosing embedding and reranker models | `04-improving-retrieval/4.6-choosing-models` | candidates in `models.py`, one collection per model, runs with `--model` and `--reranker` compared question by question against bge-m3; `api_model.py` measures a model behind an OpenAI-compatible interface; `shrink.py`: fewer numbers (Matryoshka), int8 and binary by hand, binary quantization in Qdrant with rescoring |
| 4.7 Vector databases compared | `04-improving-retrieval/4.7-vector-databases` | the same vectors in FAISS, Chroma and pgvector, each time against the exact search by hand; IVF next to HNSW (`with_faiss.py`), speed with 100,000 generated vectors (`speed.py`), filters in Chroma and in SQL |
| 4.8 Hybrid search in Qdrant | `04-improving-retrieval/4.8-hybrid-qdrant` | the server computes BM25 (sparse vector and full-text index), fusion in the database against ours from 4.3, the constant k, English word forms (`forms.py`, optionally with OpenSearch in `with_opensearch.py`), learned weights with bge-m3 sparse (`m3_sparse.py`) |
| 4.9 Chunking strategies compared | `04-improving-retrieval/4.9-chunking` | eight British employment laws as a second, larger collection with 64 questions; fixed size with overlap, recursive, semantic and by structure, all in tokens of bge-m3; compare sizes only at the same budget; count how many evidence sentences get cut; nine comparisons one by one and strictly, step by step; optionally with LangChain and LlamaIndex (`with_frameworks.py`) |
| 4.10 More context per chunk | `04-improving-retrieval/4.10-more-context` | search small, deliver big (parent-child, in Qdrant with groups and lookup), sentence window, context sentences from the language model (contextual retrieval); all at the same budget with the same delivery rule, and counting whether the sentence before and after the evidence comes along; optionally with LangChain and LlamaIndex (`with_frameworks.py`) |
| 4.11 Rewriting the question | `04-improving-retrieval/4.11-query-rewriting` | the language model rewrites the question before the search: rephrase, several versions (multi-query, RAG fusion), a preliminary answer first (HyDE), ask more generally (step-back); measured dense and with BM25, with the costs; optionally with LangChain and LlamaIndex (`with_frameworks.py`) |
| 4.12 After retrieval | `04-improving-retrieval/4.12-after-retrieval` | what happens to the hits before the prompt: order of the chunks (lost in the middle, edges order), distractors, less context (smaller budget, sentence filter, selection by the model); 19 conditions, answered by qwen3:8b and graded by a judge, with tokens and seconds; optionally with LangChain and LlamaIndex (`with_frameworks.py`) |
| 5.1 Citations required, and "I don't know" | `05-reliable-answers/5.1-citations` | first the evidence, then the decision; the code checks the evidence word for word; counting inventions and refusals |
| 5.2 Permission filters before the search, with a leak test | `05-reliable-answers/5.2-permissions` | access per file, Qdrant and BM25 only with allowed chunks, leak test over the whole list with a counter-check |
| 5.3 Prompt injection from documents | `05-reliable-answers/5.3-prompt-injection` | the model checks chunks before the search, suspicious ones go into quarantine, injection test and variants that get through; detour: poisoned documents (false facts instead of instructions) and approving the files by checksum (`approve.py`, `poisoned.py`) |
| 6.1 FastAPI with streaming | `06-production/6.1-fastapi-streaming` | a web API with one key per role, the answer as server-sent events only after the check, measuring honestly what the stream brings |
| 6.2 Incremental indexing | `06-production/6.2-incremental-indexing` | a fingerprint as the ID, comparing with Qdrant using sets, a memory for the check: only what is new is embedded and checked |
| 6.3 Tracing and evals as a quality gate | `06-production/6.3-tracing-evals` | a trace with spans for every request, the trace ID in the header, the test set as a gate: comparison with a reference, exit code 1 when red |
| 6.4 Tracing with Langfuse (optional) | `06-production/6.4-langfuse` | running Langfuse yourself with Docker Compose, the same spans also sent to Langfuse, traces in the browser as a tree and a timeline |
| 6.5 Cost, latency, caching | `06-production/6.5-cost-latency-caching` | where the time in the model goes, prefix caching in the model server, a cache for the same prompt, an answer cache for similar questions with a check step and its own state per role, smaller models through the gate; ready-made caches from LangChain (optional) |
| 6.6 Data protection | `06-production/6.6-privacy` | what the assistant stores about people: vectors and response times reveal more than the text, a request for erasure in every place the script knows, the others named; finding personal data with rules, a language model and Presidio (optional), measured on a test set; traces masked and kept for a limited time, only questions and answers without personal data and without sensitive topics in the cache, a notice for the users |
| 6.7 Systematic debugging | `06-production/6.7-debugging` | first the measurement, then the layers in order, the first error counts: the trace stores candidates, ranks and tokens, `debugging.py` checks one case layer by layer and counts all errors of a run, test corrections with a reason, one change measured question by question (better, worse, same) |
| 7.1 Tool calling from scratch | `07-agents/7.1-tool-calling` | three tools with a schema from Pydantic, the loop by hand: the model asks for tools, our code runs them, acting only after asking the person |
| 7.2 A search agent with LangChain | `07-agents/7.2-langchain-agent` | the same agent with `create_agent`: tools with `@tool`, the person in the context instead of the schema, round limit and question to the person as middleware, resuming after the question |
| 7.3 The assistant as an MCP server | `07-agents/7.3-mcp-server` | the same three tools as an MCP server over stdio: the server asks the person itself (elicitation), the agent from 7.2 gets its tools from the server, a second program uses the same server, a file lock against double requests |
| 7.4 Agentic RAG: check the hits, otherwise search again | `07-agents/7.4-crag` | Corrective RAG in the search tool: the model checks the first three hits, otherwise the first ten, otherwise it searches with a rephrased question, otherwise fallback; first by hand, then as a graph with LangGraph; measured without and with CRAG |
| 7.5 Router and multi-hop (optional) | `07-agents/7.5-router` | the router decides: no search, one search or a search in several steps, at most three; search without an index "just in time" |
| 8.1 Conversational RAG | `08-more-rag-types/8.1-conversation` | follow-up questions with a chat history in the API from 6.1: the server rewrites the follow-up question into a standalone question, only then does it search |
| 8.2 SQL RAG and self-query | `08-more-rag-types/8.2-tables` | questions to tables in SQLite: text-to-SQL with five safeguards, filters from the question (self-query), a router behind the handbook |
| 8.3 GraphRAG and LightRAG (optional) | `08-more-rag-types/8.3-graph` | a knowledge graph by hand with networkx, local and global search, LightRAG with the course model; measured when it is worth it |
| 8.4 Multimodal (optional) | `08-more-rag-types/8.4-multimodal` | four ways for pages as images: OCR with Tesseract, a transcript by a vision model, search in the page image with late interaction (MaxSim), the answer straight from the image; a check per page against hidden instructions; Docling as the tool from practice |
| 8.5 Memory and CAG (optional) | `08-more-rag-types/8.5-memory-cag` | Cache-Augmented Generation: the whole handbook in the prompt, the server computes the same start only once; a memory across conversations as a profile with fixed fields, evidence, and deletion by command; the LangGraph store as the ready-made tool |
| 9.1 The same pipeline with LlamaIndex and LangChain | `09-frameworks/9.1-llamaindex-langchain` | RAG in five lines with the defaults of a framework; our pipeline from the building blocks of LlamaIndex and LangChain, set up like ours; a recorder shows what really goes to the model; everything measured against our assistant |
| 9.2 Haystack, DSPy, managed RAG services (optional) | `09-frameworks/9.2-haystack-dspy-services` | a network guard shows where a framework wants to go on its own; our pipeline from Haystack components, permission filters that do not get lost at call time; DSPy with a signature instead of a prompt; an optimizer only on practice questions of its own; everything measured against our assistant |
| 10.1 When not to use RAG, when not to use an agent | `10-wrap-up/10.1-when-not-rag` | what grows when everything goes into the prompt: loading, reading, writing and memory measured per window, plus the cost per question as the documents grow; a decision guide between RAG, the whole prompt, fine-tuning, a fixed flow and an agent |
| 10.2 Putting it all together, and project ideas | `10-wrap-up/10.2-all-together` | the finished assistant: everything that won in the course in one pipeline for API and measurement, with rules where the stages meet; measured against the state from section 6, with a gate; project ideas with data you are allowed to use |

More lessons follow as the course grows.

## Notes

- Answers from language models vary. Your output can differ from the video.
- Code and texts were created with AI assistance and reviewed by the course author.
- License: [MIT](LICENSE). The handbook of the company Northwind is entirely fictional.
