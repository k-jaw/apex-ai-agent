# Oracle Generative AI Standards Search Agent

This project contains a command-line RAG agent for searching standards content
stored in Oracle Database Vector Search. It uses LangChain for the ReAct agent
loop and the OpenAI Python SDK against OCI Generative AI's OpenAI-compatible
endpoint for chat and embeddings.

## Project Layout

- `GenAI_Agent_code.py` - active CLI entrypoint for ingestion and Q&A.
- `requirements.txt` - Python dependencies needed by the CLI.
- `.env.example` - environment template for local configuration.
- `Commands.sh` - short command examples for local smoke tests.
- `archive/GenAI_Agent_workshop_notebook.ipynb` - historical workshop notebook;
  the Python script is the maintained runnable source.

## Setup

Create or activate a Python 3.12 virtual environment, then install dependencies:

```bash
python3.12 -m venv .venv312
source .venv312/bin/activate
pip install -r requirements.txt
```

Create your local environment file:

```bash
cp .env.example .env
```

Fill in at least:

- `OCI_GENAI_API_KEY`
- `OCI_GENAI_PROJECT_OCID`
- `ORACLE_DSN`
- `ORACLE_USER`
- `ORACLE_PASSWORD`

The `.env` file is ignored by git and should not be shared.

## Ingest Standards Artifacts

The ingestion command expects a folder containing `*.jsonl` files whose names
include either `chunks` or `corpus`. Chunk files are preferred because they are
already prepared for embedding.

```bash
python GenAI_Agent_code.py --ingest-folder ./standards_artifacts
```

For a small test run:

```bash
python GenAI_Agent_code.py --ingest-folder ./standards_artifacts --ingest-max-records 20
```

## Ask Questions

Ask one question and exit:

```bash
python GenAI_Agent_code.py "What are the standards participation procedures?"
```

Start an interactive chat:

```bash
python GenAI_Agent_code.py
```

Print a few rows from the vector table before asking:

```bash
python GenAI_Agent_code.py --show-samples "Summarize the standards library."
```

## Sharing The Project

Best sharing path:

1. Initialize a git repository and commit only the source, docs, and templates.
2. Share via a private GitHub/GitLab repo if the standards content or OCI setup
   is internal.
3. Keep `.env`, virtual environments, browser profiles, generated PDFs, cache
   files, and local standards artifact folders out of the repo.
4. Give collaborators `.env.example`, `README.md`, and a separate secure path
   for any credentials or internal data they need.

If you need a fully reproducible handoff, add a small sanitized sample JSONL
under a `samples/` folder and document the expected Oracle Database version and
schema setup.
# apex-ai-agent
