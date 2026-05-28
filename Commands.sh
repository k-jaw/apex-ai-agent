#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"
source .venv312/bin/activate

# Show available CLI options.
python GenAI_Agent_code.py --help

# Ingest standards artifacts from a local folder. The folder is gitignored.
python GenAI_Agent_code.py --ingest-folder ./standards_artifacts

# Run a few one-shot questions.
python GenAI_Agent_code.py "Summarize Oracle's standards participation policy."
python GenAI_Agent_code.py "What does the standards library contain?"
python GenAI_Agent_code.py "What are the procedures for standards participation?"
