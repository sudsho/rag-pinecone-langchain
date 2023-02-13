#!/usr/bin/env bash
# convenience: ingest the sample PDF into the default pinecone index.
set -euo pipefail
python -m src.ingest --pdf data/sample.pdf --namespace federalist
