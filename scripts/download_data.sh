#!/usr/bin/env bash
# Download the benchmark files into data/. Safe to re-run: existing files are kept.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p data/locomo data/longmemeval

fetch() {  # fetch URL DEST
  if [ -s "$2" ]; then echo "exists: $2"; return; fi
  echo "downloading: $2"
  curl -fSL --retry 3 -o "$2.part" "$1" && mv "$2.part" "$2"
}

fetch https://raw.githubusercontent.com/snap-research/locomo/main/data/locomo10.json \
      data/locomo/locomo10.json

HF=https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/resolve/main
fetch "$HF/longmemeval_oracle.json"    data/longmemeval/longmemeval_oracle.json
fetch "$HF/longmemeval_s_cleaned.json" data/longmemeval/longmemeval_s_cleaned.json
# The M variant is large; uncomment when needed.
# fetch "$HF/longmemeval_m_cleaned.json" data/longmemeval/longmemeval_m_cleaned.json

mkdir -p data/memoryagentbench
fetch https://huggingface.co/datasets/ai-hyz/MemoryAgentBench/resolve/main/data/Conflict_Resolution-00000-of-00001.parquet \
      data/memoryagentbench/Conflict_Resolution.parquet

echo "done"
