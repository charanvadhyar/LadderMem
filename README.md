# LadderMem

Budget-controlled hierarchical graph memory with learned, chain-safe forgetting for lifelong conversational LLMs.

LadderMem stores a conversation as a versioned hierarchy (verbatim turns, entity-keyed facts, session summaries, topic and persona abstractions). When storage exceeds a budget, a small learned scorer gives up detail in stages (verbatim, fact, summary, removed) and never lets a superseded fact outlive the fact that replaced it.

This repository holds the method and the evaluation harness used to compare it with full-context reading, RAG, Mem0, A-Mem and heuristic forgetting on LoCoMo and LongMemEval.

## Status

| Part | State |
| --- | --- |
| Data loaders (LoCoMo, LongMemEval) | Working |
| Memory interface | Working |
| Full-context and naive RAG baselines | Working |
| Metrics (F1, BLEU-1, stale rates) | Working |
| Chain-safe demotion rule | Working, with tests |
| LLM client for a vLLM server | Working |
| Judge | Prompt drafted; needs validation against hand labels |
| Memory graph write path, router, scorer | Not started |

## Layout

```
laddermem/
  data/        schema.py, locomo.py, longmemeval.py
  memory/      base.py (interface), full_context.py, rag.py
  graph/       chain.py (levels, supersession chains, chain-safe demotion)
  llm/         client.py (OpenAI-compatible client for vLLM)
  eval/        metrics.py, judge.py, runner.py
  tokens.py    token counting
configs/       default.yaml
scripts/       download_data.sh, run_eval.py
notebooks/     colab_quickstart.ipynb
tests/
```

## Quick start

```bash
pip install -e ".[dev]"
bash scripts/download_data.sh          # LoCoMo and LongMemEval into data/
pytest -q

# Start a reader model (on a GPU machine, e.g. Colab)
vllm serve Qwen/Qwen3-8B --max-model-len 32768 &

# One baseline on two LoCoMo conversations
python scripts/run_eval.py --benchmark locomo --system rag --limit 2 \
    --base-url http://localhost:8000/v1 --model Qwen/Qwen3-8B
```

Results go to `results/<benchmark>/<system>/` as one JSONL line per question plus a `summary.json`.

## Memory interface

Every system implements the same four calls, so the runner treats them alike:

```python
memory.write(turn)                      # ingest one timestamped turn
memory.forget(budget_tokens)            # shrink storage to the budget (no-op for systems without forgetting)
memory.retrieve(question, read_budget)  # return context passages for the reader
memory.stored_tokens()                  # current storage size
```

## Data

Data files are downloaded, not committed.

| Benchmark | Source | Contents |
| --- | --- | --- |
| LoCoMo | `snap-research/locomo`, `data/locomo10.json` | 10 conversations, 5,882 turns, 1,986 questions (446 adversarial) |
| LongMemEval | Hugging Face `xiaowu0162/longmemeval-cleaned` | 500 questions; oracle, S (about 115K tokens of history each) and M variants |

LoCoMo question categories follow the convention used by most follow-up work: 1 multi-hop, 2 temporal, 3 open-domain, 4 single-hop, 5 adversarial.
