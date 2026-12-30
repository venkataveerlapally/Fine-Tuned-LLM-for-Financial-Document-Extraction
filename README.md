# Fine-Tuned LLM for Financial Document Extraction

QLoRA fine-tuning of **Qwen2.5-7B-Instruct** to turn invoice OCR text into structured JSON,
served with **vLLM + FastAPI + Docker** on a single GPU.

```
OCR text ──► FastAPI /extract ──► vLLM (fine-tuned Qwen2.5-7B, continuous batching) ──► JSON
```

## Status

- Benchmark results (extraction F1, throughput, latency) are not published in this repo yet.
  The scripts below produce them.
- The source files are currently all in the repo root, but the code imports them from `ie/`,
  `scripts/`, `serve/` and `tests/`. Run the layout step under "Run it" first.

| Part | Where |
|---|---|
| QLoRA fine-tuning of Qwen2.5-7B (4-bit NF4 base, LoRA r=16) | `train_qlora.py` |
| Training data: gold labels, plus optional teacher-labeled invoices | `prepare_data.py`, `pseudo_label.py` |
| Field-level F1, base vs fine-tuned | `evaluate.py`, `compare.py` |
| API in front of vLLM | `app.py`, `Dockerfile` |
| Throughput and tail latency | `load_test.py` |

## Dataset

[High Quality Invoice Images for OCR](https://huggingface.co/datasets/Voxel51/high-quality-invoice-images-for-ocr)
(8,181 synthetic invoices). About 1,489 have gold JSON labels plus OCR text. Labels cover:
invoice header (number, dates, seller/client), line items (description, quantity, total
price), totals (tax, discount, total) and payment info.

The output schema is **inferred from the gold labels** and saved to `artifacts/schema.json`.
Training, evaluation and serving all read it, so field names are never hard-coded.

## Hardware

- Training: one 24 GB GPU (A10G, L4, RTX 3090/4090). About 1–3 h for 3 epochs on 3k docs.
- Serving: one 24 GB GPU for the bf16 merged model with `--max-model-len 4096`.
- Pseudo-labeling (optional): a teacher such as Qwen2.5-72B-Instruct-AWQ needs ~48 GB+, or use any hosted OpenAI-compatible API.

## Run it

```bash
# 0. Put the files in the folders the code expects (once, after cloning)
mkdir -p ie scripts serve tests
mv __init__.py data.py metrics.py parsing.py prompt.py schema.py ie/
mv prepare_data.py pseudo_label.py train_qlora.py merge_lora.py evaluate.py compare.py load_test.py scripts/
mv app.py Dockerfile serve/
mv test_core.py tests/

pip install vllm && pip install -r requirements-train.txt
PYTHONPATH=. pytest -q tests   # metrics, schema and parsing (CPU only)

# 1. Data -> data/{train,val,test}.jsonl + artifacts/schema.json
python scripts/prepare_data.py
# optional: more training docs from a teacher model; spot-check data/pseudo.jsonl by hand
python scripts/pseudo_label.py --endpoint http://TEACHER:8000/v1 --model Qwen/Qwen2.5-72B-Instruct-AWQ

# 2. Baseline -> results/base_metrics.json
python scripts/evaluate.py --model Qwen/Qwen2.5-7B-Instruct --label base

# 3. Fine-tune and merge (add data/pseudo.jsonl to --train if you made it)
python scripts/train_qlora.py --train data/train.jsonl
python scripts/merge_lora.py   # -> outputs/merged

# 4. Evaluate and compare
python scripts/evaluate.py --model outputs/merged --label finetuned
python scripts/compare.py results/base_metrics.json results/finetuned_metrics.json

# 5. Serve (two terminals), then load test
vllm serve outputs/merged --served-model-name invoice-extractor --max-model-len 4096
PYTHONPATH=. uvicorn serve.app:app --port 8080
python scripts/load_test.py --rps 20 --duration 60
```
