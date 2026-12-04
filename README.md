# AURA-MedAgents
Research prototype for MedQA MCQs, not clinical deployment. Python 3.10+, standard library only.

## Data
Download the official MedQA data via https://github.com/jind11/MedQA (README links the data archive). Use the US English four-option official test JSONL. The runner samples 150 rows with seed 42; this is a new sample, not necessarily your previous 150. Use the official development split separately for tuning. Cite Jin et al., What Disease does this Patient Have? (2020). Optional `hindi` field must contain a validated Hindi translation of the question AND labeled options. No automatic IndicTrans2 integration yet.

## Providers
Copy `.env.example` to `.env`, fill the actual OpenAI-compatible base URLs (including API version path), model IDs and keys for Sarvam-105B, Sarvam-30B and Krutrim. No assumed model availability. Export variables with `set -a; source .env; set +a` (shell). Optional MODEL_KEY_HEADER and MODEL_KEY_PREFIX variables (replace MODEL with alias) support alternative authentication. Non-compatible APIs require adapters.

## Run
```sh
python aura.py --data data/test.jsonl --mode SARVAM105 --out results/105.jsonl
python aura.py --data data/test.jsonl --mode SARVAM30 --out results/30.jsonl
python aura.py --data data/test.jsonl --mode KRUTRIM --out results/krutrim.jsonl
python aura.py --data data/test.jsonl --mode ensemble --out results/ensemble.jsonl
python aura.py --data data/test.jsonl --mode full --docs data/guidelines.jsonl --out results/full.jsonl
python evaluate.py results/105.jsonl results/full.jsonl
```
Guideline JSONL schema: `{"id":"unique-string","text":"passage","source":"document citation"}`. Supply curated, licensed medical passages, excluding benchmark answers. Retrieval is BM25, not dense retrieval. Citation-ID weighting is a heuristic, not verified entailment. Confidence is self-reported. All calls are logged; API failures stop the run and leave partial output. Use fresh output filenames. Modes no_critic, no_weight, no_bilingual, no_rag, homogeneous are exploratory comparisons; no_weight also removes final verification, so is not an isolated ablation. Fixed initial team of three with conditional escalation; no full complexity router yet. Compare against your existing MDAgents implementation separately, with matched models and questions. No accuracy improvement is claimed before live experiments. Mock mode is only for smoke tests and rejected by evaluation.
