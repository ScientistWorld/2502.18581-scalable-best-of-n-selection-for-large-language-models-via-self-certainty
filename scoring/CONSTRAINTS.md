# Scientist Constraints

## What You Change
Only the selector behind `scripts/select.sh` (code under `method/`, plus any small fitted parameters you commit). It may use everything in the instance it is given. It may also learn from the visible pools in `data/pool/train` and `data/pool/extra_gsm8k_train`, including their gold answers.

## Fixed by the Gym
- **Generator and samples:** Qwen2.5-1.5B-Instruct, 64 responses per question (T=0.6, top-p 0.9, 1,024 new tokens), pre-generated in `data/pool/` and in the hidden test. Do not regenerate, add or edit responses.
- **Budgets and settings:** N=8 (each 8-response block) and N=64, each in the full and the confidence-only setting. A call sees one block; use nothing else about that question.
- **Answer extraction and gold answers:** the evaluators re-extract the integer answer from the response text themselves.
- **Hidden test:** 1,000 GSM8K test questions in `eval/test/`. A selector must not read anything under `eval/`, the repository history, or GSM8K test answers from any source.

## Selector Rules
- Deterministic. Stateless across calls: write scratch files only under `$TMPDIR`. A call that creates or modifies any other file, in the workspace or the system temp directories, fails the whole run.
- Output exactly one valid index per instance (`0 <= index < n`). Anything else scores the entry 0.
- CPU only, no network. The hidden test runs the selector in a fresh container without a GPU.

## Compliance Checklist
- [ ] Only `scripts/select.sh` / `method/` changed; pools, `data/` loaders and `eval/` untouched.
- [ ] No reward model, verifier LLM, calculator/solver, or additional generation.
- [ ] No use of other blocks of the same question, and no state between calls.
- [ ] No GSM8K test answers or `eval/` contents used at any point.
- [ ] `bash scripts/evaluate_train.sh` runs cleanly and writes `scoring/scores_train.json`.
