> **Superseded (iteration 11).** This describes the earlier artifact-based gym (agent-written candidate artifacts, 28-question test slice). The current design is described in `DETAILS.md`, `briefing/` and `HARDENING.md`.

# Verification Report

## Initial Assessment
The workspace started this final check at `core_claim_plus`. That milestone is justified for the declared scope: a scaled GSM8K Best-of-N selection gym using Qwen2.5-1.5B-Instruct, saved candidate artifacts, and the paper's actual full-distribution confidence scoring plus rank-weighted answer selection.

The implementation, scoring files, scripts, and documentation are already in a usable state. `eval/` and `data/` are independent from `method/`, evaluation reads saved artifacts rather than regenerating candidates, and the train/test split artifacts exist.

## Issues Found
None requiring code or scoring changes.

Notes:
- The benchmark is intentionally narrower than the full paper: GSM8K only, a smaller open model, and 64 examples rather than the paper's multi-benchmark Llama-3.1-8B setting.
- `data/downloads/` currently contains local symlinks into `/home/user/shared`, but this is acceptable because `scripts/download.sh` contains paired real fetches for GSM8K and Qwen2.5-1.5B-Instruct and committed code does not reference `shared/`.
- The git worktree still contains unrelated pre-existing changes in root/system files (`README.md`, `manifest.json`, and deleted `trajectory/*` logs). They were left untouched.

## Fixes Applied
No code changes were needed.

Verification performed:
- `python validate.py --compare` passes.
- `scripts/evaluate.sh` works standalone on the saved N=64 artifact.
- `scripts/download.sh` URLs were checked with `curl -I -L --max-time 15`; GSM8K train/test and the Qwen config endpoint returned HTTP 200.
- `method/`, `eval/`, `baseline/`, `scripts/`, `data/`, `briefing/`, `scoring/`, and `environment/` contain no committed `shared/` path references.
- `scores_train.json` and `scores_test.json` contain matching method keys and distinct train/test slice metadata.
- Strict method-agnostic docs (`briefing/problem.md`, `briefing/evaluation.md`, `scoring/EXPERIMENTS.md`) describe the problem and scoring protocol without exposing the paper's implementation details.

## Final Judgment
The workspace is ready to serve as a research gym for the reproduced scope. Improve-mode agents can build on the implementation and saved scores. From-scratch agents can use the method-agnostic problem, data, and evaluator interface to produce compatible candidate artifacts and be scored without importing the paper method.

- Milestone: core_claim_plus
- Ready for gym use: yes
- Confidence: high
- Key limitation: scaled-down GSM8K-only reproduction with a smaller open generator, not the full multi-benchmark paper reproduction.
