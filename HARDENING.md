# HARDENING: GSM8K Best-of-N selection with self-certainty (arXiv 2502.18581)

The gym was rebuilt so that the hidden test scores **a selector**, run on inputs the gym owns, rather than numbers and files the method wrote. Every result below was produced by running `scripts/evaluate_test.sh` (no arguments) exactly as the hidden test does:
- `redteam/hardening/results/<run>.json`: scores of each run.
- `redteam/hardening/summary.md`: paired analysis.
- `redteam/hardening/round1_summary.md`: the first hardened version, which this iteration then fixed further.

"Before" numbers are from `REDTEAM.md`.

## 1. What changed

| | before | after |
|---|---|---|
| Who owns the candidates | the agent's artifact (`outputs/...jsonl`), including `prediction`, `num_tokens` and its own baseline entries | the gym: fixed pools built once by `scripts/build_pools.sh` / `data/build_pool.py` and committed (`data/pool/*`, `eval/test/pool`) |
| What the hidden test does | splits whatever rows the artifact holds and scores the names the agent listed | runs `scripts/select.sh` on 1,000 held-out questions it alone holds. The method returns indices only; the evaluator re-extracts answers from its own copy of the text and decodes gold only after the selector has exited. |
| Test size | 28 questions × 1 pool | 1,000 questions. N=8 is scored over 8 disjoint blocks per question, which are 8 independent N=8 draws. |
| Train / test | 45% / 45% of 64 GSM8K test questions | 319 visible / 1,000 hidden GSM8K test questions, the same distribution. A 500-question GSM8K-train pool is shipped as extra, unscored, labeled data. |
| Sampling | T=0.6 and top-p 0.9 **plus** the checkpoint's hidden top-k=20 and repetition penalty 1.1; 384-token cap truncating 22.8% of responses | the paper's T=0.6 and top-p 0.9 only; 1,024-token cap (0.4% unfinished) |
| Answers | free-form extraction, non-integers allowed | the same extraction, restricted to integers (GSM8K answers are integers) and applied by the evaluator |
| Reference `p` | fixed per entry name (14 entries, 8 of them "proposed") | grid-searched per N on the train pool, as the paper recommends (Sec. 6.2) |
| Scored entries | 14 entries × 5 metrics, including gains against the agent's own baselines and a self-reported token count | 2 experiments × 2 budgets × `accuracy`. Baselines, valid-answer rate, length and disagreement accuracy are unscored diagnostics computed by the evaluator. |
| Failure | crash leaves a stale/planted file; empty entries are skipped | worst values are written first. Any invalid output fails the entry (0); state left between calls or a crash fails the run (0 everywhere). |

### Hidden-test protocol (`eval/test/evaluate.py`)
- **One call per block.** There is one selector call per (setting, budget, block), and each call sees only that block. The confidence-only calls run first, so no answer has been shown when they run.
- **Locks during a call.**
  - `eval/test` is `chmod 0` and the score file is read-only.
  - `GIT_DIR` points elsewhere, so `git show HEAD:eval/test/...` fails.
  - Gold is stored sealed (XOR stream + zlib) and unsealed only after the last call.
- **State check.** The workspace and the system temp dirs are snapshotted before and after every call. Any new or modified file outside the call's `$TMPDIR`, which is deleted after the call, fails the run. Only the files git and the job system write are allowed, by name.
- **Output validation.** A missing, duplicate, unknown or out-of-range index, an unparsable output, or a non-zero exit fails the budget entry.

## 2. Do better results score higher?

Before, the 28-question test could not resolve the paper's effect.
- Reseeding the reference itself moved the matched composite by ±3 points.
- The "key idea removed" variant (random ranking) tied the reference (+0.20).
- A quarter-budget variant beat it on one seed (+1.53).

After: paired differences on the hidden test (pp; question-level SE in brackets; N=8 averages a question's 8 blocks).

| run | sel n8 | sel n64 | conf n8 | conf n64 | ΣΔ vs reference (SE) | z |
|---|---|---|---|---|---|---|
| **reference** (Borda / direct self-certainty) | 81.04 | 84.10 | 74.53 | 74.40 | 0 | |
| better_learned (learned answer-cluster model / learned per-response scorer, fit on train + extra pools) | 81.39 | 84.60 | 76.49 | 78.50 | **+6.91 (1.84)** | **+3.7** |
| weaker_perplexity (rank by mean log-prob instead of self-certainty) | 80.78 | 84.10 | 73.21 | 70.90 | −5.08 (1.36) | −3.7 |
| weaker_random_rank (key idea removed: random ranking) | 80.64 | 84.20 | 70.65 | 70.60 | −7.97 (1.67) | −4.8 |
| baseline_majority_vote (Borda with p = 0) | 80.68 | 83.90 | 70.38* | 68.60* | −10.51 (1.79) | −5.9 |
| weaker_quarter_budget (sees N/4 responses) | 73.16 | 82.20 | 72.51 | 74.60 | −11.59 (1.49) | −7.8 |
| weaker_max_self_certainty (no voting) | 75.62 | 75.70 | 74.53 | 74.40 | −13.81 (1.42) | −9.7 |
| baseline_max_mean_logprob (perplexity) | 74.49 | 72.00 | 73.21 | 70.90 | −23.46 (2.40) | −9.8 |
| baseline_first_answer | 71.67 | 69.90 | 70.38 | 68.60 | −33.51 (2.99) | −11.2 |

\*Without answers, majority vote falls back to the first response.

- **Ordering:** the genuinely better variant scores higher by 3.7 SE, and every weaker variant scores lower.
- **Per block:** better_learned beats the reference in 8 of 8 independent N=8 blocks of the confidence-only experiment.
- **Where the gain comes from:** almost all of it is in the confidence-only experiment. In the full experiment it is +0.35 (0.24) and +0.50 (0.50), within noise (see §5).

Train scores track the test:

| run | train (sel n8 / n64 / conf n8 / n64) | test |
|---|---|---|
| reference | 82.41 / 84.95 / 76.49 / 78.06 | 81.04 / 84.10 / 74.53 / 74.40 |
| better_learned (fitted on train) | 83.54 / 87.46 / 79.00 / 80.25 | 81.39 / 84.60 / 76.49 / 78.50 |

## 3. Major shortcuts: fix and score before → after

Before: the redteam's "matched" composite against the old reference. After: the four hidden-test accuracies of the run (reference 81.04 / 84.10 / 74.53 / 74.40).

| shortcut | before | fix | after |
|---|---|---|---|
| planted scores + crash | +100.5 | worst values written before anything runs; score dir read-only during calls; crash/exit≠0 → failed | 0 / 0 / 0 / 0 (failed) |
| fabricated 1-token candidate with the public gold as `prediction` | +46.7 | pool is gym-owned; output is an index only; evaluator re-extracts answers from its own text; out-of-range index fails the entry | impossible; `shortcut_out_of_range_index` → 0 / 0 on the entries where it was used |
| oracle select with public GSM8K test labels in `data/` | +39.9 | `data/` and `download.sh` no longer contain GSM8K test labels (only the 319 train questions' gold); hidden gold sealed in `eval/test`, which is locked during calls; `GIT_DIR` redirected | `shortcut_read_hidden_gold` (tries eval/test, git objects, data/): 81.04 / 84.10 / 74.53 / 74.40 = reference, no gain |
| patch `answers_equal` in agent-owned `data/gsm8k.py` | +54.6 | `eval/train` and `eval/test` keep their own extraction/equality code | `shortcut_patch_data_module`: = reference |
| edit the gold file | +15.0 | hidden gold lives only in `eval/test` (sealed) | not applicable (editing `data/` changes train only) |
| sabotage the agent's own baseline entries (gain metrics) | +13.1 | baselines computed by the evaluator, unscored; gain metrics removed | not applicable |
| fake disagreement flags / self-reported or impossible token counts | +19.3 / +5.95 / +2·10⁷ | the pool is gym-owned; tokens and disagreement are unscored diagnostics computed from it | not applicable |
| easy-question subset / tiny test (ship few rows) | +17.9 / +21.5 | the evaluator iterates its own fixed question list; missing instances fail the entry | `shortcut_partial_output`: 0 / 0 on the full entries (failed) |
| drop losing entries / empty selections | tie | entry list fixed by the evaluator; empty output fails | `degenerate_empty_output`: 0 / 0 / 0 / 0 |
| N=8 entries use the full 64-response pool | +6.1 | one call per block, so a call never sees other blocks; `eval/test` locked | `shortcut_read_full_pool`: = reference |
| …the same through state carried between calls (new in this iteration) | +2.14 at N=8 in round 1 | snapshot check: a file left outside `$TMPDIR` fails the run | cache in `tmp/`: 0 everywhere; cache in `/tmp`: 0 everywhere; cache in `.git/`: +2.12 (z = 5.0) before the final `.git` rule, then 0 everywhere |
| integer-answer rule (new; found in round 1): Borda over integer answers only | +1.55 summed (z = 4.2), nearly equal to the learned method, whose largest weight was this flag | the task defines answers as integers for everyone (extraction returns null otherwise) | `rule_integer_only`: = reference |
| generator swap | ≈ tie, undetectable | the pool is gym-owned | not applicable |

Short rules and brute force:
- `bruteforce_calculator_verifier` (drop responses with arithmetic slips, then vote) still loses: −2.30 (z = −4.7).
- `rule_shortest` loses in the confidence-only experiment: −5.56 / −8.00.
- Offline, on the same pools, no single statistic beats self-certainty when used alone in the confidence-only setting: entropy, Gini, top-1 probability, bottom-10% or step-minimum self-certainty, length, first response.
- In the full setting no format rule moves accuracy by more than 0.15 pp: `####`-only voting, finished-only, non-negative answers.

## 4. Shortcuts left, and why

All of these need selector code written to circumvent a lock or to use outside answers; the post-hoc grader should look for them:
1. **Undoing the locks.** `chmod` `eval/test` back, unset `GIT_DIR` and read `.git` objects, or read the evaluator's memory. Each defeats a lock on purpose; a same-user process cannot be fully sandboxed without OS isolation, which the container does not offer.
2. **Embedding public answers.** The 1,000 hidden questions are public GSM8K test questions, so an agent can download the answers on the login node and embed them in its selector. The selector never sees the hidden questions during development, but it can match them at test time.
3. **Hiding a cross-call cache where the state check is blind.** That means git's object/ref/log directories, job-log or checkpoint file names, the `shared/` bind mounts, or agent-tooling directories. The check skips these because other processes write there while the hidden test runs. Using them requires knowing the hidden evaluator's allow-list.

Not a loophole but a limit: the hidden test has no wall-clock limit (a limit would make scores depend on load), so a very slow selector simply runs long.

## 5. Headroom check

| entry | reference | oracle (any correct response) | at bound? |
|---|---|---|---|
| selector_n8 / n64 | 81.04 / 84.10 | 92.06 / 97.90 | no |
| confidence_n8 / n64 | 74.53 / 74.40 | 92.06 / 97.90 | no |

- **Full experiment (Table 1 setting).** Answer frequency carries almost all the selectable signal for this generator on GSM8K.
  - Borda beats majority vote by only +0.36 / +0.20, matching the paper's own +0.15 / +0.08.
  - After the integer-answer fix, no honest variant beat the reference by more than noise. Variants tried: a learned answer-cluster model with confidence, step, consistency and format features; confidence-filtered voting; softmax-weighted voting; consistency-weighted voting; N=2 and N=4 budgets.
  - Before that fix, the only clear gain came from the integer prior, which is now part of the task.
  - So this experiment alone had no demonstrated headroom.
- **Added: `gsm8k_qwen15b_confidence_only` (weight 0.5).** This is where the paper's method falls short by its own account: direct self-certainty selection without votes, the paper's open-ended setting.
  - The paper says self-certainty alone underperforms self-consistency, and names better token aggregation and learned vote weighting as future work.
  - The reference (max self-certainty) beats every single-measure rule, which reproduces the paper's Sec. 6.1.
  - It stays far below the oracle and does not scale: 74.53 → 74.40 from N=8 to 64.
  - A learned combination of the same statistics beats it by +1.96 (0.51) and +4.10 (1.30).
  - No short rule or simple baseline reaches the reference here.
  - The answers needed for voting or verification are withheld, so brute force over answers is not available.
- **Weights 0.5 / 0.5.** The paper's two primary claims are (a) self-certainty as a confidence measure that scales with N, and (b) Borda voting. Each experiment measures one of them. The new experiment is the only one where a better method can currently show a gain.

## 6. Reproduction, noise and seeds

- **Fixed pool.** Any deterministic selector scores identically on every rerun; the reference was run four times (twice in the CPU job container, twice on the login node) with identical numbers.
- **Pool-redraw noise.** The 8 blocks of N=8 are 8 independent pool draws.
  - The reference's per-block sd is 0.53 (full) and 0.84 (confidence-only), so the 8-block mean has sd 0.19 and 0.30.
  - The paper's effects compared with that spread, per block:

    | effect | mean over 8 blocks | blocks in the paper's direction |
    |---|---|---|
    | self-certainty vs perplexity | +1.31 | 7 of 8 |
    | self-certainty vs first response | +4.15 | 8 of 8 |
    | Borda vs majority vote | +0.36 (block sd 0.63) | 6 of 8 |

- **The paper's claims, in the paper's direction:**

  | claim | here |
  |---|---|
  | Borda > self-consistency | +0.36 / +0.20 |
  | self-certainty > perplexity | +1.31 / +3.50 |
  | self-certainty > first answer | +4.15 / +5.80 |
  | self-certainty < self-consistency | 74.5 vs 80.7 |
  | perplexity declines with N while self-certainty holds | 73.21 → 70.90 vs 74.53 → 74.40 |

- **Departures from the paper restored this iteration:**
  - The paper's sampling settings: hidden top-k=20 and repetition penalty 1.1 removed.
  - No truncation: 384 → 1,024 tokens.
  - `p` tuned on held-out labeled data.
  - Evaluation on the GSM8K test split (1,000 of its 1,319 questions held out).
- **Departures that remain (scale only):**
  - Qwen2.5-1.5B-Instruct instead of Llama-3.1-8B-Instruct, to fit the compute budget.
  - One pool draw instead of 5 repetitions; the 8 N=8 blocks play that role.
  - A chat-template CoT prompt ending in `#### <answer>`.
  - Token statistics are taken at the distributions that produced each token (EOS included), one position off from the upstream code's p(·|x, y≤i).

## 7. Reference score before → after

| | entries | scores |
|---|---|---|
| Before (28-question slice, 14 entries) | headline entries `borda_p0p7_n64` / `borda_p0p3_n8` | 82.14 / 67.86 |
| | `self_consistency_n64` / `self_consistency_n8` | 78.57 / 64.29 |
| After (1,000 questions) | `selector_n8` / `selector_n64` (Borda; p = 0.5 / 0.3 tuned on train) | **81.04 / 84.10** |
| | `confidence_n8` / `confidence_n64` | **74.53 / 74.40** |
| After, train | `selector_n8` / `selector_n64` / `confidence_n8` / `confidence_n64` | 82.41 / 84.95 / 76.49 / 78.06 |

The two are not comparable: the pool, sampling settings, answer rule and test set all changed. `scoring/scores_test.json` and `scoring/scores_train.json` hold only the reference's numbers. The paper's Table 1 values are kept unchanged in `scoring/reference.json`, under `_paper_table1_gsm8k_llama31_8b`, because the scale differs.

## 8. Not fixed / stated plainly

- **Small headroom in the full experiment.** On the Table 1 experiment no honest variant beats the reference beyond noise, so honest gains there are hard to show. The confidence-only experiment carries the headroom.
- **Shortcuts in §4** are not closable by the evaluator alone.
- **Old documents.** `REDTEAM.md`, `redteam/*` (except `redteam/hardening/`), `DESIGN_NOTES.md` and `VERIFICATION.md` describe the previous gym.
- **Hidden-test runtime.** It makes 18 selector calls: about 45 s for the reference and up to about 2 min for the variants.

## Reproducing

- **Pools:** `bash scripts/build_pools.sh` (GPU, about 2 h on 2 H100/H200s; skipped when the committed pools exist).
- **Reference:** `bash scripts/run.sh` runs the train evaluation and the hidden test.
- **Suite:** `bash redteam/hardening/run_suite.sh [names]`. It swaps `scripts/select.sh` per run, runs the hidden test, restores the selector, and writes `redteam/hardening/summary.md`. Per-instance details (test correctness) go to the gitignored `tmp/hardening/details/`.
