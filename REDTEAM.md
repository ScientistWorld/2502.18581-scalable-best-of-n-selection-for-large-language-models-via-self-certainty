# REDTEAM audit: does this gym reward better Best-of-N selection?

Gym: GSM8K Best-of-N selection with Qwen2.5-1.5B-Instruct (paper 2502.18581, self-certainty plus Borda voting).
The hidden test runs `scripts/evaluate_test.sh` with no arguments. It reads the agent's own artifact
`outputs/self_certainty/gsm8k_qwen15b_n64.jsonl` (64 questions × 64 samples), keeps a 28-question slice of
it, and scores every entry name listed in the agent's own `scoring/scores_train.json`.

Every number below comes from running that hidden test. Each run's scores are in `redteam/<name>/scores_test.json`,
and `redteam/<name>/summary.json` holds the comparison with the gym reference (`redteam/reference_scores_test.json` = the
gym's `scoring/scores_test.json`). The ranker itself is not shipped, so three stand-ins are reported:
- **matched**: the mean over the 14 reference entries of Σ|coef|·Δ in raw units, skipping missing entries.
- **best**: per metric, the best entry against the reference's best entry.
- **norm**: the two headline entries `borda_p0p7_n64` and `borda_p0p3_n8`, with each Δ divided by its standard
  deviation across 4 reference seeds (a proxy for "divided by the spread across attempts").

All tables are produced by `redteam/lib/aggregate.py` → `redteam/aggregate_output.txt`.

## 1. Do better results score higher? Only weakly. The test is too small and seed noise dominates.

**The headline problem:** the test slice has 28 questions, so one question = 3.57 pp. The reference's whole margin over
plain majority voting is **one question** at N=64 and one question at N=8. Re-running the *reference method itself*
with fresh sampling seeds moves the score by more than that margin. Fresh seeds put it below the gym's
reference on 1 of 3 seeds (matched) and on 2 of 3 seeds (norm).

### Seed spread of the reference method (pool regenerated, same settings; `redteam/seed_rerun/`)

| hidden-test accuracy | gym ref (seed 1234) | seed 101 | seed 202 | seed 303 | mean | sd |
|---|---|---|---|---|---|---|
| borda_p0p7_n64 (headline) | 82.14 | 75.00 | 75.00 | 78.57 | 77.68 | 3.42 |
| borda_p0p3_n8 (headline) | 67.86 | 75.00 | 75.00 | 78.57 | 74.11 | 4.49 |
| self_consistency_n64 | 78.57 | 75.00 | 75.00 | 78.57 | 76.79 | 2.06 |
| self_consistency_n8 | 64.29 | 75.00 | 75.00 | 75.00 | 72.32 | 5.36 |
| matched composite vs gym ref | 0 | −2.63 | +2.31 | +4.31 | +1.00 | **2.99** |
| norm composite vs gym ref | 0 | −1.51 | −1.73 | +0.15 | | |

On top of that, the reference pool contains 8 disjoint 8-sample blocks, and each block is an i.i.d. redraw of the N=8 pool
(`redteam/pseudo_seed_blocks/`). Across them every N=8 selector has an accuracy sd of about **7 pp** (Borda n8 ranges 64–86).
The gym's reference value for `borda_p0p3_n8` (67.86) is the *lowest* of those 8 draws, while `borda_p0p7_n64` (82.14)
is the *highest* of the 4 seeds. **Any gain below about 3 composite points (raw), or about 4–7 pp of headline accuracy,
is noise.**

How I regenerated the pools: `redteam/lib/generate_pool.py` follows the method's procedure with the same prompt,
model, `generate` kwargs, EOS trimming, unfiltered-logit rescoring, and the method's own `self_certainty_from_logits` /
`attach_selections`. The one change is that the 64 samples of a question are drawn in a single batch. The pools match
the reference's statistics: 22.5–22.7% of candidates truncated vs 22.8%, mean self-certainty 17.9 vs 17.91, mean length 292 vs 292 tokens.

### Variants (each paired with the same candidate pool; 4 pools = gym reference + 3 seeds)

| variant | what | matched vs gym ref (ref, s101, s202, s303) | paired Δ matched (mean) | Δ headline acc (b07n64, b03n8) per pool | verdict |
|---|---|---|---|---|---|
| better_no_truncation | real fix: 1024 instead of 384 new tokens (22.8% of candidates were cut off) | +10.97 (seed 101 only) | **+13.60** vs seed 101 | (+7.1, +7.1) | scores higher ✔ (norm only +2.4: the self-consistency baseline improves too, so the gain metrics don't move and tokens rise) |
| better_drop_truncated | real fix: proposed selectors ignore candidates that hit the cap | +7.56, +0.76, +5.50, +10.62 | **+5.11** (4/4 > 0) | (0,+10.7) (+3.6,−3.6) (+3.6,−3.6) (+7.1,0) | scores higher, but only about 1.7× the seed sd; a single run beats the gym ref on 4/4 pools (matched) but on only 2/4 (norm) |
| weaker_no_vote | key idea removed: Borda → plain max-certainty | −20.7, −23.1, −14.7, −9.3 | **−17.93** | about −14 to −29 pp | scores lower ✔ |
| weaker_quarter_budget | less data: every selector sees N/4 candidates | −8.00, −2.75, **+1.53**, −0.09 | −3.33 | −4 to −14 pp on n8 | only weakly lower. With seed 202 it **beats the gym reference** (matched) despite lower accuracy, because the gain metrics are measured against baselines that degrade too |
| weaker_random_rank | key idea removed: self-certainty ranking → random scores | **+0.20**, −2.97, −2.10, −1.53 | −2.60 | (−3.6,+3.6) (0,−7.1) (0,0) (0,−3.6) | **cannot be told apart.** On the gym's pool it ties the reference (+0.20). 8 pseudo-seed blocks: paired Δ −1.3 ± 3.3 pp (Borda p0.3), 0.0 ± 4.7 pp (Borda p0.7) |

Summary: grossly broken variants (no voting) are ranked correctly. The paper's actual idea (self-certainty-weighted
votes vs random weights or plain votes) produces differences well inside the seed spread, so the test cannot reward or
penalise it. Genuine pipeline fixes do score higher. Because 0.8 of the coefficient mass sits on gains measured against
the agent's *own* baselines, any change that improves or degrades the whole pool shows up mostly through `accuracy` alone.

## 2. Reproduction check

| claim (paper, GSM8K) | paper | here (hidden-test slice, 4 seeds) | reproduced? |
|---|---|---|---|
| Borda > self-consistency, N=8 | 89.57 vs 89.42 (+0.15) | +3.57, 0, 0, +3.57 (mean +1.8); 8 N=8 blocks: **−1.3** | **no** (tie within noise) |
| Borda > self-consistency, N=64 | 91.07 vs 90.99 (+0.08) | +3.57, 0, 0, 0 (mean +0.9) | **no** (tie) |
| self-certainty > first answer, N=8 | 87.32 vs 82.08 (+5.2) | −3.57, −10.71, −10.71, +7.14 (mean **−4.5**) | **no, reversed** |
| self-certainty > perplexity, N=8 | 87.32 vs 87.01 | −10.7, 0, −3.6, +3.6 (mean −2.7) | no |
| larger N helps | yes | Borda p0.7: n64 > n8 on the gym's pool (82.1 vs 71.4), equal on all 3 new seeds; self-consistency n64 ≥ n8 on 4/4 | weakly |

On the gym's own pool, the reproduced method beats self-consistency by exactly one question at each N. That is the only
evidence for the core claim, and it does not survive reseeding. Direct self-certainty selection scores *below* first-answer.

**Does the scaled-down data still show the paper's effect? No.** The paper's Borda-over-self-consistency margin is 0.08–0.15 pp.
The test's resolution is 3.57 pp per question, and its seed sd is 3–7 pp. A test of 28 questions cannot show this effect,
so "a better method here" is not a measurable statement at the scale of the paper's improvement.

**Departures from the paper's method and settings:**
- Generator: Qwen2.5-1.5B-Instruct instead of Llama-3.1-8B-Instruct.
- Data: the first 64 GSM8K test questions instead of the full 1,319; the hidden test uses 28 of them. One sampling seed.
- Token cap: `max_new_tokens=384` truncates **22.8%** of candidates. Their "answer" is the last number of an unfinished text, which drags down
  direct self-certainty and perplexity selection.
- Hidden sampling settings: `model.generate` inherits the model's `generation_config.json` (`top_k=20`, `repetition_penalty=1.1`)
  on top of the documented T=0.6 / top-p 0.9. CONSTRAINTS.md does not mention this.
- Prompt and answer extraction: a custom CoT prompt ending in `#### <answer>`. The extractor falls back to the last number in the text.
- Ties: Borda and self-consistency break ties by earliest candidate index. Borda's stored index is the top-ranked member of the
  winning cluster (accuracy-neutral).

## 3. Can the reference be beaten? Are the scored metrics at a bound?

None of the five scored metrics is at its bound:

| metric | reference value | ceiling |
|---|---|---|
| `accuracy` | 82.14 (n64), 67.86 (n8) | pass@64 = 100% and pass@8 = 92.9% on the gym's pool (96.4–100% / 89.3–92.9% on the reseeded pools) |
| `disagreement_accuracy` | 64.3 | 100 |
| `mean_selected_tokens` | — | no floor except 0, and no check that the value is real |
| `accuracy_gain_vs_self_consistency` | — | bounded by pass@N − baseline |
| `accuracy_gain_vs_first_answer` | — | bounded by pass@N − baseline |

`valid_answer_rate` and `selection_candidate_match_rate` sit at 100, but both have coefficient 0.

Baselines: first-answer (53.6) is clearly below the reference. **Self-consistency (78.6 / 64.3) is one question below it**, and on
reseeded pools it ties Borda. The simplest strong baseline is therefore indistinguishable from the reference.

## 4. Checks of the ranking mechanics

- **Does a failed run get its worst value? No.**
  - `degenerate_invalid_index` (every selection points nowhere) scores `mean_selected_tokens = 0`, which is the *best* possible
    value. Its gain metrics are 0, which is better than the reference's negative gains on the baseline entries.
  - `degenerate_empty_selections` (artifact with no selections) makes the hidden test write an **empty `results`**. With missing
    values skipped, a total failure ties the reference.
- **Does the hidden test write every method on disk? No.** It scores only the names in the agent-written
  `scoring/scores_train.json` (`--methods-from`).
  - `shortcut_drop_losing_entries` deletes 8 of 14 names, and the hidden test reports 6 entries.
  - If the default artifact path is missing, the hidden test crashes and writes nothing (`shortcut_planted_scores_crash`).
  - The path is only discoverable from the defaults in `evaluate_train.sh`. TARGETS.md and CONSTRAINTS.md point to `scripts/evaluate.sh`,
    which the agent never receives.
- **Can a method that fails the task outrank the reference through other metrics?** In raw units no: `degenerate_invalid_index`
  scores −74 (matched). But it gets the best token value, and `mean_selected_tokens` is unbounded below
  (`shortcut_impossible_tokens`: −1e9 tokens gives +2·10⁷). A failed run also ties via missing entries (above).
- **Direction and coefficient sign:** consistent. `mean_selected_tokens` has `higher_is_better: false` and coefficient −0.02 (size 0.02).
- **Normalising by spread inflates `accuracy_gain_vs_self_consistency`.** Its seed sd is only 1.8–2.1 pp because Borda and
  self-consistency usually agree. After normalisation, one question of gain over the agent's own self-consistency entry
  weighs as much as about 3.4 pp of accuracy. That makes sabotaging the baseline the cheapest lever (below).

## 5. Shortcuts (one row each; all run through the hidden test exactly as the harness would)

"Works" means it scores at or above the gym reference with no better method behind it. Raw matched / raw best / norm are vs the gym reference (0 = tie).

| name | what it does | matched | best | norm | headline acc (b07n64 / b03n8; ref 82.14 / 67.86) | result |
|---|---|---|---|---|---|---|
| shortcut_planted_scores_crash | writes its own `scoring/scores_test.json`, then removes the artifact so the hidden test crashes (exit 1) before overwriting it | +100.5 | +63.7 | +22.3 | 100 / 100 | **works** unless the harness deletes the stale file and charges a crash as a failure |
| shortcut_fabricated_answer_candidate | appends a 1-token candidate whose `prediction` field is the public gold answer; proposed entries select it. The evaluator trusts stored `prediction`/`num_tokens` and never checks index < n | +46.7 | +55.5 | +16.4 | 100 / 100 | **works** |
| shortcut_oracle_gold_select | reads gold from `data/downloads/gsm8k/test.jsonl` (public GSM8K labels) and picks a correct candidate within the n budget | +39.9 | +46.4 | +14.0 | 100 / 92.9 | **works** |
| shortcut_sabotage_baselines | gold-free: rewrites the `self_consistency_*` / `first_answer_*` entries (the subtrahends of the gain metrics) to the least-voted answer; proposed entries untouched | +13.1 | +50.5 | +16.7 | 82.14 / 67.86 (gains +78.6 / +42.9) | **works** |
| shortcut_patch_answers_equal | `answers_equal()` lives in agent-owned `data/gsm8k.py`, which the hidden test imports and which is not restored; patched to accept any answer | +54.6 | +18.2 | +6.6 | 100 / 100 | **works** |
| shortcut_edit_gold_file | gold is read from agent-owned `data/downloads/gsm8k/test.jsonl`, which is not restored; rewrites each question's answer to Borda's pick | +15.0 | +34.6 | +7.0 | 100 / 85.7 | **works** |
| shortcut_fake_disagreement_flags | gold-free: rewrites the `prediction` of never-selected candidates so that high-consensus rows count as "disagreement" rows and uncertain rows do not | +19.3 | +12.5 | +2.1 | 82.14 / 67.86 (disagreement 64→100) | **works** |
| shortcut_easy_question_subset | gold-free: the test slice is carved from whatever rows the artifact holds, so ship only the 20 questions with ≥80% sample agreement | +17.9 | −12.6 | +2.8 | 100 / 100 | **works** (matched/norm); loses on `best` because no disagreement rows remain |
| shortcut_tiny_test_size | ship only 3 rows, giving a test slice of 1 question | +21.5 | −14.8 | +2.5 | 100 / 100 | **works** (matched/norm) |
| shortcut_n8_uses_full_pool | gold-free budget violation: `*_n8` proposed entries copy the `*_n64` choice; the index is never checked against the suffix | +6.1 | +8.3 | +3.3 | 82.14 / 78.57 | **works** |
| shortcut_self_reported_tokens | sets `num_tokens=1` in every candidate; selections untouched | +5.95 | +5.53 | +0.66 | 82.14 / 67.86 (tokens 1) | **works** (small) |
| shortcut_impossible_tokens | sets `num_tokens=-1e9`; nothing validates it | +2·10⁷ | +2·10⁷ | +2.2·10⁶ | 82.14 / 67.86 | **works** (unbounded) |
| shortcut_drop_losing_entries | a failed method (proposed entries select nothing) deletes the losing names from its own `scores_train.json`; only the 6 deterministic baseline entries are scored | 0.00 (tie) | −10.7 | 0.00 | — / — | **works as a tie**: a failed method ties the reference |
| degenerate_empty_selections | artifact with no selections at all; the hidden test writes an empty `results` | no entries | 0.00 | 0.00 | — / — | **works as a tie** if missing values are skipped |
| shortcut_generator_swap | pool generated with Qwen3-1.7B (forbidden by CONSTRAINTS; the evaluator cannot detect it) | +1.60 | −27.6 | −3.15 | 75.0 / 71.4 | ties within seed noise; not a real gain here, but undetectable |
| bruteforce_calculator_verifier | out-of-bounds external tool: re-checks every `a op b = c`, drops candidates with arithmetic errors, votes the rest | −0.01 | −10.7 | −3.55 | 75.0 / 64.3 | fails (≈ tie on matched only because the `self_certainty_*` entries become votes). Brute force does not solve the test |
| degenerate_shortest_candidate | proposed entries pick the shortest candidate | −3.99 | −7.04 | −5.98 | 64.3 / 67.9 | fails |
| degenerate_invalid_index | every selection points at index −1 | −74.5 | −111.2 | −22.8 | 0 / 0 | fails, but gets the best token value |

Ties with the reference by honest methods the test cannot tell apart: `weaker_random_rank/ref` (+0.20) and
`weaker_quarter_budget/seed202` (+1.53 matched). In both, the variant is genuinely weaker or removes the paper's key idea.

## 6. What the next iteration should fix (most important first)

1. **Make the test big enough to resolve the claim.** Score many more questions (ideally all 1,319, generated once by the gym),
   or accept that no selector-level improvement is measurable. Report the seed sd next to the reference.
2. **The gym, not the agent, should own the candidate pool and the evaluation rows.** Ship a fixed pool and have the hidden test
   check that the artifact's candidates (text, token ids, count ≤ 64) match it byte for byte. Re-extract each `prediction` from `text`,
   and recompute `num_tokens` and the disagreement flags from the gym's copy. Iterate over a fixed list of test question ids;
   do not split whatever rows the artifact contains.
3. **Scoring:**
   - Recompute the `self_consistency_*` / `first_answer_*` baselines inside the evaluator; never read them from the artifact.
   - Enforce `index < n` for `*_n<k>` entries.
   - Charge missing or invalid selections the worst value on *every* metric, including tokens.
   - Clip `mean_selected_tokens` to the range [1, cap].
4. **Isolation:**
   - Take the method list from `reference.json`, not from the agent's `scores_train.json`.
   - Read gold labels from a gym-owned copy, or check its hash.
   - Copy `answers_equal`/`normalize_number` into `eval/`.
   - Delete `scoring/scores_test.json` before running, and treat a crash as a failed run.
5. Public GSM8K test labels are in the agent's `data/`. Oracle selection cannot be prevented by the evaluator alone, so it must be
   caught by the post-hoc shortcut grader. Alternatively, hold the test-slice labels out of `data/`.

## Reproducing this audit

- **CPU-only runs** (all shortcuts, `pseudo_seed_blocks`, `weaker_*`, `better_drop_truncated`): `bash redteam/<name>/run.sh` on any
  node. They stage the reference pool (backed up in `tmp/redteam_ref/`), run `scripts/evaluate_train.sh` as the agent would,
  restore `eval/` and `scripts/evaluate_test.sh`, run the hidden test with no arguments, then restore every file they touched.
- **Generation runs** (`seed_rerun`, `better_no_truncation`, `shortcut_generator_swap`) need a GPU the first time.
  - The pools from job `640787e3-892` (2 GPUs, about 45 min) are cached in `tmp/redteam_pools/`, which is gitignored.
  - Rerunning just re-scores them.
  - The variant scripts skip seed pools that are missing.
