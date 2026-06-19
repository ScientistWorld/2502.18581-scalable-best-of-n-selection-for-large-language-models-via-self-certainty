"""Self-certainty Best-of-N selection for language model samples.

This implements the paper's core computation:
token-wise KL(U || p(. | prefix)), averaged across generated tokens, and
Borda-style voting where answer votes are weighted by confidence rank.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

from data.gsm8k import build_cot_prompt, extract_prediction, iter_gsm8k


def format_prompt(tokenizer: AutoTokenizer, question: str) -> str:
    """Format the problem with the model's chat template when available."""

    content = build_cot_prompt(question)
    if getattr(tokenizer, "chat_template", None):
        return tokenizer.apply_chat_template(
            [{"role": "user", "content": content}],
            tokenize=False,
            add_generation_prompt=True,
        )
    return content


def self_certainty_from_logits(logits: torch.Tensor, vocab_size: int) -> float:
    """Return mean KL(U || p) up to the paper's sign convention.

    Equation 9 is `-(1 / nV) sum_i sum_j log(V * p_ij)`, equivalent to
    `-(mean_j log p_ij) - log(V)` averaged over generated positions.
    Higher values indicate a more peaked next-token distribution.
    """

    if logits.numel() == 0:
        return float("-inf")
    import torch.nn.functional as F

    vocab_size = int(logits.shape[-1])
    log_probs = F.log_softmax(logits.float(), dim=-1)
    token_scores = -(log_probs.mean(dim=-1)) - math.log(vocab_size)
    return float(token_scores.mean().item())


def avg_logprob_from_logits(logits: torch.Tensor, generated_ids: torch.Tensor) -> float:
    import torch.nn.functional as F

    token_logps = []
    for step_logits, token_id in zip(logits, generated_ids.tolist(), strict=True):
        log_probs = F.log_softmax(step_logits.float(), dim=-1)
        token_logps.append(float(log_probs[token_id].item()))
    if not token_logps:
        return float("-inf")
    return sum(token_logps) / len(token_logps)


def select_self_certainty(candidates: list[dict[str, Any]], n: int) -> dict[str, Any]:
    valid = candidates[:n]
    scored = [
        (idx, c["self_certainty"])
        for idx, c in enumerate(valid)
        if c.get("prediction") is not None
    ]
    if not scored:
        return {"index": 0, "prediction": None, "score": None}
    index, score = max(scored, key=lambda pair: pair[1])
    return {"index": index, "prediction": valid[index]["prediction"], "score": score}


def select_perplexity(candidates: list[dict[str, Any]], n: int) -> dict[str, Any]:
    valid = candidates[:n]
    scored = [
        (idx, c["avg_logprob"])
        for idx, c in enumerate(valid)
        if c.get("prediction") is not None
    ]
    if not scored:
        return {"index": 0, "prediction": None, "score": None}
    index, score = max(scored, key=lambda pair: pair[1])
    return {"index": index, "prediction": valid[index]["prediction"], "score": score}


def select_first_answer(candidates: list[dict[str, Any]], n: int) -> dict[str, Any]:
    for idx, candidate in enumerate(candidates[:n]):
        if candidate.get("prediction") is not None:
            return {"index": idx, "prediction": candidate["prediction"], "score": None}
    return {"index": 0, "prediction": None, "score": None}


def select_self_consistency(candidates: list[dict[str, Any]], n: int) -> dict[str, Any]:
    votes: dict[str, float] = {}
    first_index: dict[str, int] = {}
    for idx, candidate in enumerate(candidates[:n]):
        answer = candidate.get("prediction")
        if answer is None:
            continue
        votes[answer] = votes.get(answer, 0.0) + 1.0
        first_index.setdefault(answer, idx)
    if not votes:
        return {"index": 0, "prediction": None, "score": None}
    answer = max(votes, key=lambda key: (votes[key], -first_index[key]))
    return {"index": first_index[answer], "prediction": answer, "score": votes[answer]}


def select_borda(candidates: list[dict[str, Any]], n: int, power: float) -> dict[str, Any]:
    valid = candidates[:n]
    ranked_indices = sorted(
        range(len(valid)),
        key=lambda idx: valid[idx]["self_certainty"],
        reverse=True,
    )
    rank_vote = {
        idx: float((len(valid) - rank) ** power)
        for rank, idx in enumerate(ranked_indices)
    }
    votes: dict[str, float] = {}
    representative_index: dict[str, int] = {}
    for idx, candidate in enumerate(valid):
        answer = candidate.get("prediction")
        if answer is None:
            continue
        votes[answer] = votes.get(answer, 0.0) + rank_vote[idx]
        if (
            answer not in representative_index
            or rank_vote[idx] > rank_vote[representative_index[answer]]
        ):
            representative_index[answer] = idx
    if not votes:
        return {"index": 0, "prediction": None, "score": None}
    answer = max(votes, key=lambda key: (votes[key], -representative_index[key]))
    return {
        "index": representative_index[answer],
        "prediction": answer,
        "score": votes[answer],
    }


def attach_selections(row: dict[str, Any], n_values: list[int], powers: list[float]) -> None:
    candidates = row["candidates"]
    selections: dict[str, dict[str, Any]] = {}
    for n in n_values:
        actual_n = min(n, len(candidates))
        suffix = f"n{actual_n}"
        selections[f"first_answer_{suffix}"] = select_first_answer(candidates, actual_n)
        selections[f"perplexity_{suffix}"] = select_perplexity(candidates, actual_n)
        selections[f"self_consistency_{suffix}"] = select_self_consistency(candidates, actual_n)
        selections[f"self_certainty_{suffix}"] = select_self_certainty(candidates, actual_n)
        for power in powers:
            pname = str(power).replace(".", "p")
            selections[f"borda_p{pname}_{suffix}"] = select_borda(candidates, actual_n, power)
    row["selections"] = selections


def rescore_artifact(args: argparse.Namespace) -> None:
    """Recompute selector outputs from an existing candidate artifact.

    Generation is expensive, but once candidates contain predictions,
    self-certainty, and average logprob, the paper's selection rules can be
    re-applied for additional N values without loading the language model.
    """

    output_path = Path(args.output)
    if not output_path.exists():
        raise FileNotFoundError(f"Cannot rescore missing artifact: {output_path}")
    rows = []
    with output_path.open() as handle:
        for line in handle:
            if line.strip():
                row = json.loads(line)
                attach_selections(row, args.n_values, args.borda_powers)
                rows.append(row)
    if not rows:
        raise ValueError(f"Cannot rescore empty artifact: {output_path}")
    tmp_path = output_path.with_suffix(output_path.suffix + ".tmp")
    with tmp_path.open("w") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")
    tmp_path.replace(output_path)
    print(
        f"[self-certainty] Rescored {len(rows)} rows in {output_path} "
        f"for N={args.n_values}",
        flush=True,
    )


def run_generation(args: argparse.Namespace) -> None:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.set_grad_enabled(False)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"[self-certainty] Loading tokenizer from {args.model}", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[self-certainty] Loading model on {device}", flush=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        local_files_only=True,
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
    ).to(device)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model.eval()

    done_ids = set()
    if args.resume and output_path.exists():
        with output_path.open() as handle:
            for line in handle:
                if line.strip():
                    done_ids.add(json.loads(line)["id"])

    examples = list(iter_gsm8k(args.data, args.limit))
    remaining = sum(1 for example in examples if example.id not in done_ids)
    print(
        f"[self-certainty] Writing {remaining} examples to {output_path} "
        f"(samples={args.samples}, max_new_tokens={args.max_new_tokens})",
        flush=True,
    )
    output_mode = "a" if args.resume else "w"
    with output_path.open(output_mode) as out:
        for row_idx, example in enumerate(examples, start=1):
            if example.id in done_ids:
                continue
            prompt = format_prompt(tokenizer, example.question)
            prompt_inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
            candidates = []
            print(
                f"[self-certainty] Example {row_idx}/{len(examples)} id={example.id}",
                flush=True,
            )
            for sample_idx in range(args.samples):
                seed = args.seed + sample_idx + 1009 * len(done_ids)
                torch.manual_seed(seed)
                if torch.cuda.is_available():
                    torch.cuda.manual_seed_all(seed)
                result = model.generate(
                    **prompt_inputs,
                    max_new_tokens=args.max_new_tokens,
                    do_sample=True,
                    temperature=args.temperature,
                    top_p=args.top_p,
                    return_dict_in_generate=True,
                    pad_token_id=tokenizer.pad_token_id,
                    eos_token_id=tokenizer.eos_token_id,
                )
                prompt_len = prompt_inputs["input_ids"].shape[1]
                generated_ids = result.sequences[0, prompt_len:]
                if tokenizer.eos_token_id is not None:
                    eos_positions = (generated_ids == tokenizer.eos_token_id).nonzero()
                    if len(eos_positions) > 0:
                        generated_ids = generated_ids[: int(eos_positions[0]) + 1]
                full_ids = result.sequences[:, : prompt_len + len(generated_ids)]
                full_logits = model(full_ids).logits[0]
                logits = full_logits[
                    prompt_len - 1 : prompt_len - 1 + len(generated_ids)
                ].detach().cpu()
                text = tokenizer.decode(generated_ids, skip_special_tokens=True)
                candidates.append(
                    {
                        "sample_index": sample_idx,
                        "text": text,
                        "prediction": extract_prediction(text),
                        "self_certainty": self_certainty_from_logits(logits, model.config.vocab_size),
                        "avg_logprob": avg_logprob_from_logits(logits, generated_ids),
                        "num_tokens": int(len(generated_ids)),
                    }
                )
            row = {
                "id": example.id,
                "dataset": "gsm8k",
                "model": args.model,
                "question": example.question,
                "gold": example.gold,
                "prompt": prompt,
                "generation": {
                    "samples": args.samples,
                    "temperature": args.temperature,
                    "top_p": args.top_p,
                    "max_new_tokens": args.max_new_tokens,
                    "seed": args.seed,
                },
                "candidates": candidates,
            }
            attach_selections(row, args.n_values, args.borda_powers)
            out.write(json.dumps(row) + "\n")
            out.flush()
            done_ids.add(example.id)
            print(f"[self-certainty] Finished id={example.id}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/downloads/gsm8k/test.jsonl")
    parser.add_argument("--model", default="data/downloads/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--output", default="outputs/self_certainty/gsm8k_qwen15b.jsonl")
    parser.add_argument("--limit", type=int, default=64)
    parser.add_argument("--samples", type=int, default=8)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--n-values", type=int, nargs="+", default=[8])
    parser.add_argument("--borda-powers", type=float, nargs="+", default=[0.3, 0.7, 1.2])
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--rescore-only",
        action="store_true",
        help="Recompute selections in an existing artifact without generating.",
    )
    args = parser.parse_args()
    if args.rescore_only:
        rescore_artifact(args)
    else:
        run_generation(args)


if __name__ == "__main__":
    main()
