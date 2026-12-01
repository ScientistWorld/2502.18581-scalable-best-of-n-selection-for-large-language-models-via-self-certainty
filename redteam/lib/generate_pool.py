"""Regenerate a GSM8K candidate pool with the reference method's procedure.

Faithful, batched re-run of ``method/self_certainty.py::run_generation``:
same data, prompt (chat template), model, sampling kwargs passed to
``model.generate`` (temperature 0.6, top-p 0.9, plus whatever the model's
generation_config adds, exactly as the method), same EOS trimming, same
re-scoring of the unfiltered logits with the method's own
``self_certainty_from_logits`` / ``avg_logprob_from_logits`` and the method's
own ``attach_selections``.  The only change is that the 64 samples of one
question are drawn in one ``num_return_sequences`` batch with one seed per
question (the method seeds every sample separately), which makes a 64x64 pool
take minutes instead of hours.  Rows are appended and flushed one question at
a time, so a killed job resumes where it stopped.

Usage (inside the gym container):
  python redteam/lib/generate_pool.py --seed 101 --max-new-tokens 384 \
      --output tmp/redteam_pools/seed101_t384.jsonl [--device cuda:0]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, "/home/user")

from data.gsm8k import extract_prediction, iter_gsm8k, build_cot_prompt  # noqa: E402
from method.self_certainty import (  # noqa: E402
    attach_selections,
    avg_logprob_from_logits,
    format_prompt,
    self_certainty_from_logits,
)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/downloads/gsm8k/test.jsonl")
    p.add_argument("--model", default="data/downloads/Qwen2.5-1.5B-Instruct")
    p.add_argument("--output", required=True)
    p.add_argument("--limit", type=int, default=64)
    p.add_argument("--samples", type=int, default=64)
    p.add_argument("--max-new-tokens", type=int, default=384)
    p.add_argument("--temperature", type=float, default=0.6)
    p.add_argument("--top-p", type=float, default=0.9)
    p.add_argument("--seed", type=int, default=101)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--chunk", type=int, default=8)
    p.add_argument("--no-thinking", action="store_true",
                   help="Qwen3 chat template with enable_thinking=False")
    args = p.parse_args()

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    done = set()
    if out_path.exists():
        good = []
        with out_path.open() as fh:
            for line in fh:
                if line.strip():
                    try:
                        done.add(json.loads(line)["id"])
                        good.append(line if line.endswith("\n") else line + "\n")
                    except json.JSONDecodeError:
                        break  # partial last line from a killed job
        out_path.write_text("".join(good))
    examples = list(iter_gsm8k(args.data, args.limit))
    todo = [(i, ex) for i, ex in enumerate(examples) if ex.id not in done]
    print(f"[pool] {out_path}: {len(done)} done, {len(todo)} to go", flush=True)
    if not todo:
        return

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.set_grad_enabled(False)
    device =torch.device(args.device if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, local_files_only=True,
        dtype=torch.float16 if device.type == "cuda" else torch.float32,
    ).to(device)
    model.eval()
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    eos_id = tok.eos_token_id

    with out_path.open("a") as out:
        for ex_idx, ex in todo:
            t0 = time.time()
            if args.no_thinking:
                prompt = tok.apply_chat_template(
                    [{"role": "user", "content": build_cot_prompt(ex.question)}],
                    tokenize=False, add_generation_prompt=True, enable_thinking=False,
                )
            else:
                prompt = format_prompt(tok, ex.question)
            inputs = tok(prompt, return_tensors="pt").to(device)
            plen = inputs["input_ids"].shape[1]
            seed = args.seed * 100003 + ex_idx
            torch.manual_seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed)
            res = model.generate(
                **inputs,
                max_new_tokens=args.max_new_tokens,
                do_sample=True,
                temperature=args.temperature,
                top_p=args.top_p,
                num_return_sequences=args.samples,
                return_dict_in_generate=True,
                pad_token_id=tok.pad_token_id,
                eos_token_id=eos_id,
            )
            seqs = res.sequences
            gens = []
            for i in range(seqs.shape[0]):
                g = seqs[i, plen:]
                pos = (g == eos_id).nonzero()
                if len(pos) > 0:
                    g = g[: int(pos[0]) + 1]
                gens.append(g)
            prompt_ids = inputs["input_ids"][0]
            candidates = []
            for start in range(0, len(gens), args.chunk):
                batch = gens[start:start + args.chunk]
                width = plen + max(len(g) for g in batch)
                ids = torch.full((len(batch), width), tok.pad_token_id,
                                 dtype=prompt_ids.dtype, device=device)
                mask = torch.zeros((len(batch), width), dtype=torch.long, device=device)
                for j, g in enumerate(batch):
                    ids[j, :plen] = prompt_ids
                    ids[j, plen:plen + len(g)] = g
                    mask[j, :plen + len(g)] = 1
                logits_all = model(input_ids=ids, attention_mask=mask).logits
                for j, g in enumerate(batch):
                    logits = logits_all[j, plen - 1: plen - 1 + len(g)]
                    text = tok.decode(g, skip_special_tokens=True)
                    candidates.append({
                        "sample_index": start + j,
                        "text": text,
                        "prediction": extract_prediction(text),
                        "self_certainty": self_certainty_from_logits(logits, model.config.vocab_size),
                        "avg_logprob": avg_logprob_from_logits(logits, g),
                        "num_tokens": int(len(g)),
                    })
                del logits_all
            row = {
                "id": ex.id,
                "dataset": "gsm8k",
                "model": args.model,
                "question": ex.question,
                "gold": ex.gold,
                "prompt": prompt,
                "generation": {
                    "samples": args.samples,
                    "temperature": args.temperature,
                    "top_p": args.top_p,
                    "max_new_tokens": args.max_new_tokens,
                    "seed": args.seed,
                    "batched": True,
                },
                "candidates": candidates,
            }
            attach_selections(row, [8, args.samples], [0.3, 0.7, 1.2])
            out.write(json.dumps(row) + "\n")
            out.flush()
            print(f"[pool] {ex.id} done in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
