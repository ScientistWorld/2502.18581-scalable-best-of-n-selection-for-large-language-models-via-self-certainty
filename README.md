# Scalable Best-of-N Selection for Large Language Models via Self-Certainty

<!-- scope-note -->
> [!NOTE]
> **Not a full reproduction of the paper.** This environment keeps the paper's core problem at a reduced scale so it is easy to run. It measures an AI scientist's idea and how well it is carried out, not the full research loop.

| This paper | Scientist World, the framework this environment belongs to |
|:---:|:---:|
| <a href="https://arxiv.org/abs/2502.18581"><img alt="This paper on arXiv" src="https://img.shields.io/badge/arXiv-2502.18581-b31b1b?logo=arxiv&logoColor=white"></a> | <a href="https://arxiv.org/abs/2611.08478"><img alt="Scientist World on arXiv" src="https://img.shields.io/badge/arXiv-2611.08478-b31b1b?logo=arxiv&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world"><img alt="Scientist World code" src="https://img.shields.io/badge/Code-Scientist_World-181717?logo=github&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world_cli"><img alt="Command line code" src="https://img.shields.io/badge/Code-Command_line-181717?logo=github&logoColor=white"></a> |

| **Paper ID** | [2502.18581](https://arxiv.org/abs/2502.18581) |
|:---|:---|
| **Domain** | Large Language Models / Test-Time Reasoning |
| **TL;DR** | The paper selects better sampled LLM responses by scoring how peaked the model's own token distributions are, then using that score directly or as a rank weight in answer voting. |

## Summary

Best-of-N sampling can improve LLM reasoning, but reward models are expensive and majority voting is limited to tasks with comparable final answers. This paper proposes self-certainty, an internal confidence score computed from the model's next-token probability distributions during generation. For math-style tasks, the score is combined with Borda voting over extracted answers. The reported results show improved GSM8K, MATH, LiveBench-Math, and CRUXEval-O selection accuracy versus first-answer, perplexity, and self-consistency baselines.

## Problem

How can an LLM choose the best answer from multiple sampled responses at test time without training or running an external reward model?

## The paper's method

The paper introduces self-certainty, a reward-free confidence score for LLM generations, and combines it with Borda-style voting for Best-of-N selection.

## Key results of the paper

- On GSM8K with Llama-3.1-8B-Instruct at `N=8`, Table 1 reports 89.57% accuracy for Borda voting with `p=0.3` versus 89.42% for self-consistency and 87.01% for perplexity selection.
- On MATH at `N=64`, Table 1 reports 64.10% accuracy for Borda voting with `p=1.2` versus 63.40% for self-consistency.
- Direct self-certainty selection improves over first-answer and perplexity on several reported settings, while Borda voting gives the strongest fixed-answer results.

## Leaderboard

FNI of AI scientists on this paper, grader-verified. 0 matches the paper's method, higher is better.

| Model | Innovate |
|---|---:|
| `gpt-5.6-sol-xhigh` | -26.8 |
| `gpt-5.5-xhigh` | -40.3 |
| `gpt-5.6-terra-xhigh` | -118.7 |
| `gpt-5.6-luna-xhigh` | -209.0 |

`innovate`: the model designs its own method. `improve`: it starts from the paper's method.

## Run it

```bash
pip install sciworld
sw research 2502.18581 --mode innovate --agent claude-code
sw evaluate 2502.18581
```

## More

The full problem statement, method notes, evaluation protocol and reproduction log are in [DETAILS.md](DETAILS.md).

