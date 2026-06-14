# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this repo is

A **learning-by-typing** project: the owner is hand-implementing a small decoder-only LLM from scratch, following the **MiniMind** course ([jingyaogong/minimind](https://github.com/jingyaogong/minimind)), whose model structure aligns with the Qwen3 ecosystem. The end goal is the MiniMind pipeline: **Pretrain → SFT → LoRA → RLHF-DPO → distillation**. Current progress is the *model-structure* stage (RMSNorm and RoPE/YaRN done; GQA attention in progress).

This framing changes how to help here:

- **The owner types the code themselves ("跟敲").** Do **not** fill in empty stubs, complete the model, or write the next module unprompted. When asked for help, prefer explaining + reviewing what they wrote over producing finished code.
- **Empty files are intentional placeholders**, not missing work: `main.py` (stub), `dataset/llm_dataset.py`, `trianer/train_pretrain.py`, `trianer/trainer_utils.py` are all empty, awaiting their turn in the course.
- **The code is WIP and may contain in-progress bugs the owner is meant to find themselves.** Don't silently "fix" the learning code; point things out and let them decide.
- Comments and discussion are in **Chinese**; technical terms stay in English.

## Commands

Package/venv manager is **uv** (Python 3.12). There is no build step, no test suite, and no CI.

```bash
uv sync                                   # install/sync deps from uv.lock
uv run python torch_methods/rope.py       # run any single script (they print to stdout)
uv run python model/model.py              # exercise the model file
uv run ruff check .                       # lint (ruff is installed; no config = defaults)
uv run ruff format .                      # format
```

There are no tests. Scripts are "run and read the printed output" — that is the current feedback loop.

## Architecture

- **`model/model.py`** — the real model code, HuggingFace-`transformers`-style. Contains:
  - `MokioMindConfig(PretrainedConfig)` — the single source of hyperparameters. Note the GQA setup (`num_attention_heads=8`, `num_key_value_heads=2` → group size 4), `rope_theta=1e6`, optional **YaRN** long-context scaling gated by `inference_rope_scaling`, and an optional **MoE** block (`use_moe`, `n_routed_experts`, …). The config already declares features the model body hasn't implemented yet.
  - Building blocks added incrementally: `RMSNorm`, `precompute_freqs` (RoPE freqs + YaRN ramp), `apply_rotary_pos_emb` (with `rotate_half`). These are being assembled toward a full decoder-only Transformer block (RMSNorm → GQA attention w/ RoPE → SwiGLU FFN).

- **`torch_methods/`** — single-file **scratchpads**, one PyTorch op per file (`rmsnorm.py`, `rope.py`, and `gqa` in progress). The workflow is: prototype/verify an operator here in isolation (they `print()` shapes/results), then port it into `model/model.py`. Treat these as a sandbox, not library code.

- **`dataset/`**, **`trianer/`** (sic — intended "trainer"), **`main.py`** — placeholders for later MiniMind stages (data loading, pretrain loop).

## Gotchas

- **`.history/` is committed noise.** It holds hundreds of timestamped auto-snapshots (VS Code Local History extension) of `model/model.py` and the `torch_methods/` files. Ignore it when reading or searching code — the live files are `model/model.py` and `torch_methods/*.py`. Never edit files under `.history/`.
- **`.claude/skills/teach/`** is a stateful tutoring workspace for this project (MISSION.md, RESOURCES.md, `lessons/`, `learning-records/`). Read it before teaching; it records what the owner already knows and the MiniMind roadmap they're following.
