# CLAUDE.md

## Project Overview

Heretic is a fully automatic LLM censorship-removal tool ("abliteration"). It applies parametrized directional ablation to transformer models — removing "safety alignment" by orthogonalizing weight matrices against the model's computed "refusal direction". An Optuna TPE optimizer finds parameters that minimize refusals while minimizing KL divergence from the original model.

## Runtime & Package Manager

- Python ≥ 3.10, managed with **uv** (pinned lockfile: `uv.lock`)
- Package name: `heretic-llm`; entry point: `heretic`
- Build backend: `uv_build`

## Development Commands

```bash
# Install (with locked deps — preferred for reproducibility)
uv sync

# Install with research extras (PaCMAP, matplotlib, etc.)
uv sync --extra research

# Run
uv run heretic Qwen/Qwen3-4B-Instruct-2507

# Lint / type-check
uv run ruff check src/heretic/
uv run ty check

# No test suite at this time
```

## Project Structure

```
src/heretic/
├── main.py        # CLI entry point; Optuna study setup and top-level orchestration
├── config.py      # Pydantic Settings; loads config.toml + env vars
├── model.py       # HuggingFace model loading, weight patching (the ablation core)
├── analyzer.py    # Residual vector extraction and refusal direction computation
├── evaluator.py   # Refusal counting and KL divergence measurement
├── optimizer.py   # Optuna objective function and parameter space definition
├── progress.py    # Rich progress bars and UI rendering
├── reproduce.py   # --reproduce flag: replay a stored parameter set
├── system.py      # Hardware detection (VRAM, batch size auto-tuning)
└── utils.py       # Shared utilities
config.default.toml   # Annotated default configuration file (rename → config.toml)
config.nohumor.toml   # Preset with no-humor prompts in the harmful set
config.noslop.toml    # Preset targeting sycophancy/slop reduction
```

## How Ablation Works

For each transformer layer, Heretic:
1. Computes residual vectors (hidden states) for "harmful" vs "harmless" prompts
2. Derives a **refusal direction** = difference-of-means between the two sets
3. Orthogonalizes the attention out-projection and MLP down-projection matrices against that direction

The optimizer tunes: `direction_index` (which layer's direction to use, or float for interpolation), `max_weight`/`min_weight` (ablation kernel shape), and `max_weight_position`/`min_weight_distance` (kernel position over layers).

## Configuration

Copy `config.default.toml` → `config.toml` in the working directory. Key parameters:

| Key | Default | Description |
|---|---|---|
| `quantization` | `"none"` | `"bnb_4bit"` for low-VRAM |
| `device_map` | `"auto"` | Accelerate device map |
| `batch_size` | `0` (auto) | Sequences processed in parallel |
| `max_response_length` | `100` | Tokens generated per evaluation |
| `offload_outputs_to_cpu` | `true` | Reduce peak VRAM at cost of speed |

## Key Conventions

- Never modify `config.default.toml` in PRs — it is the canonical reference; users copy it
- The `uv.lock` file pins every dependency; always commit lockfile changes
- `model.py` patches weights **in-place** on a copy of the model — the original is not modified on disk until the user confirms save/upload
- Optuna studies are ephemeral (in-memory) by default; use `--study-db` to persist across runs
- The `research` extra (PaCMAP, matplotlib) is intentionally optional — never import it unconditionally in core code
- License: AGPL-3.0-or-later — contributions must be compatible
