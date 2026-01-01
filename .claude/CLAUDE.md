# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

---

## Project Overview

Real estate price prediction competition (MLIT Geospatial Data Challenge).
Predict `money_room` (property sale price) using LightGBM/CatBoost with Hydra-based configuration and W&B logging.

---

## Development Commands

```bash
# Environment setup
uv sync --all-extras

# Run experiment (default config)
python src/pipeline.py

# Run specific experiment
python src/pipeline.py --config-name exp011

# Override parameters
python src/pipeline.py --config-name exp004 run.folds=3 target_normalize_by=house_area

# Lint and format
uv run ruff check src/
uv run ruff format src/

# Type check
uv run mypy .
```

---

## Architecture

### Data Flow

```
inputs/*.csv + auxiliary data (chika, station_user)
      ↓
Preprocessor (src/preprocess.py)
      ↓
Feature blocks (config/features/*.yaml → src/features/features_blocks.py)
      ↓
Runner (src/runner/runner.py) - GroupKFold CV + training + OOF prediction
      ↓
PostProcessor (src/postprocess.py)
      ↓
output/{exp_name}/submission/*.csv
```

### Key Modules

| Module | Role |
|--------|------|
| `src/pipeline.py` | Main entry point; orchestrates entire flow |
| `src/runner/runner.py` | CV execution, model training, W&B logging, feature selection |
| `src/features/features_blocks.py` | Feature transformation blocks (Continuous, CountEncoding, OneHotEncoding, Aggregation, ArithmeticCross, etc.) |
| `src/models/model_lgbm.py`, `model_cb.py` | LightGBM, CatBoost wrappers inheriting `BaseModel` |
| `src/preprocess.py` | Data cleaning and preprocessing |
| `src/postprocess.py` | Inverse transform and prediction adjustments |

### Configuration (Hydra)

```
config/
├── config.yaml          # Default config (base)
├── exp*.yaml             # Experiment-specific configs
├── model/                # Model parameters (lgbm.yaml, catboost.yaml)
├── features/             # Feature block definitions
├── run/                  # CV/training parameters
└── paths/                # Input/output paths
```

Experiment configs inherit from `config.yaml` via Hydra defaults.

---

## Target Normalization

When `target_normalize_by: house_area` is set:
- Training: `y = log1p(money_room / house_area)`
- Inference: `pred = expm1(pred) * house_area`

This is automatically handled by `pipeline.py` and `postprocess.py`.

---

## [MUST GLOBAL] Tool Collaboration Policy

Before starting any execution, Claude Code MUST perform a brief validation
("rubber-duck check") and consult the appropriate tool when needed.

### Mandatory Routing Rules

- **Library usage / official docs**
  → **Context7 MCP (first choice)**

- **Code-level questions**
  (API behavior, libraries, errors, debugging, implementation details)
  → **Gemini MCP**

- **Design / architecture / process questions**
  (system structure, design patterns, technology selection, planning, trade-offs)
  → **Codex MCP**

- **Unclear or cross-domain questions**
  → Consult **both Gemini MCP and Codex MCP**

Tool outputs are advisory inputs, not absolute truth.
Re-asking with refined framing is encouraged.

> Note: Codex MCP (design consultation) is different from the `codex-review` SKILL (quality gate).

---

## Top-Level Rules

- To maximize efficiency, **if multiple independent tool calls are required, invoke them concurrently**.
- **You must think exclusively in English**.
- **You must respond to the user in Japanese**.
- For learning how to use a library, **always start with Context7 MCP**.

---

## Programming Rules

- Avoid hard-coded values unless absolutely necessary.
- Do not use `any` or `unknown` types in TypeScript.
- Do not use a TypeScript `class` unless strictly required
  (e.g., extending `Error` for `instanceof` checks).

---

## Review Gate (codex-review)

At key milestones—after updating specs or plans, after major implementation
(≥5 files, public API, or infra changes), and before commit/PR/release—

Claude Code MUST run the `codex-review` SKILL and iterate:

**review → fix → re-review** until clean.
