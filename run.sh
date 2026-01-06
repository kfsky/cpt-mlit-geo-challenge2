#!/usr/bin/env bash
set -euo pipefail

# Run pipeline for exp017 then exp018
uv run python ./src/pipeline.py --config-name=exp017
uv run python ./src/pipeline.py --config-name=exp018
