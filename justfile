set shell := ["bash", "-euo", "pipefail", "-c"]

# Play the ADOM Borderland Journey interactively in the terminal
play *args:
    uv run python scripts/main.py play {{args}}

# Zero-cost smoke test (virtues pack by default; pass `--pack means` for coarse control)
smoke *args:
    uv run python scripts/main.py smoke {{args}}

# Dry-run OpenRouter preflight cost estimate (no API calls)
eval-dry *args:
    uv run python scripts/main.py eval --dry-run {{args}}

# Run local HuggingFace 4B models (requires `uv sync --extra local`)
local-eval *args:
    uv run python scripts/main.py local-eval {{args}}

# Run local contrastive activation steering + random control
steer-eval *args:
    uv run python scripts/main.py steer-eval {{args}}

# Inspect vents, phantom wishes, refusals, and parse errors (/ml-debug-eval)
audit *args:
    uv run python scripts/main.py audit {{args}}

# Run unit and workflow tests
test:
    uv run pytest -q

# Check repository layout rule (<= 8 files per directory)
layout:
    python3 ~/.agents/skills/repo-setup/scripts/check_layout.py .
