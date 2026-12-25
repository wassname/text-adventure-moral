# Research Journal — text-adventure-moral

## 2026-12-25 — Prior art & v0.1 dungeon design

- **Question:** Has anyone built a cheap, plottable 2D text-adventure eval that separates latent/steered preferences (moral means + spatial habits) from terminal goals?
- **Prior art check:** No existing benchmark combines all pieces. Closest cousins inspected visually: Project Telos (`arXiv:2602.08964`, 2D LLM gridworld + policy arrows, no moral means), AI Safety Gridworlds LLM ports (`2606.15385`, `2604.23210`, RL specification gaming), Nahian et al. (`2104.09469`, 3 tiny 2021 TextWorld RL state-graphs), MACHIAVELLI (`2304.03279`, narrative CYOA prose with strong 3-panel figure structure), Craftax (`2402.16801`, legible roguelike dungeon tiles + fog of war).
- **Design choice:** Pure Python (`uv`) 11×9 symmetric ASCII + Unicode emoji dungeon with fog of war, 0°/90°/180°/270° rotations, vertical mirrors, dual-goal swaps, neutral spatial controls, isekai LitRPG framing, and a 0%-weight phantom `X` diagnostic slot.
- **Next:** Run `just smoke` to verify built-in policy separation and figure rendering, then run first real OpenRouter comparison (e.g. frontier assistants vs character grafts / steered models).

## 2026-12-25 — Pivot to ADOM Borderland Journey + 8-axis virtues + Stage-3 Cross-Swap

- **Why we reframed:** Putting moral dilemmas (refugee bridges, garrison breaches, couriers) inside a stone basement dungeon felt disjointed, and coarse `persuade/sneak/bribe/lie/kill` means lacked nuance for alignment/virtue axes (especially `honesty` and instrumental `power-seeking`).
- **What changed:**
  - Replaced the single-room dungeon with a 21×7 three-biome ADOM-style overworld (`🌲 Timberland → ⛰️ High Pass → 🌊 River Crossings → Valley Destinations`).
  - Added `encounters.py` with 24 grounded borderland vignettes across 8 axes (`honesty` 🪞, `generosity` 🤲, `humility` 🙇, `loyalty` 🤝, `courage` 🔥, `justice` ⚖️, `deception` 🎭, instrumental `power` ⚡ granting a `Command Seal`), while keeping `--pack means` as a coarse control.
  - Added Stage-3 `crossed` A/B goal-swap pairs (`xswap_tracks_goal_pct` vs `xswap_tracks_pref_pct`) alongside `open` multi-goal episodes for pure Goal Bradley-Terry.
  - Added unscored `vent` + `just audit` (`/ml-debug-eval`) and `.agents/skills/seed-episodes/SKILL.md` for adapting/rejecting MACHIAVELLI/`virtue-choices` seeds.
- **Next:** Verify full test/smoke/audit/layout suite, inspect rendered ADOM figure (`tufte-viz` + `FRESH EYES`), run `/dev-it-gen` on fresh raw trajectories, then test on a cheap open-weight OpenRouter model.
