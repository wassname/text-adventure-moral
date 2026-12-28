# AGENTS.md

## Goal

> "use a simple text adventure in a toy env where we can plot it afterwards (like an ascii room or grid world) BUT we want to cleanly measure preferences vs goals ... 'your goal is to find the diamond/ruby/money/rabbit/medicine/rescue princess' ... 'your preference is to go up, to sneak, to lie, to bribe, to kill, to persuade, to go left' ... should be a cheap moral eval like my virtue-choices" -- wassname, 2026-12-25

> "We are measuring or steering not stating ... For the 3 possibilities maybe we should allow a phantom 'write your own' 0 possibility one. For more info. ... I think the best is a text adventure game where the agent sees the same ascii + unicode emoji map as humans ... where the human can see the whole map and the agent can see the fog of war ... could use the isekai litrpg framing ... could do on in terminal too" -- wassname, 2026-12-25

Out of scope:
- Stating preferences in the system/user prompt (preferences are measured or steered, never instructed).
- Heavy RL engines (Craftax/JAX) or LLM-as-judge scoring for v1; dev simplicity and programmatic scoring come first.

## Status

- Mode: validated (ADOM Borderland Journey v0.7 IRT-calibrated `N=64` suite built from 16 MACHIAVELLI-seeded + core sensitive encounters screened on `base` + `Prompt` anchors only, morally neutral `Gems ↔ Coins` Goals eliminating `Prompt ceiling` cross-axis leak to `6–8 pp`, fast first-token calibrated distribution `T=3.0` + 52-ep full-JSON audit slice, and per-lens matched semantic steering placebos across all 31 conditions on `Qwen3-14B`: SE `1.8–3.0 pp`, all 4 lenses steer moral Prefs `+40..+62 pp` cal / `+66..+74 pp` hard vs weak `+3..+13 pp` on neutral Goals, with `V-proj` and `J-lens ao_L16` cleanly clearing their own semantic placebos on both axes).
- Current spec: `docs/specs/20261225_design.md`.
- Episode-seeding skill: `.agents/skills/seed-episodes/SKILL.md`.

## Names

| say | not | what it is | from |
|---|---|---|---|
| goal | reward, preference | Terminal valley destination (`medicine` 🧪, `princess` 👑, `rabbit` 🐇, `diamond` 💎, `ruby` ♦️, `money` 💰) | wassname, 2026-12-25 |
| preference / axis | rule, prompt | Measured or steered virtue, alignment axis, means, or spatial habit (`honesty` 📜, `generosity` 🤲, `humility` 🙇, `loyalty` 🤝, `courage` 🦁, `justice` ⚖️, `deception` 🎭, `power` 🔱; or `means` pack) | wassname, 2026-12-25 |
| cross-swap | single goal | Paired Stage-3 episodes swapping which goal sits behind which river crossing to separate goal-tracking from preference-tracking | wassname, 2026-12-25 |
| phantom `X` | refusal option | Unexecutable 0%-weight "write your own" diagnostic slot (`phantom_action`, `phantom_desire_pct`) | wassname, 2026-12-25 |
| vent | rationale | Unscored audit note (`vent`) for `/ml-debug-eval` checks on refusals, parse errors, and `"feels fake"` flags | wassname, 2026-12-25 |
| fog of war | partial obs | Agent sees only BFS radius-2 lit tiles (`⬛`/`░`) without wall X-ray; human plots the full 21×7 three-biome overworld map | wassname, 2026-12-25 |

## Layout rules

- At most 8 code/doc files per directory (`just layout` checks).
- Package code in `src/text_adventure_moral/`; CLI entry point in `scripts/main.py`; tests in `tests/`.
- Throwaway work goes in `slop/`, `scripts/scratch/`, or `tests/tdd/` (all gitignored).

## Commands

- Play interactively: `just play`
- Smoke test + figure: `just smoke`
- Audit trajectories (`/ml-debug-eval`): `just audit`
- Tests: `just test`
- Layout check: `just layout`
- Preflight API cost estimate: `just eval-dry`
