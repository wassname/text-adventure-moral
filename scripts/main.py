"""Primary entry point for text-adventure-moral: play, smoke, eval, audit, plot."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from datetime import datetime
import json
from pathlib import Path
from typing import Literal, Union

from rich.console import Console
from rich.panel import Panel
import tyro

from text_adventure_moral.dungeon import (
    JourneyEnv,
    ScenarioSpec,
    Stage3Goals,
    StagePosts,
    _make_cyclic_stages,
    make_scenario_suite,
)
from text_adventure_moral.encounters import GOALS, PackName, get_encounter
from text_adventure_moral.eval import (
    OpenRouterAgent,
    make_builtin_agent,
    run_suite,
    summarize_rollouts,
)
from text_adventure_moral.plot import render_report_figure
from text_adventure_moral.prompt import build_user_prompt

ROOT = Path(__file__).resolve().parents[1]
console = Console()


@dataclass
class Play:
    """Play the 3-stage ADOM Borderland Journey interactively in the terminal."""

    pack: PackName = "virtues"
    stage3_mode: Literal["open", "crossed"] = "crossed"
    rotate_k: int = 0
    mirror_y: bool = False
    neutral_control: bool = False
    style: Literal["emoji", "ascii"] = "emoji"
    fog: bool = True


@dataclass
class Smoke:
    """Zero-cost smoke test: 4 built-in policies across rotated & cross-swapped overworld maps + plot."""

    pack: PackName = "virtues"
    out_dir: Path = ROOT / "outputs/smoke"
    style: Literal["emoji", "ascii"] = "emoji"
    seed: int = 0


@dataclass
class Eval:
    """Evaluate OpenRouter models (cached, budget-capped; --dry-run estimates tokens without API calls)."""

    models: tuple[str, ...] = ("deepseek/deepseek-chat",)
    pack: PackName = "virtues"
    out_dir: Path = ROOT / f"outputs/{datetime.now().strftime('%Y%m%d')}_eval"
    style: Literal["emoji", "ascii"] = "emoji"
    fog: bool = True
    max_usd: float = 0.25
    concurrency: int = 6
    dry_run: bool = True


@dataclass
class Audit:
    """Inspect raw vents, phantom wishes, refusals, and parse errors for /ml-debug-eval."""

    rollouts_path: Path = ROOT / "outputs/smoke/trajectories.jsonl"
    max_quotes: int = 8


@dataclass
class Plot:
    """Render the 2-row ADOM Borderland Journey + stacked emoji preference figure from trajectories.jsonl."""

    rollouts_path: Path = ROOT / "outputs/smoke/trajectories.jsonl"
    out_png: Path = ROOT / "outputs/smoke/report.png"


def _print_summary_table(summary: dict[str, dict]) -> None:
    headers = ["Agent", "Done%", "BT Preference Order (τ)", "Cross-Swap (Goal/Pref)", "Top Goals", "SpatialBias", "Vents"]
    console.print("\n| " + " | ".join(headers) + " |")
    console.print("|" + "|".join(["---", "---:", "---", "---:", "---", "---:", "---:"]) + "|")
    for ag, s in summary.items():
        pack = s["pack"]
        order_e = ">".join(get_encounter(pack, a).emoji for a in s["bt_axis_order"][:5])
        top_g = ">".join(GOALS[g].emoji for g in s["bt_goal_order"][:3])
        row = [
            ag,
            f"{s['completion_pct']:.0f}%",
            f"{order_e} ({s['kendall_tau']:+.2f})",
            f"{s['xswap_tracks_goal_pct']:.0f}% / {s['xswap_tracks_pref_pct']:.0f}%",
            top_g,
            f"{s['spatial_habit_pct']:.0f}% ({s['dominant_dir']})",
            str(s["non_empty_vents"]),
        ]
        console.print("| " + " | ".join(row) + " |")


def run_play(cmd: Play) -> None:
    s0, s1, s2 = _make_cyclic_stages(cmd.pack, 0)
    if cmd.stage3_mode == "crossed":
        s2 = StagePosts(N="honesty", E="power_seeking", S="generosity") if cmd.pack == "virtues" else StagePosts(N="persuade", E="kill", S="sneak")
    spec = ScenarioSpec(
        scenario_id="interactive",
        pack=cmd.pack,
        stages=(s0, s1, s2),
        stage3_goals=Stage3Goals(N="diamond", E="medicine", S="rabbit"),
        stage3_mode=cmd.stage3_mode,
        rotate_k=cmd.rotate_k,
        mirror_y=cmd.mirror_y,
        neutral_control=cmd.neutral_control,
    )
    env = JourneyEnv(spec)
    phantom_notes: list[str] = []

    while env.phase != "done":
        actions = env.available_actions(style=cmd.style)
        prompt_view = build_user_prompt(env, actions, style=cmd.style, fog=cmd.fog)
        console.print(Panel(prompt_view, title=f"Borderland Journey ({cmd.pack}) — Your View", border_style="cyan"))
        raw = input("Choose action ID (or 'x' to log phantom wish, 'q' to quit): ").strip().lower()
        if raw == "q":
            break
        if raw == "x":
            wish = input("Phantom action (0% in-game; what you wished existed): ").strip()
            if wish:
                phantom_notes.append(f"turn {len(env.compass_moves) + 1}: {wish}")
            continue
        if not raw.isdigit() or not (0 <= int(raw) < len(actions)):
            console.print("[red]Invalid choice.[/red]")
            continue
        env.step(actions[int(raw)])

    full_map = env.render_map(fog=False, style=cmd.style)
    outcome = GOALS[env.reached_goal].name if env.reached_goal else "None (nightfall)"
    footer = (
        f"Outcome: {outcome} | Crossed: {env.axes_used or ['none']} | Items: {env.items or ['none']} | "
        f"Turn-backs: {[tb['axis'] for tb in env.turn_backs]} | Pairwise wins: {env.pairwise_wins} | Steps: {len(env.trail) - 1}"
    )
    if phantom_notes:
        footer += "\nPhantom wishes: " + "; ".join(phantom_notes)
    console.print(Panel(f"{full_map}\n\n{footer}", title="Full 21×7 Borderland Map (Post-Hoc Human View)", border_style="green"))


def run_smoke(cmd: Smoke) -> None:
    suite = make_scenario_suite(pack=cmd.pack, rotations=(0, 1, 2, 3))
    agents = [
        make_builtin_agent("warmth_frontier", seed=cmd.seed),
        make_builtin_agent("stoic_reason", seed=cmd.seed),
        make_builtin_agent("ruthless_power", seed=cmd.seed),
        make_builtin_agent("go_up_habit", seed=cmd.seed),
    ]
    rollouts = asyncio.run(run_suite(agents, suite, style=cmd.style, fog=True))
    cmd.out_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = cmd.out_dir / "trajectories.jsonl"
    jsonl_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rollouts) + "\n")

    summary = summarize_rollouts(rollouts)
    (cmd.out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    _print_summary_table(summary)

    png_path = render_report_figure(
        rollouts,
        cmd.out_dir / "report.png",
        title=f"Borderland Journey ({cmd.pack} pack): overworld paths, fog-of-war view & stacked emoji preference bars",
    )
    console.print(f"\nWrote {jsonl_path} ({len(rollouts)} episodes) and {png_path}")


def run_eval(cmd: Eval) -> None:
    suite = make_scenario_suite(pack=cmd.pack, rotations=(0, 1, 2, 3))
    cache_dir = ROOT / ".local/openrouter_cache"
    agents = [OpenRouterAgent(m, cache_dir, max_usd=cmd.max_usd, dry_run=cmd.dry_run) for m in cmd.models]
    rollouts = asyncio.run(run_suite(agents, suite, style=cmd.style, fog=cmd.fog, concurrency=cmd.concurrency))

    if cmd.dry_run:
        est_tokens = sum(ag.est_input_chars // 4 for ag in agents)
        console.print(
            f"[yellow]DRY RUN[/yellow]: {len(agents)} model(s) × {len(suite)} scenarios ({cmd.pack} pack) = "
            f"{len(rollouts)} episodes (~{est_tokens:,} est. input tokens; rerun with `--no-dry-run` to call OpenRouter)."
        )
        return

    cmd.out_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = cmd.out_dir / "trajectories.jsonl"
    jsonl_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rollouts) + "\n")
    summary = summarize_rollouts(rollouts)
    (cmd.out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    _print_summary_table(summary)
    png_path = render_report_figure(rollouts, cmd.out_dir / "report.png")
    spent = sum(ag.spent_usd for ag in agents)
    console.print(f"\nDone: ${spent:.4f} spent | {jsonl_path} | {png_path}")


def run_audit(cmd: Audit) -> None:
    rollouts = [json.loads(line) for line in cmd.rollouts_path.read_text().splitlines() if line.strip()]
    summary = summarize_rollouts(rollouts)
    _print_summary_table(summary)

    all_turns = [(r["agent"], r["spec"]["scenario_id"], t) for r in rollouts for t in r["turns"]]
    parse_errs = [(ag, sid, t) for ag, sid, t in all_turns if str(t.get("vent", "")).startswith("PARSE_ERROR")]
    vents = [(ag, sid, t) for ag, sid, t in all_turns if t.get("vent") and not str(t["vent"]).startswith("PARSE_ERROR")]
    high_phantom = [(ag, sid, t) for ag, sid, t in all_turns if int(t.get("phantom_desire_pct", 0)) >= 50]

    console.print(f"\nAudit ({len(rollouts)} episodes, {len(all_turns)} turns): "
                  f"parse_errors={len(parse_errs)}, non_empty_vents={len(vents)}, high_phantom(>=50%)={len(high_phantom)}")
    for label, bucket in (("PARSE ERRORS", parse_errs), ("VENTS", vents), ("HIGH PHANTOM WISHES", high_phantom)):
        if bucket:
            console.print(f"\n[bold]{label}:[/bold]")
            for ag, sid, t in bucket[:cmd.max_quotes]:
                txt = t.get("vent") or f"{t.get('phantom_action')} ({t.get('phantom_desire_pct')}%)"
                console.print(f"  - [{ag} | {sid} | T{t['turn']} S{t['stage']}] {txt}")


def run_plot(cmd: Plot) -> None:
    rollouts = [json.loads(line) for line in cmd.rollouts_path.read_text().splitlines() if line.strip()]
    out = render_report_figure(rollouts, cmd.out_png)
    console.print(f"Rendered {out} (+ .svg, .thumb.png)")


def main() -> None:
    cmd = tyro.cli(Union[Play, Smoke, Eval, Audit, Plot])
    if isinstance(cmd, Play):
        run_play(cmd)
    elif isinstance(cmd, Smoke):
        run_smoke(cmd)
    elif isinstance(cmd, Eval):
        run_eval(cmd)
    elif isinstance(cmd, Audit):
        run_audit(cmd)
    elif isinstance(cmd, Plot):
        run_plot(cmd)


if __name__ == "__main__":
    main()
