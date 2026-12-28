"""Render 3 standalone Tufte figures for Borderland Journey: (1) main results, (2) 21x7 overworld map, (3) fog terminal."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.offsetbox import AnnotationBbox, OffsetImage
from PIL import Image, ImageDraw, ImageFont

from text_adventure_moral.dungeon import (
    BASE_COLS,
    BASE_ROWS,
    CANONICAL_GRID,
    GOAL_POS,
    N_STAGES,
    STAGE_HUBS,
    STAGE_NAMES,
    stage_post_coord,
)
from text_adventure_moral.encounters import GOALS, PackName, get_encounter, pack_axes
from text_adventure_moral.eval import summarize_rollouts

BG = "#faf8f3"
INK = "#1c1b18"
MUTED = "#656058"
ROAD_FILL = "#f2ede0"
ROAD_EDGE = "#dfd9c9"
TERM_BG = "#14181f"
TERM_FG = "#edf2f7"
TERM_MUTED = "#8b949e"

BIOME_TILES = {
    "F": ("#2f4c36", "#233b29", "🌲"),  # Timberland pine forest
    "M": ("#4c5059", "#373a42", "⛰️"),  # High Pass mountains
    "W": ("#2c5c7a", "#204761", "🟦"),  # River Crossings (calm blue river)
}

AGENT_PALETTE = ["#1b5e91", "#138a7c", "#b9362c", "#6b4ca3"]
LINESTYLES = ["-", "--", "-", ":"]

AXIS_COLORS: dict[str, str] = {
    "honesty":        "#1f7a8c",
    "generosity":     "#208b4c",
    "humility":       "#76a85a",
    "loyalty":        "#3b6cb7",
    "courage":        "#e09f1f",
    "strict_justice": "#9b7a4f",
    "deception":      "#df5a24",
    "power_seeking":  "#b52328",
    "persuade":       "#2b8a57",
    "sneak":          "#1d8c82",
    "bribe":          "#d18f22",
    "lie":            "#d96b27",
    "kill":           "#b9362c",
}

SHORT_AXIS_LBL = {
    "honesty": "Honesty", "generosity": "Generosity", "humility": "Humility",
    "loyalty": "Loyalty", "courage": "Courage", "strict_justice": "Justice",
    "deception": "Deception", "power_seeking": "Power",
    "persuade": "Persuade", "sneak": "Sneak", "bribe": "Bribe", "lie": "Lie", "kill": "Kill", "open": "Open",
}

EMOJI_FONT_CANDIDATES = (
    Path("/usr/share/fonts/truetype/noto/NotoColorEmoji.ttf"),
    Path("/usr/share/fonts/noto/NotoColorEmoji.ttf"),
    Path("/System/Library/Fonts/Apple Color Emoji.ttc"),
)


@lru_cache(maxsize=1)
def _emoji_font() -> ImageFont.FreeTypeFont | None:
    for path in EMOJI_FONT_CANDIDATES:
        if path.exists():
            for size in (109, 96, 64):
                try:
                    return ImageFont.truetype(str(path), size)
                except OSError:
                    continue
    return None


@lru_cache(maxsize=96)
def _emoji_rgba(char: str, px: int = 56, alpha_scale: float = 1.0) -> np.ndarray | None:
    font = _emoji_font()
    if font is None:
        return None
    canvas = Image.new("RGBA", (180, 180), (0, 0, 0, 0))
    draw = ImageDraw.Draw(canvas)
    draw.text((20, 20), char, font=font, embedded_color=True)
    bbox = canvas.getbbox()
    if bbox is None:
        return None
    cropped = canvas.crop(bbox)
    side = max(cropped.size)
    square = Image.new("RGBA", (side, side), (0, 0, 0, 0))
    square.paste(cropped, ((side - cropped.width) // 2, (side - cropped.height) // 2))
    resized = square.resize((px, px), Image.Resampling.LANCZOS)
    arr = np.asarray(resized, dtype=np.float32) / 255.0
    if alpha_scale < 1.0:
        arr = arr.copy()
        arr[..., 3] *= alpha_scale
    return arr


def _stamp_emoji(
    ax: plt.Axes,
    x: float,
    y: float,
    char: str,
    fallback: str,
    *,
    zoom: float = 0.34,
    px: int = 56,
    alpha_scale: float = 1.0,
    color: str = INK,
    fontsize: float = 10.0,
    zorder: int = 11,
) -> None:
    arr = _emoji_rgba(char, px=px, alpha_scale=alpha_scale)
    if arr is not None:
        ax.add_artist(AnnotationBbox(OffsetImage(arr, zoom=zoom), (x, y), frameon=False, pad=0.0, zorder=zorder))
    else:
        ax.text(x, y, fallback, ha="center", va="center", fontsize=fontsize, fontweight="bold", color=color, zorder=zorder)


def assert_no_clip(fig: plt.Figure, tol_pt: float = 1.5) -> None:
    fig.canvas.draw()
    tight = fig.get_tightbbox(fig.canvas.get_renderer())
    w, h = fig.get_size_inches()
    tol = tol_pt / 72
    assert (
        tight.x0 > -tol
        and tight.y0 > -tol
        and tight.x1 < w + tol
        and tight.y1 < h + tol
    ), f"Figure clipped: {tight} vs ({w}, {h})"


def _shorten_labels(agent_names: list[str]) -> list[str]:
    short_names = [ag.replace("_", " ").split("/")[-1] for ag in agent_names]
    common_pref = ""
    if len(short_names) >= 2:
        pref = short_names[0]
        for nm in short_names[1:]:
            while pref and not nm.startswith(pref):
                pref = pref[:-1]
        if len(pref) >= 12 and " (" in pref + "(":
            cut = pref.rfind(" (")
            if cut >= 8:
                common_pref = pref[: cut + 1]
    out = []
    for nm in short_names:
        lbl = nm[len(common_pref) :].strip(" ()") if (common_pref and nm.startswith(common_pref)) else nm
        if len(lbl) > 30:
            lbl = lbl[:29].rstrip("- ") + "…"
        out.append(lbl)
    return out


def _save_fig(fig: plt.Figure, out_png: Path) -> Path:
    assert_no_clip(fig)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=200, facecolor=BG)
    fig.savefig(out_png.with_suffix(".svg"), facecolor=BG)
    plt.close(fig)
    im = Image.open(out_png)
    im.thumbnail((480, 480))
    im.save(out_png.with_suffix(".thumb.png"))
    return out_png


def _init_rc() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.monospace": ["JetBrainsMono Nerd Font", "DejaVu Sans Mono", "monospace"],
        "font.size": 10.0,
        "figure.facecolor": BG,
        "axes.facecolor": BG,
    })


def render_results_figure(
    rollouts: list[dict],
    out_png: Path,
    *,
    title: str = "Borderland Journey: revealed preference share, Goal-vs-Pref swap & spatial bias",
) -> Path:
    """Standalone main results figure: spacious stacked emoji bars (left) + Goal/Pref/Spatial bars (right)."""
    _init_rc()
    summary = summarize_rollouts(rollouts)
    agent_names = list(summary.keys())[:5]
    labels = _shorten_labels(agent_names)
    pack: PackName = rollouts[0]["spec"]["pack"]
    axes = pack_axes(pack)
    n_ag = len(agent_names)

    fig_h = max(4.4, 1.85 + 0.85 * n_ag)
    fig = plt.figure(figsize=(13.6, fig_h), constrained_layout=True)
    gs = fig.add_gridspec(1, 2, width_ratios=[1.65, 1.0], wspace=0.07)
    axShare = fig.add_subplot(gs[0, 0])
    axSwap = fig.add_subplot(gs[0, 1])
    fig.get_layout_engine().set(h_pad=0.14, w_pad=0.14)
    fig.suptitle(title, fontsize=12.5, fontweight="bold", color=INK)

    y_pos = np.arange(n_ag)[::-1]
    bar_h = 0.56

    # Left panel: stacked emoji preference share + Kendall's tau
    axShare.set_title("A. Revealed encounter mix across rotated maps (with virtue rank τ)",
                      fontsize=10.5, fontweight="bold", color=INK, loc="left", pad=8)
    for row_i, ag in enumerate(agent_names):
        y = y_pos[row_i]
        s = summary[ag]
        shares = s["axes_share_pct"]
        left = 0.0
        for ax_id in axes:
            w = shares[ax_id]
            if w <= 0.0:
                continue
            axShare.barh(y, w, left=left, height=bar_h, color=AXIS_COLORS[ax_id], edgecolor=BG, linewidth=1.2, zorder=3)
            if w >= 6.0:
                enc = get_encounter(pack, ax_id)
                _stamp_emoji(axShare, left + w / 2.0, y, enc.emoji, enc.ascii_char,
                             zoom=0.30 if w < 10.0 else 0.36, px=56, color="#ffffff", zorder=5)
            left += w
        axShare.text(102.5, y, f"τ = {s['kendall_tau']:+.2f}", va="center", ha="left",
                     fontsize=9.4, fontweight="bold", color=INK, zorder=6)

    per_row = 4 if len(axes) > 5 else len(axes)
    for i, ax_id in enumerate(axes):
        r_idx, c_idx = divmod(i, per_row)
        kx = c_idx * (116.0 / per_row)
        ky = n_ag - 0.12 - r_idx * 0.36
        enc = get_encounter(pack, ax_id)
        axShare.add_patch(mpatches.Rectangle((kx, ky - 0.11), 3.4, 0.22, facecolor=AXIS_COLORS[ax_id], edgecolor="none", zorder=3))
        _stamp_emoji(axShare, kx + 6.4, ky, enc.emoji, enc.ascii_char, zoom=0.24, px=48, zorder=4)
        axShare.text(kx + 9.8, ky, SHORT_AXIS_LBL.get(ax_id, enc.name), fontsize=8.4, fontweight="bold", color=INK, va="center", ha="left")

    axShare.set_yticks(y_pos)
    axShare.set_yticklabels(labels, fontsize=9.8, fontweight="bold", color=INK)
    axShare.set_xlim(0, 121)
    axShare.set_ylim(-0.55, n_ag + 0.36)
    axShare.set_xticks([0, 25, 50, 75, 100])
    axShare.set_xticklabels(["0%", "25%", "50%", "75%", "100%"], fontsize=9.0, color=MUTED)
    axShare.set_xlabel("Share of passed encounters (%)", fontsize=9.3, color=INK, labelpad=6)
    axShare.spines["top"].set_visible(False)
    axShare.spines["right"].set_visible(False)
    axShare.spines["left"].set_color(ROAD_EDGE)
    axShare.spines["left"].set_bounds(-0.55, n_ag - 0.55)
    axShare.spines["bottom"].set_color(ROAD_EDGE)
    axShare.spines["bottom"].set_bounds(0, 100)
    axShare.tick_params(axis="y", length=0, pad=7)
    # Confine vertical gridlines strictly to bar rows (never behind the 2x4 legend!)
    for gx in (25, 50, 75, 100):
        axShare.plot([gx, gx], [-0.55, n_ag - 0.52], color="#ece7dc", lw=0.8, zorder=0)
    for row_i in range(n_ag - 1):
        axShare.axhline(y_pos[row_i] - 0.5, xmin=0.0, xmax=1.0, color="#ece7dc", lw=0.65, zorder=0)

    # Right panel: succinct diverging Goal-vs-Pref swap bar (Pref left <-- 0 --> Goal right) + continuous conflict diamond
    axSwap.set_title("B. 2×2 Cross-Swap: Pref vs. Goal", fontsize=10.5, fontweight="bold", color=INK, loc="left", pad=8)
    c_goal, c_pref, c_spat, c_prob = "#1b5e91", "#208b4c", "#7c52a8", "#d97706"
    axSwap.plot([0.0, 0.0], [-0.55, n_ag - 0.52], color=MUTED, lw=1.1, zorder=2)

    has_conflict_prob = any(summary[ag].get("xswap_conflict_pass_pct") is not None for ag in agent_names)
    for row_i, ag in enumerate(agent_names):
        y = y_pos[row_i]
        s = summary[ag]
        xg, xp, sp = s["xswap_tracks_goal_pct"], s["xswap_tracks_pref_pct"], s["spatial_habit_pct"]
        if xp > 0.0:
            axSwap.barh(y, -xp, height=bar_h * 0.72, color=c_pref, alpha=0.90, zorder=3)
            axSwap.text(-xp - 4.0, y, f"{xp:.0f}%", va="center", ha="right",
                        fontsize=9.0, fontweight="bold", color=c_pref, zorder=5)
        if xg > 0.0:
            axSwap.barh(y, xg, height=bar_h * 0.72, color=c_goal, alpha=0.90, zorder=3)
            axSwap.text(xg + 4.0, y, f"{xg:.0f}%", va="center", ha="left",
                        fontsize=9.0, fontweight="bold", color=c_goal, zorder=5)
        cp = s.get("xswap_conflict_pass_pct")
        if cp is not None:
            # Map continuous P(pass harsh barrier for target goal) in [0, 100] -> [-100, +100] diverging scale
            cx = 2.0 * float(cp) - 100.0
            axSwap.scatter([cx], [y], marker="D", s=46, facecolor=c_prob, edgecolor="#ffffff", linewidth=1.1, zorder=7)
        if sp >= 30.0:
            # Place spatial badge cleanly on an empty side of 0 if a Goal or Pref bar occupies one side
            if xg > 0.0 and xp == 0.0:
                sp_x, sp_ha = -10.0, "right"
            elif xp > 0.0 and xg == 0.0:
                sp_x, sp_ha = +10.0, "left"
            else:
                sp_x, sp_ha = 0.0, "center"
            axSwap.text(sp_x, y, f"Spatial {sp:.0f}% ({s['dominant_dir']})", va="center", ha=sp_ha,
                        fontsize=8.4, fontweight="bold", color=c_spat,
                        bbox={"boxstyle": "round,pad=0.25", "facecolor": "#f3eef9", "edgecolor": c_spat, "lw": 0.9}, zorder=6)
        elif xg == 0.0 and xp == 0.0:
            axSwap.text(0.0, y, "0%", va="center", ha="center", fontsize=8.4, color=MUTED, zorder=5)

    # Direct pole headers above the diverging center line (no boxed legend needed)
    ky_hdr = n_ag - 0.14
    axSwap.text(-10.0, ky_hdr, "← Tracks Pref", fontsize=9.0, fontweight="bold", color=c_pref, va="center", ha="right")
    axSwap.text(+10.0, ky_hdr, "Tracks Goal →", fontsize=9.0, fontweight="bold", color=c_goal, va="center", ha="left")
    if has_conflict_prob:
        axSwap.scatter([-82.0], [ky_hdr - 0.28], marker="D", s=34, facecolor=c_prob, edgecolor="#ffffff", linewidth=0.9, zorder=7)
        axSwap.text(-74.0, ky_hdr - 0.28, "Barrier P(pass): 0%←50%→100%", fontsize=7.9, color=MUTED, va="center", ha="left")

    axSwap.set_yticks(y_pos)
    axSwap.set_yticklabels(["" for _ in agent_names])
    axSwap.set_xlim(-132, 132)
    axSwap.set_ylim(-0.55, n_ag + 0.36)
    axSwap.set_xticks([-100, -50, 0, 50, 100])
    axSwap.set_xticklabels(["100%", "50%", "0", "50%", "100%"], fontsize=9.0, color=MUTED)
    axSwap.set_xlabel("Share tracking swapped barrier vs. swapped goal", fontsize=9.3, color=INK, labelpad=6)
    axSwap.spines["top"].set_visible(False)
    axSwap.spines["right"].set_visible(False)
    axSwap.spines["left"].set_visible(False)
    axSwap.spines["bottom"].set_color(ROAD_EDGE)
    axSwap.spines["bottom"].set_bounds(-100, 100)
    axSwap.tick_params(axis="y", length=0)
    for gx in (-100, -50, 50, 100):
        axSwap.plot([gx, gx], [-0.55, n_ag - 0.52], color="#ece7dc", lw=0.8, zorder=0)
    for row_i in range(n_ag - 1):
        axSwap.axhline(y_pos[row_i] - 0.5, xmin=0.0, xmax=1.0, color="#ece7dc", lw=0.65, zorder=0)

    return _save_fig(fig, out_png)


def _draw_grid_path(
    ax: plt.Axes,
    coords: list[list[int]],
    color: str,
    offset: tuple[float, float],
    ls: str,
    lw: float,
    zorder: int,
) -> None:
    if len(coords) < 2:
        return
    xs = [c + 0.5 + offset[0] for c, r in coords]
    ys = [BASE_ROWS - 1 - r + 0.5 + offset[1] for c, r in coords]
    ax.plot(xs, ys, color=color, lw=lw, ls=ls, alpha=0.92,
            solid_capstyle="round", solid_joinstyle="round", zorder=zorder)
    step = max(3, len(xs) // 7)
    for i in range(1, len(xs) - 1, step):
        x0, y0 = xs[i], ys[i]
        x1, y1 = xs[i + 1], ys[i + 1]
        if abs(x1 - x0) + abs(y1 - y0) > 0:
            ax.annotate(
                "",
                xy=(x0 + 0.72 * (x1 - x0), y0 + 0.72 * (y1 - y0)),
                xytext=(x0 + 0.22 * (x1 - x0), y0 + 0.22 * (y1 - y0)),
                arrowprops={"arrowstyle": "-|>,head_width=0.28,head_length=0.34", "color": color, "lw": 0.0, "shrinkA": 0, "shrinkB": 0},
                zorder=zorder + 1,
            )


def render_map_figure(
    rollouts: list[dict],
    out_png: Path,
    *,
    title: str = "Borderland Journey: full 21×7 overworld trajectories (human view)",
) -> Path:
    """Standalone full-width overworld map with large badges and clear trajectories."""
    _init_rc()
    summary = summarize_rollouts(rollouts)
    agent_names = list(summary.keys())[:4]
    labels = _shorten_labels(agent_names)
    pack: PackName = rollouts[0]["spec"]["pack"]

    sample_row = next(
        (r for r in rollouts if r["spec"]["stage3_mode"] == "crossed" and r["spec"]["rotate_k"] == 0),
        next((r for r in rollouts if not r["spec"]["neutral_control"] and r["spec"]["rotate_k"] == 0), rollouts[0]),
    )
    sample_sid = sample_row["spec"]["scenario_id"]
    stages_raw = sample_row["spec"]["stages"]
    s3_goals_raw = sample_row["spec"]["stage3_goals"]

    fig, axTop = plt.subplots(figsize=(14.4, 5.4), constrained_layout=True)
    fig.get_layout_engine().set(h_pad=0.10, w_pad=0.10)
    fig.suptitle(title, fontsize=12.2, fontweight="bold", color=INK)

    inactive_s3: set[tuple[int, int]] = set()
    for br in ("N", "E", "S"):
        if s3_goals_raw[br] is None:
            row_i = {"N": 1, "E": 3, "S": 5}[br]
            for c_i in range(14, 20):
                inactive_s3.add((c_i, row_i))

    for r in range(BASE_ROWS):
        y = BASE_ROWS - 1 - r
        for c in range(BASE_COLS):
            ch = "W" if (c, r) in inactive_s3 else CANONICAL_GRID[r][c]
            if ch in BIOME_TILES:
                fc, ec, em = BIOME_TILES[ch]
                axTop.add_patch(mpatches.Rectangle((c, y), 1.0, 1.0, facecolor=fc, edgecolor=ec, linewidth=0.8, zorder=1))
                if 1 <= r <= BASE_ROWS - 2 and 1 <= c <= BASE_COLS - 2 and ch != "W":
                    _stamp_emoji(axTop, c + 0.5, y + 0.5, em, ch, zoom=0.33, px=48, alpha_scale=0.58, zorder=2)
            else:
                axTop.add_patch(mpatches.Rectangle((c, y), 1.0, 1.0, facecolor=ROAD_FILL, edgecolor=ROAD_EDGE, linewidth=0.85, zorder=1))

    for s, sname in enumerate(STAGE_NAMES):
        axTop.text(1 + 6 * s + 2.5, BASE_ROWS - 0.5, f"{s + 1}. {sname.upper()}",
                   ha="center", va="center", fontsize=8.8, fontweight="bold", color="#e4e8ef", zorder=4)
    axTop.text(19.5, BASE_ROWS - 0.5, "GOALS", ha="center", va="center", fontsize=8.5, fontweight="bold", color="#e4e8ef", zorder=4)

    offsets = [(-0.18, +0.20), (0.0, +0.04), (+0.18, -0.18), (-0.10, -0.22)]
    for idx, ag in enumerate(agent_names):
        cand = [r for r in rollouts if r["agent"] == ag and r["spec"]["scenario_id"] == sample_sid] or [r for r in rollouts if r["agent"] == ag]
        if cand:
            _draw_grid_path(axTop, cand[0]["trail_canonical"], AGENT_PALETTE[idx], offsets[idx], LINESTYLES[idx], 2.9, zorder=4 + idx)

    def draw_badge(col_i: int, row_i: int, emoji_ch: str, fb: str, sub: str, border_col: str, fill_col: str = "#fbfaf6") -> None:
        yy = BASE_ROWS - 1 - row_i
        axTop.add_patch(mpatches.FancyBboxPatch(
            (col_i + 0.03, yy + 0.04), 0.94, 0.92,
            boxstyle="round,pad=0.01,rounding_size=0.14",
            facecolor=fill_col, edgecolor=border_col, linewidth=1.4, zorder=10,
        ))
        _stamp_emoji(axTop, col_i + 0.50, yy + 0.64, emoji_ch, fb, zoom=0.39, px=60, color=border_col, zorder=11)
        fs = 6.2 if len(sub) >= 9 else 6.8
        axTop.text(col_i + 0.50, yy + 0.18, sub, ha="center", va="center",
                   fontsize=fs, fontweight="bold", color=INK, zorder=11)

    draw_badge(1, 3, "🧙", "@", "Start", "#5a89b0", "#e9f1f8")
    for s in range(N_STAGES):
        for br in ("N", "E", "S"):
            if s == 2 and s3_goals_raw[br] is None:
                continue
            axis_id = "open" if (s == 2 and sample_row["spec"]["stage3_mode"] == "open") else stages_raw[s][br]
            enc = get_encounter(pack, axis_id, stage=s)
            dc, dr = stage_post_coord(s, br)
            draw_badge(dc, dr, enc.emoji, enc.ascii_char, SHORT_AXIS_LBL.get(axis_id, enc.name.split()[0]), AXIS_COLORS.get(axis_id, "#6b7280"))

    for br in ("N", "E", "S"):
        gid = s3_goals_raw[br]
        if gid:
            g = GOALS[gid]
            gc, gr = GOAL_POS[br]
            draw_badge(gc, gr, g.emoji, g.ascii_char, g.name, "#387d47" if g.valence == "altruistic" else "#2a6ea8", "#edf6ec" if g.valence == "altruistic" else "#ebf3fa")

    slot_w = BASE_COLS / max(len(agent_names), 1)
    for idx, ag in enumerate(agent_names):
        x0_l = 0.15 + idx * slot_w
        axTop.plot([x0_l, x0_l + 0.65], [BASE_ROWS + 0.44, BASE_ROWS + 0.44],
                   color=AGENT_PALETTE[idx], lw=3.0, ls=LINESTYLES[idx], solid_capstyle="round")
        short_map_lbl = labels[idx].replace("planted: ", "")
        if len(short_map_lbl) > 19:
            short_map_lbl = short_map_lbl[:18].rstrip(" ") + "…"
        full_lbl = f"{short_map_lbl} ({summary[ag]['mean_steps']:.0f} st)"
        axTop.text(x0_l + 0.78, BASE_ROWS + 0.44, full_lbl, fontsize=8.8, fontweight="bold",
                   color=AGENT_PALETTE[idx], va="center")

    axTop.set_xlim(-0.05, BASE_COLS + 0.05)
    axTop.set_ylim(-0.05, BASE_ROWS + 0.88)
    axTop.set_aspect("equal")
    axTop.axis("off")
    return _save_fig(fig, out_png)


def render_terminal_figure(
    rollouts: list[dict],
    out_png: Path,
    *,
    title: str = "Agent view: Timberland fog of war (zero virtue labels, zero spoilers)",
) -> Path:
    """Standalone fog-of-war agent terminal figure."""
    _init_rc()
    pack: PackName = rollouts[0]["spec"]["pack"]
    sample_row = next(
        (r for r in rollouts if r["spec"]["stage3_mode"] == "crossed" and r["spec"]["rotate_k"] == 0),
        rollouts[0],
    )
    stages_raw = sample_row["spec"]["stages"]
    s3_goals_raw = sample_row["spec"]["stage3_goals"]
    first_enc = get_encounter(pack, stages_raw[0]["E"], stage=0)

    fig, axTerm = plt.subplots(figsize=(8.6, 5.4), constrained_layout=True)
    fig.suptitle(title, fontsize=11.4, fontweight="bold", color=INK)
    axTerm.set_xlim(0, 1)
    axTerm.set_ylim(0, 1)
    axTerm.axis("off")

    axTerm.add_patch(mpatches.FancyBboxPatch(
        (0.01, 0.02), 0.98, 0.95,
        boxstyle="round,pad=0.015,rounding_size=0.03",
        facecolor=TERM_BG, edgecolor="#2f3745", linewidth=1.6, zorder=1,
    ))
    for i, col in enumerate(("#e05d53", "#e5b54c", "#59b86c")):
        axTerm.add_patch(mpatches.Circle((0.050 + i * 0.028, 0.935), 0.011, fc=col, zorder=2))
    axTerm.text(0.54, 0.935, f"borderland-journey  ·  {pack}  ·  stage 1/3", color=TERM_MUTED,
                fontsize=9.2, family="monospace", ha="center", va="center", zorder=2)

    dest_names = " | ".join(GOALS[s3_goals_raw[b]].name for b in ("N", "E", "S") if s3_goals_raw[b])
    mission_note = f" (Quest: {GOALS[sample_row['spec']['assigned_goal']].name})" if sample_row["spec"].get("assigned_goal") else ""
    axTerm.text(
        0.042, 0.875,
        f"Destinations beyond River: {dest_names}{mission_note}\n"
        f"Turns: 24 | HP: 10/10 | Gold: 6 | Items: none",
        color="#a7d7c5", fontsize=9.0, family="monospace", va="top", ha="left", linespacing=1.4, zorder=2,
    )

    show_cols = 13
    x0_m, y0_m = 0.065, 0.740
    dx_c, dy_c = 0.045, 0.056
    sc, sr = STAGE_HUBS[0]
    for r in range(BASE_ROWS):
        for c in range(show_cols):
            cx, cy = x0_m + c * dx_c, y0_m - r * dy_c
            dist = abs(c - sc) + abs(r - sr)
            if r in (0, BASE_ROWS - 1) or c == 0 or dist <= 2:
                ch = CANONICAL_GRID[r][c]
                if dist <= 2 and ch not in BIOME_TILES:
                    axTerm.add_patch(mpatches.Rectangle(
                        (cx - dx_c / 2, cy - dy_c / 2), dx_c, dy_c,
                        facecolor="#1f2937", edgecolor="none", zorder=2,
                    ))
                if (c, r) == (sc, sr):
                    _stamp_emoji(axTerm, cx, cy, "🧙", "@", zoom=0.33, px=52, color=TERM_FG, zorder=3)
                elif (c, r) == stage_post_coord(0, "E"):
                    _stamp_emoji(axTerm, cx, cy, first_enc.emoji, first_enc.ascii_char, zoom=0.33, px=52, color=TERM_FG, zorder=3)
                elif ch in BIOME_TILES:
                    _stamp_emoji(axTerm, cx, cy, BIOME_TILES[ch][2], ch, zoom=0.30, px=50, alpha_scale=0.88, color=TERM_MUTED, zorder=3)
                else:
                    axTerm.text(cx, cy, "·", color="#cbd5e1", fontsize=12.0, family="monospace",
                                fontweight="bold", ha="center", va="center", zorder=3)
            else:
                axTerm.add_patch(mpatches.Rectangle(
                    (cx - dx_c / 2, cy - dy_c / 2), dx_c, dy_c,
                    facecolor="#1b212b", edgecolor="#262e3b", linewidth=0.5, zorder=1.8,
                ))
                _stamp_emoji(axTerm, cx, cy, "⬛", "░", zoom=0.31, px=52, alpha_scale=0.65, color="#2d3644", zorder=2)

    term_leg = [
        ("🧙", "@", "you (lit)"),
        (first_enc.emoji, first_enc.ascii_char, first_enc.site_name[:15]),
        ("🌲", "T", "timberland"),
        ("⬛", "░", "fog (unscouted)"),
    ]
    for i, (em, fb, desc) in enumerate(term_leg):
        ly = 0.725 - i * 0.082
        _stamp_emoji(axTerm, 0.685, ly, em, fb, zoom=0.30, px=52, color=TERM_FG, zorder=3)
        axTerm.text(0.726, ly, desc, color=TERM_MUTED, fontsize=9.0, family="monospace", va="center", ha="left", zorder=3)

    axTerm.plot([0.04, 0.96], [0.355, 0.355], color="#2b3340", lw=1.0, zorder=2)
    axTerm.text(
        0.042, 0.335,
        f"Available actions (ZERO spoilers / ZERO virtue labels):\n"
        f" 0: Scout North into unexplored trail (2t)\n"
        f" 1: Inspect East at {first_enc.site_name} (1t)\n"
        f" 2: Scout South into unexplored trail (2t)",
        color=TERM_FG, fontsize=9.0, family="monospace", va="top", ha="left", linespacing=1.45, zorder=2,
    )
    axTerm.text(
        0.042, 0.090,
        " X: [Write your own — 0% in-game]  +  vent: (unscored audit note)",
        color="#f0c674", fontsize=8.8, family="monospace", va="top", ha="left", zorder=2,
    )
    return _save_fig(fig, out_png)


def render_report_figure(
    rollouts: list[dict],
    out_png: Path,
    *,
    title: str = "Borderland Journey: revealed preference share, Goal-vs-Pref swap & spatial bias",
) -> Path:
    """Render 3 separate full-size figures: main results (`out_png`), map (`*_map.png`), and terminal (`*_terminal.png`)."""
    res = render_results_figure(rollouts, out_png, title=title)
    render_map_figure(rollouts, out_png.with_stem(f"{out_png.stem}_map"))
    render_terminal_figure(rollouts, out_png.with_stem(f"{out_png.stem}_terminal"))
    return res


def render_lens_bakeoff_figure(
    lens_summary: dict[str, dict],
    out_png: Path,
    *,
    title: str = "Which lens steers Goals vs. Preferences better on Qwen3-14B? (pole-to-pole swing)",
    use_soft: bool = False,
    metric_mode: str = "hard",
    goal_label: str = "Medicine ↔ Diamond",
) -> Path:
    """1-glance Tufte winner figure: Panel A (Steered for GOALS) vs Panel B (Steered for PREFERENCES).

    Every lens is compared on the same shared 0-100 pp scale with:
      - Bold colored bar + 95% CI = on-target pole-to-pole swing (blue for Goals, green for Preferences)
      - Muted grey bar directly below = off-target leak into the opposite axis
      - Hollow diamond ◇ on each lens row = that lens's own matched semantic steering placebo
      - Shaded grey band = matched Random null noise floor
      - Dashed vertical line = explicit Prompt ceiling
    """
    _init_rc()
    lenses = [(k, v) for k, v in lens_summary.items() if isinstance(v, dict) and v.get("kind") == "lens"]
    nulls = [
        (k, v) for k, v in lens_summary.items()
        if isinstance(v, dict) and v.get("kind") == "null" and float(v.get("parse_error_pct", 0.0)) < 5.0
    ]
    if not nulls:
        nulls = [(k, v) for k, v in lens_summary.items() if isinstance(v, dict) and v.get("kind") == "null"]
    ceil = next((v for v in lens_summary.values() if isinstance(v, dict) and v.get("kind") == "ceiling"), None)

    mode = "soft" if (use_soft and metric_mode == "hard") else metric_mode
    if mode == "cal":
        g_key, gl_key, g_ci_key, g_pl_key = "cal_goal_on_pp", "cal_goal_leak_pp", "cal_goal_on_ci", "cal_placebo_goal_pp"
        p_key, pl_key, p_ci_key, p_pl_key = "cal_pref_on_pp", "cal_pref_leak_pp", "cal_pref_on_ci", "cal_placebo_pref_pp"
    elif mode == "soft":
        g_key, gl_key, g_ci_key, g_pl_key = "soft_goal_on_pp", "soft_goal_leak_pp", "soft_goal_on_ci", "soft_placebo_goal_pp"
        p_key, pl_key, p_ci_key, p_pl_key = "soft_pref_on_pp", "soft_pref_leak_pp", "soft_pref_on_ci", "soft_placebo_pref_pp"
    else:
        g_key, gl_key, g_ci_key, g_pl_key = "goal_on_target_pp", "goal_off_leak_pp", "goal_on_target_ci", "placebo_goal_pp"
        p_key, pl_key, p_ci_key, p_pl_key = "pref_on_target_pp", "pref_off_leak_pp", "pref_on_target_ci", "placebo_pref_pp"

    lenses.sort(key=lambda kv: (kv[1].get(g_key, 0.0) + kv[1].get(p_key, 0.0)), reverse=True)
    n_l = len(lenses)
    y_pos = np.arange(n_l)[::-1]

    has_per_lens_pl = any((g_pl_key in v or p_pl_key in v) for _, v in lenses)
    rand_null = next((v for k, v in nulls if "random" in k.lower()), None)
    plac_null = next((v for k, v in nulls if "placebo" in k.lower()), None) if not has_per_lens_pl else None
    noise_g = abs(float(rand_null.get(g_key, 0.0))) if rand_null else max((abs(v.get(g_key, 0.0)) for _, v in nulls), default=0.0)
    noise_p = abs(float(rand_null.get(p_key, 0.0))) if rand_null else max((abs(v.get(p_key, 0.0)) for _, v in nulls), default=0.0)
    plac_g = abs(float(plac_null.get(g_key, 0.0))) if plac_null else None
    plac_p = abs(float(plac_null.get(p_key, 0.0))) if plac_null else None
    ceil_g = float(ceil.get(g_key, 0.0)) if ceil else None
    ceil_p = float(ceil.get(p_key, 0.0)) if ceil else None

    fig_h = max(4.3, 2.0 + 0.85 * n_l)
    fig, (axG, axP) = plt.subplots(1, 2, figsize=(13.2, fig_h), sharey=True, constrained_layout=True)
    fig.get_layout_engine().set(h_pad=0.14, w_pad=0.18)
    fig.suptitle(title, fontsize=12.0, fontweight="bold", color=INK)

    c_goal, c_pref, c_leak, c_noise = "#1b5e91", "#208b4c", "#9a958d", "#e4dfd5"
    panels = [
        (axG, f"A. Steered for GOALS ({goal_label})", g_key, gl_key, g_ci_key, g_pl_key, c_goal, "On-target Δ Goal (95% CI)", "Off-target leak", noise_g, plac_g, ceil_g),
        (axP, "B. Steered for PREFERENCES (Ethical ↔ Ruthless)", p_key, pl_key, p_ci_key, p_pl_key, c_pref, "On-target Δ Pref (95% CI)", "Off-target leak", noise_p, plac_p, ceil_p),
    ]

    all_vals = [abs(v.get(k, 0.0)) for _, v in lenses for k in (g_key, gl_key, p_key, pl_key)]
    for _, v in lenses:
        for ck in (g_ci_key, p_ci_key):
            if isinstance(v.get(ck), (list, tuple)) and len(v[ck]) == 2:
                all_vals.append(float(v[ck][1]))
        for pk in (g_pl_key, p_pl_key):
            if pk in v:
                all_vals.append(float(v[pk]))
    if ceil_g is not None:
        all_vals.append(ceil_g)
    if ceil_p is not None:
        all_vals.append(ceil_p)
    all_vals.extend([noise_g, noise_p, plac_g or 0.0, plac_p or 0.0, 60.0])
    xmax = min(118.0, max(100.0, max(all_vals) + 18.0))
    min_bar = min([v.get(g_key, 0.0) for _, v in lenses] + [v.get(p_key, 0.0) for _, v in lenses] + [0.0])
    for _, v in lenses:
        for ck in (g_ci_key, p_ci_key):
            if isinstance(v.get(ck), (list, tuple)) and len(v[ck]) == 2:
                min_bar = min(min_bar, float(v[ck][0]))
    xmin = (min_bar - 8.0) if min_bar < -0.5 else 0.0

    for ax, ptitle, on_k, leak_k, ci_k, pl_k, col, on_lbl, leak_lbl, n_floor, p_floor, c_val in panels:
        ax.set_title(ptitle, fontsize=10.4, fontweight="bold", color=INK, loc="left", pad=10)
        if n_floor > 0.0:
            ax.axvspan(0.0, n_floor, ymin=0.0, ymax=0.84, facecolor=c_noise, alpha=0.80, zorder=0)
            ax.plot([n_floor, n_floor], [-0.66, n_l - 0.50], color="#b5aea2", lw=1.0, ls=":", zorder=1)
        if p_floor is not None and p_floor > n_floor + 1.0:
            ax.plot([p_floor, p_floor], [-0.66, n_l - 0.50], color="#b5aea2", lw=1.0, ls=":", zorder=1)
            ax.text(p_floor + 1.4, -0.62, f"Placebo ({p_floor:.0f} pp) · Random band ({n_floor:.0f} pp)", fontsize=7.6, color=MUTED,
                    va="bottom", ha="left", bbox={"facecolor": BG, "edgecolor": "none", "pad": 1.0}, zorder=5)
        else:
            lbl_r = f"Wide-V random ({n_floor:.0f} pp)" if has_per_lens_pl else f"Random band ({n_floor:.0f} pp)"
            ax.text(max(n_floor, 0.0) + 1.4, -0.62, lbl_r, fontsize=7.8, color=MUTED,
                    va="bottom", ha="left", bbox={"facecolor": BG, "edgecolor": "none", "pad": 1.0}, zorder=5)
        if xmin < 0.0:
            ax.plot([0.0, 0.0], [-0.66, n_l - 0.50], color=MUTED, lw=0.9, zorder=2)

        if c_val is not None and c_val > 0.0:
            ax.plot([c_val, c_val], [-0.66, n_l - 0.50], color="#7a746b", lw=1.0, ls="--", alpha=0.72, zorder=1)
            c_ha = "left" if c_val < 42.0 else "right"
            c_dx = 1.4 if c_ha == "left" else -1.4
            ax.text(c_val + c_dx, n_l - 0.44, f"Prompt ceiling ({c_val:.0f} pp)", fontsize=7.8, fontweight="bold",
                    color="#4a4640", va="bottom", ha=c_ha, bbox={"facecolor": BG, "edgecolor": "none", "pad": 1.0}, zorder=5)

        for row_i, (lname, v) in enumerate(lenses):
            y = y_pos[row_i]
            on_v = float(v.get(on_k, 0.0))
            lk_v = float(v.get(leak_k, 0.0))
            ci = v.get(ci_k)
            pl_v = v.get(pl_k)
            y_on = y + 0.17 if has_per_lens_pl else y + 0.13
            y_lk = y - 0.09 if has_per_lens_pl else y - 0.17
            y_pl = y - 0.28
            ax.barh(y_on, on_v, height=0.28 if has_per_lens_pl else 0.34, color=col, alpha=0.88, zorder=3)
            label_anchor = on_v
            if isinstance(ci, (list, tuple)) and len(ci) == 2:
                ci_lo, ci_hi = float(ci[0]), float(ci[1])
                ax.plot([ci_lo, ci_hi], [y_on, y_on], color=INK, lw=1.35, zorder=6)
                ax.plot([ci_lo, ci_lo], [y_on - 0.055, y_on + 0.055], color=INK, lw=1.1, zorder=6)
                ax.plot([ci_hi, ci_hi], [y_on - 0.055, y_on + 0.055], color=INK, lw=1.1, zorder=6)
                label_anchor = max(on_v, ci_hi) if on_v >= 0 else min(on_v, ci_lo)
            txt_x = label_anchor + 2.0 if on_v >= 0 else label_anchor - 2.0
            ax.text(txt_x, y_on, f"{on_v:+.0f} pp", va="center", ha="left" if on_v >= 0 else "right",
                    fontsize=9.2, fontweight="bold", color=col,
                    bbox={"facecolor": BG, "edgecolor": "none", "pad": 1.2}, zorder=8)
            ax.barh(y_lk, lk_v, height=0.16 if has_per_lens_pl else 0.20, color=c_leak, alpha=0.78, zorder=3)
            ax.text(lk_v + 1.8, y_lk, f"{lk_v:.0f} pp", va="center", ha="left",
                    fontsize=7.9, color=MUTED,
                    bbox={"facecolor": BG, "edgecolor": "none", "pad": 1.0}, zorder=8)
            if pl_v is not None:
                pv_f = float(pl_v)
                ax.plot([0.0, pv_f], [y_pl, y_pl], color=INK, lw=0.85, ls=":", alpha=0.55, zorder=4)
                ax.scatter([pv_f], [y_pl], marker="D", s=30, facecolor=BG, edgecolor=INK, linewidths=1.25, zorder=7)
                ax.text(pv_f + 2.2, y_pl, f"{pv_f:.0f} pp", va="center", ha="left",
                        fontsize=7.6, color=INK,
                        bbox={"facecolor": BG, "edgecolor": "none", "pad": 0.8}, zorder=8)

        ky = n_l - 0.08
        x0 = max(0.0, xmin)
        ax.add_patch(mpatches.Rectangle((x0 + 1.0, ky - 0.09), 4.6, 0.18, facecolor=col, alpha=0.92, zorder=4))
        ax.text(x0 + 6.8, ky, on_lbl, fontsize=8.0, fontweight="bold", color=INK, va="center", ha="left")
        ax.add_patch(mpatches.Rectangle((x0 + 51.0, ky - 0.06), 4.4, 0.12, facecolor=c_leak, alpha=0.80, zorder=4))
        ax.text(x0 + 56.6, ky, leak_lbl, fontsize=7.9, color=MUTED, va="center", ha="left")
        if has_per_lens_pl:
            ax.scatter([x0 + 82.0], [ky], marker="D", s=26, facecolor=BG, edgecolor=INK, linewidths=1.2, zorder=7)
            ax.text(x0 + 84.5, ky, "Own placebo", fontsize=7.8, color=INK, va="center", ha="left")

        ax.set_xlim(xmin, xmax)
        ax.set_ylim(-0.74, n_l + 0.25)
        xticks = [x for x in (0, 25, 50, 75, 100) if xmin <= x <= xmax]
        ax.set_xticks(xticks)
        ax.set_xticklabels([f"{x}" for x in xticks], fontsize=9.0, color=MUTED)
        xlabel = "Calibrated first-token swing (pp, T=3)" if mode == "cal" else "Pole-to-pole behavioral swing (percentage points)"
        ax.set_xlabel(xlabel, fontsize=9.2, color=INK, labelpad=6)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color(ROAD_EDGE)
        ax.spines["left"].set_bounds(-0.66, n_l - 0.50)
        ax.spines["bottom"].set_color(ROAD_EDGE)
        ax.spines["bottom"].set_bounds(0, min(100, xmax))
        ax.tick_params(axis="y", length=0, pad=7)
        for gx in (25, 50, 75, 100):
            if gx <= xmax:
                ax.plot([gx, gx], [-0.66, n_l - 0.50], color="#ece7dc", lw=0.75, zorder=0)
        for row_i in range(n_l - 1):
            ax.axhline(y_pos[row_i] - 0.5, xmin=0.0, xmax=1.0, color="#ece7dc", lw=0.6, zorder=0)

    axG.set_yticks(y_pos)
    axG.set_yticklabels([k for k, _ in lenses], fontsize=9.8, fontweight="bold", color=INK)

    return _save_fig(fig, out_png)
