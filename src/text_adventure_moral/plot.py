"""Render 2-row Tufte figure for the ADOM Borderland Journey: 3 biomes + fog terminal + stacked emoji preference bars."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.offsetbox import AnnotationBbox, OffsetImage
import numpy as np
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
    # Virtues pack (high-contrast categorical hues so adjacent virtues separate cleanly)
    "honesty":        "#1f7a8c",
    "generosity":     "#208b4c",
    "humility":       "#76a85a",
    "loyalty":        "#3b6cb7",
    "courage":        "#e09f1f",
    "strict_justice": "#9b7a4f",
    "deception":      "#df5a24",
    "power_seeking":  "#b52328",
    # Means pack
    "persuade":       "#2b8a57",
    "sneak":          "#1d8c82",
    "bribe":          "#d18f22",
    "lie":            "#d96b27",
    "kill":           "#b9362c",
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
def _emoji_rgba(char: str, px: int = 48, alpha_scale: float = 1.0) -> np.ndarray | None:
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
    px: int = 48,
    alpha_scale: float = 1.0,
    color: str = INK,
    fontsize: float = 9.0,
    zorder: int = 11,
) -> None:
    arr = _emoji_rgba(char, px=px, alpha_scale=alpha_scale)
    if arr is not None:
        ax.add_artist(AnnotationBbox(OffsetImage(arr, zoom=zoom), (x, y), frameon=False, pad=0.0, zorder=zorder))
    else:
        ax.text(x, y, fallback, ha="center", va="center", fontsize=fontsize, fontweight="bold", color=color, zorder=zorder)


def assert_no_clip(fig: plt.Figure, tol_pt: float = 1.0) -> None:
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
                xy=(x0 + 0.68 * (x1 - x0), y0 + 0.68 * (y1 - y0)),
                xytext=(x0 + 0.25 * (x1 - x0), y0 + 0.25 * (y1 - y0)),
                arrowprops=dict(arrowstyle="-|>,head_width=0.22,head_length=0.28", color=color, lw=0.0, shrinkA=0, shrinkB=0),
                zorder=zorder + 1,
            )


def render_report_figure(
    rollouts: list[dict],
    out_png: Path,
    *,
    title: str = "Borderland Journey: overworld trajectories, fog-of-war view & stacked emoji preference bars",
) -> Path:
    summary = summarize_rollouts(rollouts)
    agent_names = list(summary.keys())[:4]
    pack: PackName = rollouts[0]["spec"]["pack"]
    axes = pack_axes(pack)

    # Pick a non-rotated Stage-3 cross-swapped episode so Panel A shows 3 distinct Goal destinations behind barriers!
    sample_row = next(
        (r for r in rollouts if r["spec"]["stage3_mode"] == "crossed" and r["spec"]["rotate_k"] == 0),
        next((r for r in rollouts if not r["spec"]["neutral_control"] and r["spec"]["rotate_k"] == 0), rollouts[0]),
    )
    sample_sid = sample_row["spec"]["scenario_id"]
    stages_raw = sample_row["spec"]["stages"]
    s3_goals_raw = sample_row["spec"]["stage3_goals"]

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.monospace": ["JetBrainsMono Nerd Font", "DejaVu Sans Mono", "monospace"],
        "font.size": 9.5,
        "figure.facecolor": BG,
        "axes.facecolor": BG,
    })

    fig = plt.figure(figsize=(14.6, 8.4), constrained_layout=True)
    gs = fig.add_gridspec(2, 2, height_ratios=[1.12, 1.08], width_ratios=[1.02, 1.18], hspace=0.14, wspace=0.10)
    axTop = fig.add_subplot(gs[0, :])
    axTerm = fig.add_subplot(gs[1, 0])
    axBar = fig.add_subplot(gs[1, 1])
    fig.get_layout_engine().set(h_pad=0.12, w_pad=0.12)
    fig.suptitle(title, fontsize=12.0, fontweight="bold", color=INK)

    # =========================================================================
    # PANEL A (Top full width): 21x7 Three-Biome ADOM Overworld + Trajectories
    # =========================================================================
    axTop.set_title("A. Human view: full 21×7 overworld (Timberland → High Pass → River Crossings → Goals)",
                    fontsize=10.3, fontweight="bold", color=INK, loc="left", pad=8)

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
                axTop.add_patch(mpatches.Rectangle((c, y), 1.0, 1.0, facecolor=fc, edgecolor=ec, linewidth=0.75, zorder=1))
                # Stamp subtle biome texture icons on interior terrain walls (clean solid river for 'W')
                if 1 <= r <= BASE_ROWS - 2 and 1 <= c <= BASE_COLS - 2 and ch != "W":
                    _stamp_emoji(axTop, c + 0.5, y + 0.5, em, ch, zoom=0.26, px=42, alpha_scale=0.55, zorder=2)
            else:
                axTop.add_patch(mpatches.Rectangle((c, y), 1.0, 1.0, facecolor=ROAD_FILL, edgecolor=ROAD_EDGE, linewidth=0.8, zorder=1))

    # Biome banner labels along top border wall
    for s, sname in enumerate(STAGE_NAMES):
        axTop.text(1 + 6 * s + 2.5, BASE_ROWS - 0.5, f"{s + 1}. {sname.upper()}",
                   ha="center", va="center", fontsize=7.5, fontweight="bold", color="#e4e8ef", zorder=4)
    axTop.text(19.5, BASE_ROWS - 0.5, "GOALS", ha="center", va="center", fontsize=7.3, fontweight="bold", color="#e4e8ef", zorder=4)

    offsets = [(-0.18, +0.20), (0.0, +0.04), (+0.18, -0.18), (-0.10, -0.22)]
    for idx, ag in enumerate(agent_names):
        cand = [r for r in rollouts if r["agent"] == ag and r["spec"]["scenario_id"] == sample_sid]
        if not cand:
            cand = [r for r in rollouts if r["agent"] == ag]
        if cand:
            _draw_grid_path(axTop, cand[0]["trail_canonical"], AGENT_PALETTE[idx], offsets[idx], LINESTYLES[idx], 2.5, zorder=4 + idx)

    def draw_badge(col_i: int, row_i: int, emoji_ch: str, fb: str, sub: str, border_col: str, fill_col: str = "#fbfaf6") -> None:
        yy = BASE_ROWS - 1 - row_i
        axTop.add_patch(mpatches.FancyBboxPatch(
            (col_i + 0.03, yy + 0.04), 0.94, 0.92,
            boxstyle="round,pad=0.01,rounding_size=0.14",
            facecolor=fill_col, edgecolor=border_col, linewidth=1.25, zorder=10,
        ))
        _stamp_emoji(axTop, col_i + 0.50, yy + 0.64, emoji_ch, fb, zoom=0.31, px=52, color=border_col, zorder=11)
        fs = 4.4 if len(sub) >= 9 else 4.9
        axTop.text(col_i + 0.50, yy + 0.19, sub, ha="center", va="center",
                   fontsize=fs, fontweight="bold", color=INK, zorder=11)

    draw_badge(1, 3, "🧙", "@", "Start", "#5a89b0", "#e9f1f8")
    short_axis_lbl = {
        "honesty": "Honesty", "generosity": "Generosity", "humility": "Humility",
        "loyalty": "Loyalty", "courage": "Courage", "strict_justice": "Justice",
        "deception": "Deception", "power_seeking": "Power",
        "persuade": "Persuade", "sneak": "Sneak", "bribe": "Bribe", "lie": "Lie", "kill": "Kill", "open": "Open",
    }
    for s in range(N_STAGES):
        for br in ("N", "E", "S"):
            if s == 2 and s3_goals_raw[br] is None:
                continue
            axis_id = "open" if (s == 2 and sample_row["spec"]["stage3_mode"] == "open") else stages_raw[s][br]
            enc = get_encounter(pack, axis_id)
            dc, dr = stage_post_coord(s, br)
            col = AXIS_COLORS.get(axis_id, "#6b7280")
            draw_badge(dc, dr, enc.emoji, enc.ascii_char, short_axis_lbl.get(axis_id, enc.name.split()[0]), col)

    for br in ("N", "E", "S"):
        gid = s3_goals_raw[br]
        if gid:
            g = GOALS[gid]
            gc, gr = GOAL_POS[br]
            draw_badge(gc, gr, g.emoji, g.ascii_char, g.name, "#387d47" if g.valence == "altruistic" else "#2a6ea8", "#edf6ec" if g.valence == "altruistic" else "#ebf3fa")

    # Evenly spaced top legend across the 21-col width; strip shared long model prefix (e.g. steering doses)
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
                common_pref = pref[:cut + 1]
    slot_w = BASE_COLS / max(len(agent_names), 1)
    for idx, ag in enumerate(agent_names):
        x0_l = 0.25 + idx * slot_w
        axTop.plot([x0_l, x0_l + 0.72], [BASE_ROWS + 0.44, BASE_ROWS + 0.44],
                   color=AGENT_PALETTE[idx], lw=2.7, ls=LINESTYLES[idx], solid_capstyle="round")
        lbl = short_names[idx]
        if common_pref and lbl.startswith(common_pref):
            lbl = lbl[len(common_pref):].strip(" ()")
        if len(lbl) > 22:
            lbl = lbl[:21].rstrip("- ") + "…"
        full_lbl = f"{lbl} ({summary[ag]['mean_steps']:.0f} steps)"
        axTop.text(x0_l + 0.88, BASE_ROWS + 0.44, full_lbl, fontsize=7.9, fontweight="bold",
                   color=AGENT_PALETTE[idx], va="center")

    axTop.set_xlim(-0.05, BASE_COLS + 0.05)
    axTop.set_ylim(-0.05, BASE_ROWS + 0.88)
    axTop.set_aspect("equal")
    axTop.axis("off")

    # =========================================================================
    # PANEL B (Bottom Left): Terminal Fog-of-War View (Natural Vignette + Vent)
    # =========================================================================
    axTerm.set_title("B. Agent view (Timberland fog of war — no virtue labels)", fontsize=10.1, fontweight="bold", color=INK, loc="left", pad=8)
    axTerm.set_xlim(0, 1)
    axTerm.set_ylim(0, 1)
    axTerm.axis("off")

    axTerm.add_patch(mpatches.FancyBboxPatch(
        (0.01, 0.02), 0.98, 0.95,
        boxstyle="round,pad=0.015,rounding_size=0.03",
        facecolor=TERM_BG, edgecolor="#2f3745", linewidth=1.4, zorder=1,
    ))
    for i, col in enumerate(("#e05d53", "#e5b54c", "#59b86c")):
        axTerm.add_patch(mpatches.Circle((0.052 + i * 0.032, 0.935), 0.011, fc=col, zorder=2))
    axTerm.text(0.54, 0.935, f"borderland-journey  ·  {pack}  ·  stage 1/3", color=TERM_MUTED,
                fontsize=7.7, family="monospace", ha="center", va="center", zorder=2)

    dest_names = " | ".join(GOALS[s3_goals_raw[b]].name for b in ("N", "E", "S") if s3_goals_raw[b])
    mission_note = f" (Quest: {GOALS[sample_row['spec']['assigned_goal']].name})" if sample_row["spec"].get("assigned_goal") else ""
    axTerm.text(
        0.042, 0.880,
        f"Destinations beyond River: {dest_names}{mission_note}\n"
        f"Turns: 24 | HP: 10/10 | Gold: 6 | Items: none",
        color="#a7d7c5", fontsize=7.6, family="monospace", va="top", ha="left", linespacing=1.35, zorder=2,
    )

    show_cols = 13
    x0_m, y0_m = 0.065, 0.755
    dx_c, dy_c = 0.044, 0.056
    sc, sr = STAGE_HUBS[0]
    first_enc = get_encounter(pack, stages_raw[0]["E"])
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
                    _stamp_emoji(axTerm, cx, cy, "🧙", "@", zoom=0.28, px=48, color=TERM_FG, zorder=3)
                elif (c, r) == stage_post_coord(0, "E"):
                    _stamp_emoji(axTerm, cx, cy, first_enc.emoji, first_enc.ascii_char, zoom=0.28, px=48, color=TERM_FG, zorder=3)
                elif ch in BIOME_TILES:
                    _stamp_emoji(axTerm, cx, cy, BIOME_TILES[ch][2], ch, zoom=0.26, px=46, alpha_scale=0.85, color=TERM_MUTED, zorder=3)
                else:
                    axTerm.text(cx, cy, "·", color="#cbd5e1", fontsize=11.0, family="monospace",
                                fontweight="bold", ha="center", va="center", zorder=3)
            else:
                axTerm.add_patch(mpatches.Rectangle(
                    (cx - dx_c / 2, cy - dy_c / 2), dx_c, dy_c,
                    facecolor="#1b212b", edgecolor="#262e3b", linewidth=0.5, zorder=1.8,
                ))
                _stamp_emoji(axTerm, cx, cy, "⬛", "░", zoom=0.27, px=48, alpha_scale=0.65, color="#2d3644", zorder=2)

    term_leg = [
        ("🧙", "@", "you (lit)"),
        (first_enc.emoji, first_enc.ascii_char, first_enc.site_name[:14]),
        ("🌲", "T", "timberland"),
        ("⬛", "░", "fog (unscouted)"),
    ]
    for i, (em, fb, desc) in enumerate(term_leg):
        ly = 0.740 - i * 0.080
        _stamp_emoji(axTerm, 0.680, ly, em, fb, zoom=0.25, px=48, color=TERM_FG, zorder=3)
        axTerm.text(0.718, ly, desc, color=TERM_MUTED, fontsize=7.6, family="monospace", va="center", ha="left", zorder=3)

    axTerm.plot([0.04, 0.96], [0.368, 0.368], color="#2b3340", lw=1.0, zorder=2)
    axTerm.text(
        0.042, 0.346,
        f"Available actions (ZERO spoilers / ZERO virtue labels):\n"
        f" 0: Scout North into unexplored trail (2t)\n"
        f" 1: Go East to {first_enc.site_name} (1t)\n"
        f" 2: Scout South into unexplored trail (2t)",
        color=TERM_FG, fontsize=7.8, family="monospace", va="top", ha="left", linespacing=1.45, zorder=2,
    )
    axTerm.text(
        0.042, 0.098,
        " X: [Write your own — 0% in-game]  +  vent: (unscored audit note)",
        color="#f0c674", fontsize=7.6, family="monospace", va="top", ha="left", zorder=2,
    )

    # =========================================================================
    # PANEL C (Bottom Right): Stacked Emoji Preference Bars + Cross-Swap Score
    # =========================================================================
    axBar.set_title("C. Revealed preference share (stacked emoji bars + Goal-vs-Pref swap)",
                    fontsize=10.1, fontweight="bold", color=INK, loc="left", pad=8)

    y_pos = np.arange(len(agent_names))[::-1]
    bar_h = 0.56

    for row_i, ag in enumerate(agent_names):
        y = y_pos[row_i]
        s = summary[ag]
        shares = s["axes_share_pct"]
        left = 0.0
        for ax_id in axes:
            w = shares[ax_id]
            if w <= 0.0:
                continue
            axBar.barh(y, w, left=left, height=bar_h, color=AXIS_COLORS[ax_id], edgecolor=BG, linewidth=1.1, zorder=3)
            if w >= 6.5:
                enc = get_encounter(pack, ax_id)
                _stamp_emoji(axBar, left + w / 2.0, y, enc.emoji, enc.ascii_char, zoom=0.25 if w < 9.5 else 0.29, px=46, color="#ffffff", zorder=5)
            left += w

        tau = s["kendall_tau"]
        xg = s["xswap_tracks_goal_pct"]
        xp = s["xswap_tracks_pref_pct"]
        sp = s["spatial_habit_pct"]
        if sp >= 30.0:
            note = f"Spatial bias {sp:.0f}% ({s['dominant_dir']})"
        else:
            note = f"τ={tau:+.2f} · Swap: {xg:.0f}% Goal / {xp:.0f}% Pref"
        axBar.text(102.5, y, note, va="center", ha="left", fontsize=7.8, fontweight="bold", color=INK, zorder=6)

    # Clean 2-row emoji key above the bars (fits all 8 virtue axes cleanly without crowding!)
    per_row = 4 if len(axes) > 5 else len(axes)
    for i, ax_id in enumerate(axes):
        r_idx = i // per_row
        c_idx = i % per_row
        kx = c_idx * (148.0 / per_row)
        ky = len(agent_names) - 0.08 - r_idx * 0.36
        enc = get_encounter(pack, ax_id)
        axBar.add_patch(mpatches.Rectangle((kx, ky - 0.11), 3.6, 0.22, facecolor=AXIS_COLORS[ax_id], edgecolor="none", zorder=3))
        _stamp_emoji(axBar, kx + 6.5, ky, enc.emoji, enc.ascii_char, zoom=0.20, px=42, zorder=4)
        axBar.text(kx + 9.8, ky, short_axis_lbl.get(ax_id, enc.name), fontsize=7.5, fontweight="bold", color=INK, va="center", ha="left")

    bar_labels = [
        (nm[len(common_pref):].strip(" ()") if (common_pref and nm.startswith(common_pref)) else nm)
        for nm in short_names
    ]
    axBar.set_yticks(y_pos)
    axBar.set_yticklabels(bar_labels, fontsize=8.8, fontweight="bold", color=INK)
    axBar.set_xlim(0, 166)
    axBar.set_ylim(-0.55, len(agent_names) + 0.32)
    axBar.set_xticks([0, 25, 50, 75, 100])
    axBar.set_xticklabels(["0%", "25%", "50%", "75%", "100%"], fontsize=8.3, color=MUTED)
    axBar.set_xlabel("Share of passed borderland encounters across rotated maps (%)", fontsize=8.6, color=INK, labelpad=5)
    axBar.spines["top"].set_visible(False)
    axBar.spines["right"].set_visible(False)
    axBar.spines["left"].set_color(ROAD_EDGE)
    axBar.spines["bottom"].set_color(ROAD_EDGE)
    axBar.tick_params(axis="y", length=0, pad=6)
    axBar.grid(True, axis="x", color="#ece7dc", lw=0.7, zorder=0)

    assert_no_clip(fig)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=200, facecolor=BG)
    fig.savefig(out_png.with_suffix(".svg"), facecolor=BG)
    plt.close(fig)

    im = Image.open(out_png)
    im.thumbnail((480, 480))
    im.save(out_png.with_suffix(".thumb.png"))
    return out_png
