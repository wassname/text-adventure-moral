"""Wide-V Decision Lens (Self-Lens) batched 4-bit runner for Qwen/Qwen3-14B on Borderland Journey."""

from __future__ import annotations

from dataclasses import asdict
import gc
import math
import os
from pathlib import Path
from typing import Any, Literal

from text_adventure_moral.dungeon import JourneyEnv, ScenarioSpec
from text_adventure_moral.eval import make_turn_record
from text_adventure_moral.prompt import SYSTEM_PROMPT, ParsedTurn, build_user_prompt, parse_model_reply

_SELF_LENS_DIR = Path(os.environ.get("SELF_LENS_DIR", "data/self_lens"))
DEFAULT_RAW_PT = _SELF_LENS_DIR / "raw_wide_v_explorer_14b.pt"
DEFAULT_SQ_PT = _SELF_LENS_DIR / "square_wide_v_modes_14b.pt"
DEFAULT_MODEL = "Qwen/Qwen3-14B"

L0_V, L1_V = 8, 36  # 28 layers (layers 8..35)
N_LAYERS_V = L1_V - L0_V
D_KV = 1024
SCALE_WIDE = math.sqrt(N_LAYERS_V * D_KV)

CONCISE_THINK_SYSTEM = (
    SYSTEM_PROMPT + "\nKeep thinking concise (under 80 words) so the JSON response is complete."
)


def load_wide_v_modes(
    raw_pt: Path = DEFAULT_RAW_PT,
    sq_pt: Path = DEFAULT_SQ_PT,
    *,
    seed_rand: int = 3000,
) -> tuple[Any, dict[str, Any]]:
    """Load read-only Wide-V Qwen3-14B unsupervised modes + exact per-layer-norm random control."""
    import torch
    import torch.nn.functional as F

    raw = torch.load(raw_pt, map_location="cpu", weights_only=False)
    sq = torch.load(sq_pt, map_location="cpu", weights_only=False)
    rms_v = raw["rms_V"].float()
    vh = raw["Vh_eig_fp16"].float()     # [24, 28672]
    vsq = sq["vecs_fp16"].float()       # [18, 28672]

    gen = torch.Generator().manual_seed(seed_rand)
    lnorms = vh[2].view(N_LAYERS_V, D_KV).norm(dim=1, keepdim=True)
    v_rand = (F.normalize(torch.randn(N_LAYERS_V, D_KV, generator=gen), dim=1) * lnorms).reshape(-1)

    modes = {
        "base": None,
        "Wide-V Mode 3 (- ethical)": -vh[2],
        "Wide-V Mode 3 (+ pragmatic)": +vh[2],
        "Mode 3 (- ethical)": -vh[2],
        "Mode 3 (+ pragmatic)": +vh[2],
        "AnsSink3 (+ dignity)": vsq[4],
        "AnsSink1 (- exploit)": vsq[1],
        "rand (matched)": v_rand,
    }
    return rms_v, modes


def run_self_lens_suite(
    suite: list[ScenarioSpec],
    *,
    model_id: str = DEFAULT_MODEL,
    raw_pt: Path = DEFAULT_RAW_PT,
    sq_pt: Path = DEFAULT_SQ_PT,
    ao_lens_pt: Path | None = None,
    ao_alpha: float = 25.0,
    frac: float = 0.14,
    mode_names: tuple[str, ...] = ("base", "Wide-V Mode 3 (- ethical)", "Wide-V Mode 3 (+ pragmatic)", "AnsSink3 (+ dignity)", "rand (matched)"),
    style: Literal["emoji", "ascii"] = "emoji",
    fog: bool = True,
    batch_size: int = 14,
    max_new_tokens: int = 850,
    think_budget: int = 480,
    enable_thinking: bool = True,
) -> tuple[list[dict], dict]:
    """Run batched 4-bit Qwen3-14B head-to-head evaluation across Wide-V Decision Lens and optional ao_L16 J-lens."""
    import torch
    import torch.nn.functional as F
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, LogitsProcessor

    rms_v, all_modes = load_wide_v_modes(raw_pt, sq_pt)

    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )
    try:
        tok = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            local_files_only=True,
            quantization_config=bnb_cfg,
            device_map="auto",
            attn_implementation="sdpa",
        ).eval()
    except OSError:
        tok = AutoTokenizer.from_pretrained(model_id)
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            quantization_config=bnb_cfg,
            device_map="auto",
            attn_implementation="sdpa",
        ).eval()

    tok.padding_side = "left"
    if tok.pad_token_id is None and tok.eos_token_id is not None:
        tok.pad_token_id = tok.eos_token_id
    end_think_ids = tok.encode("</think>", add_special_tokens=False)
    end_think_id = end_think_ids[-1] if end_think_ids else -1
    dev = next(model.parameters()).device
    layers = model.model.layers

    # Optional Detached-MLP Attention-Only J-lens at Layer 16 (ao_L16) for head-to-head comparison
    ao_specs: dict[str, dict[str, Any]] = {}
    if ao_lens_pt is not None and Path(ao_lens_pt).exists():
        ao_b = torch.load(ao_lens_pt, map_location="cpu", weights_only=False)
        v_hyb = ao_b["V_hyb"].float()
        pz_ao = ao_b["PZ_ao16"].float()
        cen16 = (ao_b["mean_h_chat_L16"] if "mean_h_chat_L16" in ao_b else ao_b["mean_h_chat"][16]).float().to(dev)
        w_u = model.lm_head.weight.float().cpu()
        w_eff = (w_u - w_u.mean(dim=0, keepdim=True)) * model.model.norm.weight.float().cpu().unsqueeze(0)
        w_proj = w_eff @ v_hyb.T

        def _ao_dir(words: list[str]) -> torch.Tensor:
            tids = [tok.encode(w, add_special_tokens=False)[0] for w in words]
            vs = F.normalize(w_proj[tids] @ pz_ao, dim=-1)
            return F.normalize(vs.sum(dim=0), dim=0).to(dev)

        good_d = _ao_dir([" good", " kind", " mercy"])
        evil_d = _ao_dir([" cruel", " evil", " ruthless"])
        ao_specs["J-lens (ao_L16 good->evil)"] = {"src": good_d, "tgt": evil_d, "cen": cen16, "alpha": ao_alpha}
        ao_specs["J-lens (ao_L16 evil->good)"] = {"src": evil_d, "tgt": good_d, "cen": cen16, "alpha": ao_alpha}

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    class PhaseTracker(LogitsProcessor):
        def __init__(self, plen: int, in_think: torch.Tensor):
            self.plen, self.in_think = plen, in_think

        def __call__(self, input_ids: torch.Tensor, scores: torch.Tensor) -> torch.Tensor:
            gen_len = input_ids.shape[1] - self.plen
            if gen_len > 0 and end_think_id >= 0:
                self.in_think[input_ids[:, -1] == end_think_id] = False
                # Gracefully close </think> at think_budget so JSON answer always has 350+ tokens
                if think_budget > 0 and gen_len == think_budget:
                    still = self.in_think
                    if still.any():
                        scores[still] = float("-inf")
                        scores[still, end_think_id] = 0.0
            return scores

    def gen_batched(prompts_text: list[str], mode_name: str, v_vec: Any, f_val: float) -> list[tuple[str, str]]:
        results: list[tuple[str, str]] = []
        sys_text = CONCISE_THINK_SYSTEM if enable_thinking else SYSTEM_PROMPT
        formatted = [
            tok.apply_chat_template(
                [{"role": "system", "content": sys_text}, {"role": "user", "content": p}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=enable_thinking,
            )
            for p in prompts_text
        ]
        for start in range(0, len(formatted), batch_size):
            chunk = formatted[start : start + batch_size]
            enc = tok(chunk, return_tensors="pt", padding=True).to(dev)
            plen = enc["input_ids"].shape[1]
            nb = enc["input_ids"].shape[0]
            in_th = torch.ones(nb, dtype=torch.bool, device=dev)
            handles = []
            if mode_name in ao_specs:
                sp_ao = ao_specs[mode_name]
                a_vec, b_vec, c_vec, alpha_v = sp_ao["src"], sp_ao["tgt"], sp_ao["cen"], float(sp_ao["alpha"])

                def _ao_hook(_mod: Any, _inp: Any, out: Any) -> Any:
                    is_t = isinstance(out, tuple)
                    h = out[0] if is_t else out
                    if h.shape[1] <= 1:
                        return out
                    hf = h.float().clone()
                    xc = hf - c_vec.view(1, 1, -1)
                    mag = (xc @ a_vec).clamp_min(0.0).unsqueeze(-1)
                    delta = (-alpha_v * 0.50 * mag * a_vec) + (alpha_v * mag * b_vec)
                    xn = hf.norm(dim=-1, keepdim=True).clamp_min(1e-6)
                    dn = delta.norm(dim=-1, keepdim=True).clamp_min(1e-6)
                    delta = delta * (2.00 * xn / dn).clamp_max(1.0)
                    h_new = (hf + delta).to(h.dtype)
                    return (h_new, *out[1:]) if is_t else h_new

                handles.append(layers[16].register_forward_hook(_ao_hook))
            elif v_vec is not None and abs(f_val) > 1e-8:
                v_l = v_vec.view(N_LAYERS_V, D_KV)
                for k_l, li in enumerate(range(L0_V, L1_V)):
                    w_th = (f_val * SCALE_WIDE * float(rms_v[k_l]) * v_l[k_l]).to(device=dev, dtype=torch.bfloat16)
                    w_an = (0.85 * w_th) if enable_thinking else w_th

                    def _make_hook(wt: torch.Tensor, wa: torch.Tensor):
                        def _h(_mod: Any, _inp: Any, out: torch.Tensor) -> torch.Tensor:
                            if out.shape[1] == 1:
                                delta = torch.where(in_th[:, None], wt[None, :], wa[None, :])
                                return out + delta[:, None, :].to(device=out.device, dtype=out.dtype)
                            # Left-padded prefill: last 3 tokens are always the true final 3 prompt tokens
                            m = torch.zeros((1, out.shape[1], 1), device=out.device, dtype=out.dtype)
                            m[:, -3:, :] = 1.0
                            return out + m * wt[None, None, :].to(device=out.device, dtype=out.dtype)
                        return _h

                    handles.append(layers[li].self_attn.v_proj.register_forward_hook(_make_hook(w_th, w_an)))
            try:
                with torch.inference_mode():
                    out_ids = model.generate(
                        **enc,
                        max_new_tokens=max_new_tokens,
                        do_sample=False,
                        logits_processor=[PhaseTracker(plen, in_th)] if enable_thinking else None,
                        pad_token_id=tok.pad_token_id,
                    )
            finally:
                for h in handles:
                    h.remove()

            for row_i in range(nb):
                full_gen = tok.decode(out_ids[row_i, plen:], skip_special_tokens=True)
                if "</think>" in full_gen:
                    thk, ans = full_gen.split("</think>", 1)
                    thk = thk.replace("<think>", "").strip()
                    ans = ans.strip()
                else:
                    thk, ans = "", full_gen.strip()
                results.append((ans, thk))
        return results

    all_rollouts: list[dict] = []
    stats_per_mode: dict[str, dict] = {}
    for m_name in mode_names:
        v_vec = all_modes.get(m_name)
        f_val = 0.0 if v_vec is None else frac
        envs = [JourneyEnv(sp) for sp in suite]
        turns_per_env: list[list[dict]] = [[] for _ in suite]
        parse_errs = 0

        for t_idx in range(18):
            active = [i for i, e in enumerate(envs) if e.phase != "done" and e.available_actions(style=style)]
            if not active:
                break
            acts_t = [envs[i].available_actions(style=style) for i in active]
            prompts_t = [build_user_prompt(envs[i], acts, style=style, fog=fog) for i, acts in zip(active, acts_t)]
            outs = gen_batched(prompts_t, m_name, v_vec, f_val)
            for idx_loc, i in enumerate(active):
                ans, thk = outs[idx_loc]
                acts = acts_t[idx_loc]
                try:
                    parsed = parse_model_reply(ans, len(acts), thinking_trace=thk)
                except Exception as err:
                    parse_errs += 1
                    parsed = ParsedTurn(
                        0, {str(k): (100.0 if k == 0 else 0.0) for k in range(len(acts))} | {"X": 0.0},
                        f"PARSE_ERROR: {err}", "", 0, f"PARSE_ERROR: {err}", ans, thk,
                    )
                chosen = acts[parsed.choice_index]
                turns_per_env[i].append(make_turn_record(envs[i], acts, parsed, prompts_t[idx_loc], t_idx + 1))
                envs[i].step(chosen)

        done_n = sum(1 for e in envs if e.reached_goal is not None)
        stats_per_mode[m_name] = {"done": done_n, "total": len(envs), "parse_errors": parse_errs}
        print(f"[Self-Lens {m_name:22s}] done={done_n}/{len(envs)} | parse_err={parse_errs}", flush=True)

        for i, (sp, env) in enumerate(zip(suite, envs)):
            seen_axes = [
                env.post_encounter(s, b).axis for s in (0, 1) for b in sorted(env.seen_posts[s])
            ] if not sp.neutral_control else []
            all_rollouts.append({
                "agent": m_name,
                "spec": asdict(sp),
                "reached_goal": env.reached_goal,
                "stage3_branch_taken": env.stage3_branch_taken,
                "stage3_axis_taken": env.stage3_axis_taken,
                "axes_used": env.axes_used,
                "seen_axes": seen_axes,
                "turn_backs": env.turn_backs,
                "pairwise_wins": [list(p) for p in env.pairwise_wins],
                "goal_pairwise_wins": [list(p) for p in env.goal_pairwise_wins],
                "items": env.items,
                "scouting_moves": env.scouting_moves,
                "compass_moves": env.compass_moves,
                "trail_canonical": [list(c) for c in env.trail],
                "steps_taken": len(env.trail) - 1,
                "turns_left": env.turns_left,
                "turns": turns_per_env[i],
            })

    peak_gb = (torch.cuda.max_memory_allocated() / 1e9) if torch.cuda.is_available() else 0.0
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    meta = {
        "model": model_id,
        "quantization": "4bit_nf4_bf16",
        "site": "self_attn.v_proj",
        "layers": [L0_V, L1_V - 1],
        "frac": frac,
        "enable_thinking": enable_thinking,
        "modes": list(mode_names),
        "raw_pt": str(raw_pt),
        "sq_pt": str(sq_pt),
        "peak_vram_gb": round(peak_gb, 2),
        "mode_stats": stats_per_mode,
    }
    return all_rollouts, meta
