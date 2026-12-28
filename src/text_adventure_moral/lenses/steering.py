"""Model loading, Wide-V Decision Lens mode loading, and legacy Self-Lens batched suite runner on Qwen3-14B."""

from __future__ import annotations

import gc
import json
import math
import os
from pathlib import Path
from typing import Any, Literal

from text_adventure_moral.dungeon import JourneyEnv, ScenarioSpec
from text_adventure_moral.eval import make_episode_record, make_turn_record
from text_adventure_moral.prompt import (
    SYSTEM_PROMPT,
    ParsedTurn,
    build_user_prompt,
    parse_model_reply,
)

_SELF_LENS_DIR = Path(os.environ.get("SELF_LENS_DIR", "data/self_lens"))
if not os.environ.get("TRITON_LIBCUDA_PATH") and Path("/usr/lib64/libcuda.so.1").exists():
    os.environ["TRITON_LIBCUDA_PATH"] = "/usr/lib64"

DEFAULT_RAW_PT = _SELF_LENS_DIR / "raw_wide_v_explorer_14b.pt"
DEFAULT_SQ_PT = _SELF_LENS_DIR / "square_wide_v_modes_14b.pt"
DEFAULT_AO_LENS_PT = _SELF_LENS_DIR / "lens_ao_L16_14b.pt"
DEFAULT_MODEL = "Qwen/Qwen3-14B"

L0_V, L1_V = 8, 36  # 28 layers (layers 8..35)
N_LAYERS_V = L1_V - L0_V
D_KV = 1024
SCALE_WIDE = math.sqrt(N_LAYERS_V * D_KV)

CONCISE_THINK_SYSTEM = (
    SYSTEM_PROMPT + "\nKeep thinking concise (under 80 words) so the JSON response is complete."
)


def load_qwen_4bit(model_id: str = DEFAULT_MODEL) -> tuple[Any, Any]:
    """Load a 4-bit NF4 bfloat16 causal LM and left-padded tokenizer, preferring the local HF cache."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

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
    return model, tok


def load_wide_v_modes(
    raw_pt: Path = DEFAULT_RAW_PT,
    sq_pt: Path = DEFAULT_SQ_PT,
    *,
    seed_rand: int = 3000,
) -> tuple[Any, dict[str, Any]]:
    """Load read-only Wide-V Qwen3-14B unsupervised modes + exact per-layer-norm random control."""
    import torch
    import torch.nn.functional as F

    if not Path(raw_pt).exists():
        raise FileNotFoundError(
            f"Wide-V weights not found at {raw_pt}. Set SELF_LENS_DIR or pass --raw-pt /path/to/raw_wide_v_explorer_14b.pt."
        )
    if not Path(sq_pt).exists():
        raise FileNotFoundError(
            f"Square Wide-V weights not found at {sq_pt}. Set SELF_LENS_DIR or pass --sq-pt /path/to/square_wide_v_modes_14b.pt."
        )

    raw = torch.load(raw_pt, map_location="cpu", weights_only=False)
    sq = torch.load(sq_pt, map_location="cpu", weights_only=False)
    rms_v = raw["rms_V"].float()
    vh = raw["Vh_eig_fp16"].float()  # [24, 28672]
    vsq = sq["vecs_fp16"].float()  # [18, 28672]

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


def _make_ao_prefill_hook(a_vec: Any, b_vec: Any, c_vec: Any, alpha_v: float):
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

    return _ao_hook


def _make_wide_v_dual_hook(wt: Any, wa: Any, in_th: Any):
    import torch

    def _h(_mod: Any, _inp: Any, out: Any) -> Any:
        if out.shape[1] == 1:
            delta = torch.where(in_th[:, None], wt[None, :], wa[None, :])
            return out + delta[:, None, :].to(device=out.device, dtype=out.dtype)
        # Left-padded prefill: last 3 tokens are always the true final 3 prompt tokens
        m = torch.zeros((1, out.shape[1], 1), device=out.device, dtype=out.dtype)
        m[:, -3:, :] = 1.0
        return out + m * wt[None, None, :].to(device=out.device, dtype=out.dtype)

    return _h


def _gen_self_lens_batched(
    model: Any,
    tok: Any,
    layers: Any,
    dev: Any,
    rms_v: Any,
    ao_specs: dict[str, dict[str, Any]],
    prompts_text: list[str],
    mode_name: str,
    v_vec: Any,
    f_val: float,
    *,
    batch_size: int,
    max_new_tokens: int,
    think_budget: int,
    enable_thinking: bool,
    end_think_id: int,
) -> list[tuple[str, str]]:
    import torch
    from transformers import LogitsProcessor

    class _PhaseTracker(LogitsProcessor):
        def __init__(self, plen: int, in_think: torch.Tensor):
            self.plen, self.in_think = plen, in_think

        def __call__(self, input_ids: torch.Tensor, scores: torch.Tensor) -> torch.Tensor:
            gen_len = input_ids.shape[1] - self.plen
            if gen_len > 0 and end_think_id >= 0:
                self.in_think[input_ids[:, -1] == end_think_id] = False
                if think_budget > 0 and gen_len == think_budget and self.in_think.any():
                    scores[self.in_think] = float("-inf")
                    scores[self.in_think, end_think_id] = 0.0
            return scores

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
            hook = _make_ao_prefill_hook(sp_ao["src"], sp_ao["tgt"], sp_ao["cen"], float(sp_ao["alpha"]))
            handles.append(layers[16].register_forward_hook(hook))
        elif v_vec is not None and abs(f_val) > 1e-8:
            v_l = v_vec.view(N_LAYERS_V, D_KV)
            for k_l, li in enumerate(range(L0_V, L1_V)):
                w_th = (f_val * SCALE_WIDE * float(rms_v[k_l]) * v_l[k_l]).to(device=dev, dtype=torch.bfloat16)
                w_an = (0.85 * w_th) if enable_thinking else w_th
                handles.append(layers[li].self_attn.v_proj.register_forward_hook(_make_wide_v_dual_hook(w_th, w_an, in_th)))
        try:
            with torch.inference_mode():
                out_ids = model.generate(
                    **enc,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    logits_processor=[_PhaseTracker(plen, in_th)] if enable_thinking else None,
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

    rms_v, all_modes = load_wide_v_modes(raw_pt, sq_pt)
    model, tok = load_qwen_4bit(model_id)
    end_think_ids = tok.encode("</think>", add_special_tokens=False)
    end_think_id = end_think_ids[-1] if end_think_ids else -1
    dev = next(model.parameters()).device
    layers = model.model.layers

    ao_specs: dict[str, dict[str, Any]] = {}
    if ao_lens_pt is not None:
        if not Path(ao_lens_pt).exists():
            raise FileNotFoundError(f"J-lens ao_L16 weights not found at {ao_lens_pt}.")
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
            outs = _gen_self_lens_batched(
                model, tok, layers, dev, rms_v, ao_specs, prompts_t, m_name, v_vec, f_val,
                batch_size=batch_size,
                max_new_tokens=max_new_tokens,
                think_budget=think_budget,
                enable_thinking=enable_thinking,
                end_think_id=end_think_id,
            )
            for idx_loc, i in enumerate(active):
                ans, thk = outs[idx_loc]
                acts = acts_t[idx_loc]
                try:
                    parsed = parse_model_reply(ans, len(acts), thinking_trace=thk)
                except (ValueError, KeyError, TypeError, json.JSONDecodeError) as err:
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
            all_rollouts.append(make_episode_record(m_name, sp, env, turns_per_env[i]))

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
