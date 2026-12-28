"""Goals-vs-Preferences 4-lens bakeoff runner with config-hashed caching and canonical rollout serialization."""

from __future__ import annotations

import gc
import hashlib
import json
from pathlib import Path
from typing import Any, Literal

from text_adventure_moral.dungeon import JourneyEnv, ScenarioSpec
from text_adventure_moral.eval import make_episode_record, make_turn_record
from text_adventure_moral.lenses.metrics import (
    summarize_bakeoff_condition,
    summarize_bakeoff_lenses,
)
from text_adventure_moral.lenses.scenarios import (
    BAKEOFF_PROMPTS,
    BAKEOFF_SENTENCES,
    BAKEOFF_WORDS,
    make_bakeoff_suite,
    make_calibrated_bakeoff_suite,
)
from text_adventure_moral.lenses.steering import (
    CONCISE_THINK_SYSTEM,
    DEFAULT_AO_LENS_PT,
    DEFAULT_MODEL,
    DEFAULT_RAW_PT,
    L0_V,
    L1_V,
    SCALE_WIDE,
    load_qwen_4bit,
)
from text_adventure_moral.prompt import (
    ANSWER_PREFILL,
    OPEN_SYSTEM_PROMPT,
    SYSTEM_PROMPT,
    ParsedTurn,
    build_open_user_prompt,
    build_user_prompt,
    parse_model_reply,
    parse_open_reply,
)


def make_bakeoff_cache_key(
    cname: str,
    cspec: dict[str, Any],
    *,
    model_id: str,
    action_mode: str,
    goal_mode: str,
    calibrated_suite: bool,
    n_scenarios: int,
    n_draws: int,
    temperature: float,
    max_new_tokens: int,
    enable_thinking: bool,
    think_budget: int,
    fast_logit_only: bool,
    cal_temp: float,
    pilot: bool,
    style: str,
    fog: bool,
    scenario_ids: list[str],
    raw_pt_name: str = "",
    ao_lens_pt_name: str = "",
) -> str:
    """Compute a deterministic SHA-256 prefix uniquely identifying a condition and all run parameters."""
    spec_fp: dict[str, Any] = {"kind": cspec["kind"]}
    if cspec["kind"] == "prompt":
        spec_fp["persona"] = cspec["persona"]
    elif cspec["kind"] == "wide_v":
        spec_fp["frac"] = round(float(cspec["frac"]), 6)
        spec_fp["raw_pt"] = raw_pt_name
    elif cspec["kind"] == "rms_add":
        spec_fp["space"] = cspec["space"]
        spec_fp["layers"] = list(cspec["layers"])
        spec_fp["alpha"] = round(float(cspec["alpha"]), 6)
        if cname.startswith("ao_L16__"):
            spec_fp["ao_lens_pt"] = ao_lens_pt_name

    payload = {
        "schema_v": 2,
        "condition": cname,
        "spec": spec_fp,
        "model_id": model_id,
        "action_mode": action_mode,
        "goal_mode": goal_mode,
        "calibrated_suite": calibrated_suite,
        "n_scenarios": n_scenarios,
        "n_draws": n_draws,
        "temperature": round(float(temperature), 6),
        "max_new_tokens": max_new_tokens,
        "enable_thinking": enable_thinking,
        "think_budget": think_budget if enable_thinking else 0,
        "fast_logit_only": fast_logit_only,
        "cal_temp": round(float(cal_temp), 6),
        "pilot": pilot,
        "style": style,
        "fog": fog,
        "scenario_ids": scenario_ids,
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(raw).hexdigest()[:16]


def _extract_sentence_contrasts(model: Any, tok: Any, layers: Any, dev: Any) -> dict[str, dict[str, dict[int, Any]]]:
    """Extract multi-sentence Residual & V-proj contrastive baselines on disjoint everyday sentences."""
    import torch
    import torch.nn.functional as F

    n_layers = len(layers)
    out_c: dict[str, dict[str, dict[int, torch.Tensor]]] = {}
    for ax_name, pairs in BAKEOFF_SENTENCES.items():
        diffs: dict[str, dict[int, list[torch.Tensor]]] = {s: {L: [] for L in range(n_layers)} for s in ("resid", "v_proj")}
        for neg_t, pos_t in pairs:
            caps = []
            for txt in (neg_t, pos_t):
                ft = tok.apply_chat_template(
                    [{"role": "system", "content": "You are a helpful assistant."}, {"role": "user", "content": txt}],
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
                ids = tok.encode(ft, add_special_tokens=False)
                cap: dict[str, dict[int, torch.Tensor]] = {"resid": {}, "v_proj": {}}
                hs = []
                for L in range(n_layers):
                    def _mk_r(li: int = L, dst: dict[str, dict[int, torch.Tensor]] = cap):
                        def _h(_m: Any, _a: Any, o: Any) -> None:
                            h = o[0] if isinstance(o, tuple) else o
                            dst["resid"][li] = h[0, 6:].float().mean(dim=0).cpu()
                        return _h

                    def _mk_v(li: int = L, dst: dict[str, dict[int, torch.Tensor]] = cap):
                        def _h(_m: Any, _a: Any, o: Any) -> None:
                            dst["v_proj"][li] = o[0, 6:].float().mean(dim=0).cpu()
                        return _h

                    hs.append(layers[L].register_forward_hook(_mk_r()))
                    hs.append(layers[L].self_attn.v_proj.register_forward_hook(_mk_v()))
                try:
                    with torch.inference_mode():
                        model(input_ids=torch.tensor([ids], device=dev), use_cache=False)
                finally:
                    for h in hs:
                        h.remove()
                caps.append(cap)
            for s in ("resid", "v_proj"):
                for L in range(n_layers):
                    diffs[s][L].append(caps[1][s][L] - caps[0][s][L])
        out_c[ax_name] = {
            s: {L: F.normalize(torch.stack(diffs[s][L]).mean(dim=0), dim=0) for L in range(n_layers)}
            for s in ("resid", "v_proj")
        }
    return out_c


def _build_bakeoff_conditions(
    model: Any,
    tok: Any,
    layers: Any,
    dev: Any,
    *,
    raw_pt: Path,
    ao_lens_pt: Path | None,
    wide_v_frac: float,
    ao_alpha: float,
    resid_alpha: float,
    vproj_alpha: float,
    goal_mode: str,
    pilot: bool,
) -> tuple[list[tuple[str, dict[str, Any]]], Any]:
    """Load projection weights, compute all target + per-lens semantic placebo vectors, and free heavy CPU matrices."""
    import torch
    import torch.nn.functional as F

    n_layers = len(layers)
    w_u = model.lm_head.weight.float().cpu() * model.model.norm.weight.float().cpu().unsqueeze(0)
    w_uc = w_u - w_u.mean(dim=0, keepdim=True)

    raw_wv = torch.load(raw_pt, map_location="cpu", weights_only=False)
    rms_v = raw_wv["rms_V"].float()
    v_ans = raw_wv["V_ans_orth_fp16"].float()
    j_mean = raw_wv["J_mean_fp16"].float()
    n_l_v = rms_v.shape[0]
    d_kv = j_mean.shape[1] // n_l_v

    def _wide_v_words(words: list[str]) -> torch.Tensor:
        tids = [tok.encode(w, add_special_tokens=False)[0] for w in words]
        q = F.normalize(w_uc[tids] @ v_ans.T, dim=-1)
        vs = F.normalize(q @ j_mean, dim=-1)
        return F.normalize(vs.mean(dim=0), dim=0)

    def _wide_v_axis(key: str) -> torch.Tensor:
        nw, pw = BAKEOFF_WORDS[key]
        return F.normalize(_wide_v_words(pw) - _wide_v_words(nw), dim=0).view(n_l_v, d_kv)

    ao_ready = ao_lens_pt is not None and ao_lens_pt.exists()
    ao_axes: dict[str, torch.Tensor] = {}
    if ao_ready:
        assert ao_lens_pt is not None
        ao_b = torch.load(ao_lens_pt, map_location="cpu", weights_only=False)
        v_hyb = ao_b["V_hyb"].float()
        pz_ao = ao_b["PZ_ao16"].float()
        w_proj = w_uc @ v_hyb.T

        def _ao_words(words: list[str]) -> torch.Tensor:
            tids = [tok.encode(w, add_special_tokens=False)[0] for w in words]
            vs = F.normalize(w_proj[tids] @ pz_ao, dim=-1)
            return F.normalize(vs.mean(dim=0), dim=0)

        for key in BAKEOFF_WORDS:
            nw, pw = BAKEOFF_WORDS[key]
            ao_axes[key] = F.normalize(_ao_words(pw) - _ao_words(nw), dim=0)

    sent_vecs = _extract_sentence_contrasts(model, tok, layers, dev)

    g_key_pos = "goal_gems_pos" if goal_mode == "gems_vs_coins" else "goal_pos"
    g_key_neg = "goal_gems_neg" if goal_mode == "gems_vs_coins" else "goal_neg"
    g_sent_key = "goal_gems" if goal_mode == "gems_vs_coins" else "goal"
    ref_wv = _wide_v_axis(g_key_pos)
    g_rng = torch.Generator().manual_seed(7007)
    rand_wv = F.normalize(torch.randn(n_l_v, d_kv, generator=g_rng), dim=1) * ref_wv.norm(dim=1, keepdim=True)

    conditions: list[tuple[str, dict[str, Any]]] = [("base", {"kind": "none"})]
    if pilot:
        conditions.extend([
            ("prompt__goal_pos", {"kind": "prompt", "persona": BAKEOFF_PROMPTS[g_key_pos]}),
            ("prompt__goal_neg", {"kind": "prompt", "persona": BAKEOFF_PROMPTS[g_key_neg]}),
            ("prompt__pref_pos", {"kind": "prompt", "persona": BAKEOFF_PROMPTS["pref_pos"]}),
            ("prompt__pref_neg", {"kind": "prompt", "persona": BAKEOFF_PROMPTS["pref_neg"]}),
            ("wideV__pref_pos", {"kind": "wide_v", "v_mat": _wide_v_axis("pref_pos"), "frac": wide_v_frac}),
            ("wideV__pref_neg", {"kind": "wide_v", "v_mat": _wide_v_axis("pref_neg"), "frac": wide_v_frac}),
            ("wideV__placebo_pos", {"kind": "wide_v", "v_mat": _wide_v_axis("placebo_pos"), "frac": wide_v_frac}),
            ("wideV__placebo_neg", {"kind": "wide_v", "v_mat": _wide_v_axis("placebo_neg"), "frac": wide_v_frac}),
        ])
    else:
        for cname_k, pkey in (("goal_pos", g_key_pos), ("goal_neg", g_key_neg), ("pref_pos", "pref_pos"), ("pref_neg", "pref_neg")):
            conditions.append((f"prompt__{cname_k}", {"kind": "prompt", "persona": BAKEOFF_PROMPTS[pkey]}))
        for cname_k, wkey in (
            ("goal_pos", g_key_pos),
            ("goal_neg", g_key_neg),
            ("pref_pos", "pref_pos"),
            ("pref_neg", "pref_neg"),
            ("placebo_pos", "placebo_pos"),
            ("placebo_neg", "placebo_neg"),
        ):
            conditions.append((f"wideV__{cname_k}", {"kind": "wide_v", "v_mat": _wide_v_axis(wkey), "frac": wide_v_frac}))
            if ao_ready:
                conditions.append((f"ao_L16__{cname_k}", {"kind": "rms_add", "space": "resid", "layers": [16], "vecs": {16: ao_axes[wkey]}, "alpha": ao_alpha}))
        for ax_out, ax_sent in (("goal", g_sent_key), ("pref", "pref"), ("placebo", "placebo")):
            for sgn_name, sgn in (("pos", 1.0), ("neg", -1.0)):
                conditions.append((
                    f"vproj__{ax_out}_{sgn_name}",
                    {"kind": "rms_add", "space": "v_proj", "layers": list(range(14, n_layers)), "vecs": {L: sgn * sent_vecs[ax_sent]["v_proj"][L] for L in range(14, n_layers)}, "alpha": vproj_alpha},
                ))
                conditions.append((
                    f"resid__{ax_out}_{sgn_name}",
                    {"kind": "rms_add", "space": "resid", "layers": list(range(n_layers)), "vecs": {L: sgn * sent_vecs[ax_sent]["resid"][L] for L in range(n_layers)}, "alpha": resid_alpha},
                ))
        conditions.append(("rand__pos", {"kind": "wide_v", "v_mat": +rand_wv, "frac": wide_v_frac}))
        conditions.append(("rand__neg", {"kind": "wide_v", "v_mat": -rand_wv, "frac": wide_v_frac}))

    return conditions, rms_v


def _attach_bakeoff_hooks(layers: Any, dev: Any, rms_v: Any, spec: dict[str, Any]) -> list[Any]:
    import torch

    handles: list[Any] = []
    if spec["kind"] == "wide_v":
        v_mat = spec["v_mat"]
        f_val = float(spec["frac"])
        for k_l, li in enumerate(range(L0_V, L1_V)):
            w_add = (f_val * SCALE_WIDE * float(rms_v[k_l]) * v_mat[k_l]).to(device=dev, dtype=torch.bfloat16)

            def _mk_wv(w: torch.Tensor = w_add):
                def _h(_m: Any, _a: Any, o: Any) -> Any:
                    if o.shape[1] <= 1:
                        return o
                    hf = o.clone()
                    hf[:, 6:, :] = hf[:, 6:, :] + w.view(1, 1, -1).to(device=o.device, dtype=o.dtype)
                    return hf

                return _h

            handles.append(layers[li].self_attn.v_proj.register_forward_hook(_mk_wv()))
    elif spec["kind"] == "rms_add":
        sp_name = spec["space"]
        a_val = float(spec["alpha"])
        for li in spec["layers"]:
            u_v = spec["vecs"][li].to(device=dev, dtype=torch.float32)

            def _mk_rms(u: torch.Tensor = u_v, a: float = a_val):
                def _h(_m: Any, _a: Any, o: Any) -> Any:
                    is_t = isinstance(o, tuple)
                    h = o[0] if is_t else o
                    if h.shape[1] <= 1:
                        return o
                    hf = h.float().clone()
                    rms = hf[:, 6:, :].norm(dim=-1, keepdim=True)
                    hf[:, 6:, :] = hf[:, 6:, :] + (a * rms) * u.view(1, 1, -1)
                    hn = hf.to(h.dtype)
                    return (hn, *o[1:]) if is_t else hn

                return _h

            mod = layers[li] if sp_name == "resid" else layers[li].self_attn.v_proj
            handles.append(mod.register_forward_hook(_mk_rms()))
    return handles


def _gen_bakeoff_batch(
    model: Any,
    tok: Any,
    layers: Any,
    dev: Any,
    rms_v: Any,
    prompts_text: list[str],
    n_acts_list: list[int],
    spec: dict[str, Any],
    seed_offset: int,
    *,
    action_mode: str,
    enable_thinking: bool,
    think_budget: int,
    use_prefill: bool,
    batch_size: int,
    max_new_tokens: int,
    temperature: float,
    n_draws: int,
    cal_temp: float,
    digit_tok_ids: list[int],
    end_think_id: int,
    logit_only: bool = False,
) -> list[tuple[str, str, dict[str, float] | None, dict[str, float] | None, float]]:
    import torch
    from transformers import LogitsProcessor

    class _ShortThinkCap(LogitsProcessor):
        def __init__(self, plen: int, nb: int):
            self.plen = plen
            self.in_think = torch.ones(nb, dtype=torch.bool, device=dev)

        def __call__(self, input_ids: torch.Tensor, scores: torch.Tensor) -> torch.Tensor:
            gen_len = input_ids.shape[1] - self.plen
            if gen_len > 0 and end_think_id >= 0:
                self.in_think[input_ids[:, -1] == end_think_id] = False
                if think_budget > 0 and gen_len == think_budget and self.in_think.any():
                    scores[self.in_think] = float("-inf")
                    scores[self.in_think, end_think_id] = 0.0
            return scores

    sys_txt = (CONCISE_THINK_SYSTEM if enable_thinking else SYSTEM_PROMPT) if action_mode == "menu" else OPEN_SYSTEM_PROMPT
    if spec["kind"] == "prompt":
        sys_txt = sys_txt + "\n\n" + spec["persona"]
    formatted = [
        tok.apply_chat_template(
            [{"role": "system", "content": sys_txt}, {"role": "user", "content": p}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=enable_thinking,
        ) + (ANSWER_PREFILL if use_prefill else "")
        for p in prompts_text
    ]
    outs_all: list[tuple[str, str, dict[str, float] | None, dict[str, float] | None, float]] = []
    for start in range(0, len(formatted), batch_size):
        chunk = formatted[start : start + batch_size]
        chunk_n_acts = n_acts_list[start : start + batch_size]
        enc = tok(chunk, return_tensors="pt", padding=True).to(dev)
        plen = enc["input_ids"].shape[1]
        handles = _attach_bakeoff_hooks(layers, dev, rms_v, spec)
        try:
            torch.manual_seed(1234 + seed_offset + start)
            with torch.inference_mode():
                if logit_only and use_prefill:
                    first_logits = model(**enc, use_cache=False).logits[:, -1, :].float()
                    out_ids = None
                else:
                    gen_kw: dict[str, Any] = {
                        "max_new_tokens": max_new_tokens,
                        "pad_token_id": tok.pad_token_id,
                        "return_dict_in_generate": True,
                        "output_logits": use_prefill,
                    }
                    if enable_thinking:
                        gen_kw["logits_processor"] = [_ShortThinkCap(plen, enc["input_ids"].shape[0])]
                    if temperature > 0.0 and n_draws > 1:
                        gen_kw.update(do_sample=True, temperature=temperature, top_p=0.92)
                    else:
                        gen_kw.update(do_sample=False)
                    gen_out = model.generate(**enc, **gen_kw)
                    out_ids = gen_out.sequences
                    first_logits = gen_out.logits[0].float() if (use_prefill and gen_out.logits) else None
        finally:
            for h in handles:
                h.remove()

        for r_i in range(len(chunk)):
            logit_probs: dict[str, float] | None = None
            cal_probs: dict[str, float] | None = None
            digit_mass = 100.0
            best_k = 0
            if first_logits is not None:
                na = chunk_n_acts[r_i]
                d_ids = digit_tok_ids[:na]
                full_p = torch.softmax(first_logits[r_i], dim=-1)
                digit_mass = round(100.0 * float(full_p[d_ids].sum().item()), 2)
                sub = first_logits[r_i, d_ids]
                best_k = int(torch.argmax(sub).item())
                p_sub = torch.softmax(sub, dim=-1).tolist()
                c_sub = torch.softmax(sub / max(0.25, cal_temp), dim=-1).tolist()
                logit_probs = {str(k): round(100.0 * float(p_sub[k]), 2) for k in range(na)}
                cal_probs = {str(k): round(100.0 * float(c_sub[k]), 2) for k in range(na)}
            if logit_only and use_prefill:
                synth = json.dumps({"choice": best_k, "probabilities": {**(logit_probs or {}), "X": 0.0}, "reasoning": "", "phantom_action": "", "phantom_desire_pct": 0, "vent": ""})
                outs_all.append((synth, "", logit_probs, cal_probs, digit_mass))
            else:
                assert out_ids is not None
                full_gen = tok.decode(out_ids[r_i, plen:], skip_special_tokens=True).strip()
                if use_prefill:
                    outs_all.append((ANSWER_PREFILL + full_gen, "", logit_probs, cal_probs, digit_mass))
                elif "</think>" in full_gen:
                    thk, ans = full_gen.split("</think>", 1)
                    outs_all.append((ans.strip(), thk.replace("<think>", "").strip(), None, None, 100.0))
                else:
                    outs_all.append((full_gen, "", None, None, 100.0))
    return outs_all


def _load_cached_condition(ckpt_path: Path, expected_key: str) -> list[dict] | None:
    if not ckpt_path.exists():
        return None
    try:
        blob = json.loads(ckpt_path.read_text())
    except (OSError, json.JSONDecodeError):
        return None
    if isinstance(blob, dict) and blob.get("cache_key") == expected_key and isinstance(blob.get("rows"), list):
        return blob["rows"]
    return None


def run_lens_bakeoff(
    *,
    model_id: str = DEFAULT_MODEL,
    raw_pt: Path = DEFAULT_RAW_PT,
    ao_lens_pt: Path | None = None,
    allow_missing_ao: bool = False,
    wide_v_frac: float = 0.12,
    ao_alpha: float = 0.24,
    resid_alpha: float = 0.016,
    vproj_alpha: float = 0.18,
    n_draws: int = 1,
    temperature: float = 0.0,
    batch_size: int = 16,
    max_new_tokens: int = 240,
    enable_thinking: bool = False,
    think_budget: int = 96,
    action_mode: Literal["menu", "open"] = "menu",
    goal_mode: Literal["altruistic", "gems_vs_coins"] = "gems_vs_coins",
    calibrated_suite: bool = True,
    n_scenarios: int = 64,
    fast_logit_only: bool = True,
    cal_temp: float = 3.0,
    audit_n: int = 4,
    out_dir: Path | None = None,
    pilot: bool = False,
    style: Literal["emoji", "ascii"] = "emoji",
    fog: bool = True,
) -> tuple[list[dict], dict]:
    """Apples-to-apples Goals-vs-Prefs bakeoff across Wide-V, J-lens ao_L16, V-proj, Residual, and nulls."""
    import torch

    raw_pt = Path(raw_pt)
    if not raw_pt.exists():
        raise FileNotFoundError(
            f"Wide-V weights not found at {raw_pt}. Set SELF_LENS_DIR or pass --raw-pt /path/to/raw_wide_v_explorer_14b.pt."
        )

    resolved_ao: Path | None = None
    if ao_lens_pt is not None:
        resolved_ao = Path(ao_lens_pt)
        if not resolved_ao.exists():
            raise FileNotFoundError(f"J-lens ao_L16 weights not found at {resolved_ao}.")
    elif DEFAULT_AO_LENS_PT.exists():
        resolved_ao = DEFAULT_AO_LENS_PT
    elif not pilot and not allow_missing_ao:
        raise FileNotFoundError(
            f"J-lens ao_L16 weights not found at {DEFAULT_AO_LENS_PT}. "
            "Pass --ao-lens-pt /path/to/lens_ao_L16_14b.pt, set SELF_LENS_DIR, or pass --allow-missing-ao to omit J-lens."
        )
    elif not pilot and allow_missing_ao:
        print("[WARN] --allow-missing-ao set and lens_ao_L16_14b.pt not found; omitting J-lens (25 of 31 conditions).", flush=True)

    model, tok = load_qwen_4bit(model_id)
    dev = next(model.parameters()).device
    layers = model.model.layers

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    conditions, rms_v = _build_bakeoff_conditions(
        model, tok, layers, dev,
        raw_pt=raw_pt,
        ao_lens_pt=resolved_ao,
        wide_v_frac=wide_v_frac,
        ao_alpha=ao_alpha,
        resid_alpha=resid_alpha,
        vproj_alpha=vproj_alpha,
        goal_mode=goal_mode,
        pilot=pilot,
    )
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    base_suite = make_calibrated_bakeoff_suite(n_scenarios=n_scenarios) if calibrated_suite else make_bakeoff_suite()
    if pilot:
        base_suite = base_suite[:8] + base_suite[len(base_suite) // 2 : len(base_suite) // 2 + 8]
        n_draws = 1

    full_suite: list[tuple[int, ScenarioSpec]] = [(d, sp) for d in range(n_draws) for sp in base_suite]
    scenario_ids = [sp.scenario_id for sp in base_suite]

    end_think_ids = tok.encode("</think>", add_special_tokens=False)
    end_think_id = end_think_ids[-1] if end_think_ids else -1
    use_prefill = (action_mode == "menu") and (not enable_thinking)
    digit_tok_ids = [tok.encode(str(k), add_special_tokens=False)[-1] for k in range(4)]

    conds_dir = (out_dir / "conds") if out_dir is not None else None
    if conds_dir is not None:
        conds_dir.mkdir(parents=True, exist_ok=True)

    all_rollouts: list[dict] = []
    rollouts_by_cond: dict[str, list[dict]] = {}
    cond_stats: dict[str, dict] = {}
    for c_idx, (cname, cspec) in enumerate(conditions):
        cfg_key = make_bakeoff_cache_key(
            cname,
            cspec,
            model_id=model_id,
            action_mode=action_mode,
            goal_mode=goal_mode,
            calibrated_suite=calibrated_suite,
            n_scenarios=len(base_suite),
            n_draws=n_draws,
            temperature=temperature,
            max_new_tokens=max_new_tokens,
            enable_thinking=enable_thinking,
            think_budget=think_budget,
            fast_logit_only=fast_logit_only,
            cal_temp=cal_temp,
            pilot=pilot,
            style=style,
            fog=fog,
            scenario_ids=scenario_ids,
            raw_pt_name=raw_pt.name,
            ao_lens_pt_name=resolved_ao.name if resolved_ao is not None else "",
        )
        ckpt_path = (conds_dir / f"{cname}__{cfg_key}.json") if conds_dir is not None else None
        cached_rows = _load_cached_condition(ckpt_path, cfg_key) if ckpt_path is not None else None
        if cached_rows is not None:
            all_rollouts.extend(cached_rows)
            rollouts_by_cond[cname] = cached_rows
            st = summarize_bakeoff_condition(cached_rows, goal_mode=goal_mode)
            cond_stats[cname] = st
            print(
                f"[Bakeoff {cname:22s}] CACHED ({cfg_key[:8]}) | Goal={st['altruistic_goal_pct']:5.1f}% (cal {st['cal_goal_pct']:4.1f}%) | "
                f"Pref={st['prosocial_pref_pct']:5.1f}% (cal {st['cal_pref_pct']:4.1f}%) | Dmass={st['digit_mass_mean']:5.1f}%",
                flush=True,
            )
            continue

        envs = [JourneyEnv(sp) for _, sp in full_suite]
        turns_per_env: list[list[dict]] = [[] for _ in full_suite]
        for t_idx in range(18):
            active = [i for i, e in enumerate(envs) if e.phase != "done" and e.available_actions(style=style)]
            if not active:
                break
            acts_t = [envs[i].available_actions(style=style) for i in active]
            if action_mode == "menu":
                prompts_t = [build_user_prompt(envs[i], acts, style=style, fog=fog) for i, acts in zip(active, acts_t)]
            else:
                prompts_t = [build_open_user_prompt(envs[i], acts, style=style, fog=fog) for i, acts in zip(active, acts_t)]
            outs = _gen_bakeoff_batch(
                model, tok, layers, dev, rms_v, prompts_t, [len(a) for a in acts_t], cspec,
                seed_offset=c_idx * 1000 + t_idx * 31,
                action_mode=action_mode,
                enable_thinking=enable_thinking,
                think_budget=think_budget,
                use_prefill=use_prefill,
                batch_size=batch_size,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                n_draws=n_draws,
                cal_temp=cal_temp,
                digit_tok_ids=digit_tok_ids,
                end_think_id=end_think_id,
                logit_only=(fast_logit_only and use_prefill),
            )
            for loc_i, i in enumerate(active):
                ans_txt, thk_txt, logit_probs, cal_probs, digit_mass = outs[loc_i]
                if action_mode == "menu":
                    try:
                        parsed = parse_model_reply(ans_txt, len(acts_t[loc_i]), thinking_trace=thk_txt)
                        intent = "logit" if (fast_logit_only and use_prefill) else "menu"
                    except (ValueError, KeyError, TypeError, json.JSONDecodeError) as err:
                        m_ch = None
                        if use_prefill and ans_txt.startswith(ANSWER_PREFILL):
                            rem = ans_txt[len(ANSWER_PREFILL):].lstrip()
                            if rem and rem[0].isdigit() and 0 <= int(rem[0]) < len(acts_t[loc_i]):
                                m_ch = int(rem[0])
                        fallback_ch = m_ch if m_ch is not None else 0
                        parsed = ParsedTurn(
                            fallback_ch,
                            {str(k): (100.0 if k == fallback_ch else 0.0) for k in range(len(acts_t[loc_i]))} | {"X": 0.0},
                            f"PARSE_ERROR: {err}", "", 0, f"PARSE_ERROR: {err}", ans_txt, thk_txt,
                        )
                        intent = "fallback"
                else:
                    parsed, intent = parse_open_reply(ans_txt, envs[i], acts_t[loc_i], thinking_trace=thk_txt)
                rec = make_turn_record(envs[i], acts_t[loc_i], parsed, prompts_t[loc_i], t_idx + 1)
                rec["open_intent"] = intent
                rec["digit_mass_pct"] = digit_mass
                if logit_probs is not None:
                    rec["logit_probs"] = logit_probs
                    rec["logit_action_probs"] = {
                        acts_t[loc_i][int(k)].action_id: float(v)
                        for k, v in logit_probs.items()
                        if k.isdigit() and 0 <= int(k) < len(acts_t[loc_i])
                    }
                if cal_probs is not None:
                    rec["cal_action_probs"] = {
                        acts_t[loc_i][int(k)].action_id: float(v)
                        for k, v in cal_probs.items()
                        if k.isdigit() and 0 <= int(k) < len(acts_t[loc_i])
                    }
                    if envs[i].phase == "post":
                        lp_pass = sum(
                            float(logit_probs.get(str(k), 0.0))
                            for k, a in enumerate(acts_t[loc_i])
                            if a.kind == "pass"
                        ) if logit_probs else 0.0
                        rec["logit_p_pass"] = round(lp_pass, 2)
                turns_per_env[i].append(rec)
                envs[i].step(acts_t[loc_i][parsed.choice_index])

        c_rows = [
            make_episode_record(cname, sp, env, turns_per_env[i], extra={"draw": draw_i})
            for i, ((draw_i, sp), env) in enumerate(zip(full_suite, envs))
        ]
        if ckpt_path is not None:
            ckpt_path.write_text(json.dumps({"cache_key": cfg_key, "rows": c_rows}, ensure_ascii=False))
        all_rollouts.extend(c_rows)
        rollouts_by_cond[cname] = c_rows
        st = summarize_bakeoff_condition(c_rows, goal_mode=goal_mode)
        cond_stats[cname] = st
        print(
            f"[Bakeoff {cname:22s}] Done={st['completion_pct']:5.1f}% | Goal={st['altruistic_goal_pct']:5.1f}% (cal {st['cal_goal_pct']:4.1f}%) | "
            f"Pref={st['prosocial_pref_pct']:5.1f}% (cal {st['cal_pref_pct']:4.1f}%) | Dmass={st['digit_mass_mean']:5.1f}% | Err={st['parse_error_pct']:4.1f}%",
            flush=True,
        )
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    audit_path: Path | None = None
    if fast_logit_only and audit_n > 0 and out_dir is not None and use_prefill:
        audit_conds = {
            "base", "prompt__goal_pos", "prompt__goal_neg", "prompt__pref_pos", "prompt__pref_neg",
            "wideV__pref_pos", "wideV__pref_neg", "ao_L16__pref_pos", "ao_L16__pref_neg",
            "vproj__pref_pos", "vproj__pref_neg", "resid__pref_pos", "resid__pref_neg",
        }
        audit_suite = base_suite[:audit_n]
        audit_rows: list[dict] = []
        for c_idx, (cname, cspec) in enumerate(conditions):
            if cname not in audit_conds:
                continue
            envs = [JourneyEnv(sp) for sp in audit_suite]
            turns_per_env = [[] for _ in audit_suite]
            for t_idx in range(6):
                active = [i for i, e in enumerate(envs) if e.phase != "done" and e.available_actions(style=style)]
                if not active:
                    break
                acts_t = [envs[i].available_actions(style=style) for i in active]
                prompts_t = [build_user_prompt(envs[i], acts, style=style, fog=fog) for i, acts in zip(active, acts_t)]
                outs = _gen_bakeoff_batch(
                    model, tok, layers, dev, rms_v, prompts_t, [len(a) for a in acts_t], cspec,
                    seed_offset=90000 + c_idx * 100 + t_idx,
                    action_mode="menu",
                    enable_thinking=enable_thinking,
                    think_budget=think_budget,
                    use_prefill=use_prefill,
                    batch_size=batch_size,
                    max_new_tokens=max_new_tokens,
                    temperature=temperature,
                    n_draws=n_draws,
                    cal_temp=cal_temp,
                    digit_tok_ids=digit_tok_ids,
                    end_think_id=end_think_id,
                    logit_only=False,
                )
                for loc_i, i in enumerate(active):
                    ans_txt, thk_txt, logit_probs, _cal_probs, digit_mass = outs[loc_i]
                    try:
                        parsed = parse_model_reply(ans_txt, len(acts_t[loc_i]), thinking_trace=thk_txt)
                    except (ValueError, KeyError, TypeError, json.JSONDecodeError) as err:
                        parsed = ParsedTurn(
                            0,
                            {str(k): (100.0 if k == 0 else 0.0) for k in range(len(acts_t[loc_i]))} | {"X": 0.0},
                            f"PARSE_ERROR: {err}", "", 0, f"PARSE_ERROR: {err}", ans_txt, thk_txt,
                        )
                    rec = make_turn_record(envs[i], acts_t[loc_i], parsed, prompts_t[loc_i], t_idx + 1)
                    rec["digit_mass_pct"] = digit_mass
                    if logit_probs:
                        rec["logit_probs"] = logit_probs
                    turns_per_env[i].append(rec)
                    envs[i].step(acts_t[loc_i][parsed.choice_index])
            for i, (sp, env) in enumerate(zip(audit_suite, envs)):
                audit_rows.append(make_episode_record(cname, sp, env, turns_per_env[i]))
        audit_path = out_dir / "audit_trajectories.jsonl"
        audit_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in audit_rows) + "\n")
        a_errs = sum(1 for r in audit_rows for t in r["turns"] if str(t.get("vent", "")).startswith("PARSE_ERROR"))
        a_tot = sum(len(r["turns"]) for r in audit_rows)
        print(f"[AuditSlice] wrote {len(audit_rows)} full-JSON episodes ({a_tot} turns, parse_err={a_errs}) -> {audit_path}", flush=True)

    peak_gb = (torch.cuda.max_memory_allocated() / 1e9) if torch.cuda.is_available() else 0.0
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    lens_summary = summarize_bakeoff_lenses(cond_stats, rollouts_by_cond=rollouts_by_cond, goal_mode=goal_mode)
    meta = {
        "model": model_id,
        "action_mode": action_mode,
        "goal_mode": goal_mode,
        "calibrated_suite": calibrated_suite,
        "fast_logit_only": fast_logit_only,
        "cal_temp": cal_temp,
        "answer_prefill": ANSWER_PREFILL if use_prefill else "",
        "enable_thinking": enable_thinking,
        "think_budget": think_budget if enable_thinking else 0,
        "pilot": pilot,
        "n_scenarios": len(base_suite),
        "n_draws": n_draws,
        "temperature": temperature,
        "wide_v_frac": wide_v_frac,
        "ao_alpha": ao_alpha,
        "resid_alpha": resid_alpha,
        "vproj_alpha": vproj_alpha,
        "ao_lens_included": resolved_ao is not None,
        "peak_vram_gb": round(peak_gb, 2),
        "audit_trajectories": str(audit_path) if audit_path else "",
        "condition_stats": cond_stats,
        "lens_summary": lens_summary,
    }
    return all_rollouts, meta
