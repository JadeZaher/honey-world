"""Stage-4 Constitutional Verifier Local GRPO / RLVR for native TiledModel (zero critic memory, muon8-compatible)."""
from __future__ import annotations

import ast
from dataclasses import dataclass

import torch

from honey_world.text_data import decode
from honey_world.verifiers import group_advantage

from .infer import generate_fast


@dataclass(frozen=True)
class RLVRConfig:
    group_size: int = 4
    temperature: float = 0.7
    top_p: float = 0.9
    max_new: int = 80
    adv_clip: float = 2.0
    neg_scale: float = 0.25
    ce_anchor_steps: int = 1
    sticky_decode_span: int = 8
    window: int = 256
    seed: int = 7


def _strip_end(text: str) -> str:
    return text.split("\n<END>", 1)[0].split("<END>", 1)[0].rstrip("\n")


def _can_parse_python(code: str, allow_line_fragment: bool = False) -> bool:
    s = code.strip() if allow_line_fragment else code
    if not s.strip():
        return False
    try:
        ast.parse(s)
        return True
    except SyntaxError:
        if allow_line_fragment:
            try:
                ast.parse(s + "\n    pass")
                return True
            except SyntaxError:
                return False
        return False


def score_python_fim_or_fix(candidate: str, expected: str, kind: str) -> float:
    """Deterministic local verifier: 0.25 AST-valid + 0.50 stripped match + 0.25 exact indent/whitespace match."""
    cand = _strip_end(candidate)
    exp = expected.rstrip("\n")
    if kind != "BUG-FIX":
        cand_cmp = cand.split("\n", 1)[0]
        exp_cmp = exp.split("\n", 1)[0]
        ast_ok = _can_parse_python(cand_cmp, allow_line_fragment=True)
    else:
        cand_cmp = cand
        exp_cmp = exp
        ast_ok = _can_parse_python(cand_cmp, allow_line_fragment=False)
    reward = 0.25 if ast_ok else 0.0
    if cand_cmp == exp_cmp:
        reward += 0.75
    elif cand_cmp.strip() == exp_cmp.strip() and cand_cmp.strip():
        reward += 0.50
    return reward


def build_grpo_batch(
    prompt_bytes: list[int],
    completion_bytes_list: list[list[int]],
    advantages: torch.Tensor,
    cfg: RLVRConfig,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack G=(prompt + completion) rollouts into [G, W] tokens and [G, W-1] signed completion-only weights."""
    g = len(completion_bytes_list)
    seqs: list[list[int]] = []
    p_lens: list[int] = []
    for comp in completion_bytes_list:
        max_p = max(1, cfg.window - max(1, len(comp)))
        p_use = prompt_bytes[-max_p:] if len(prompt_bytes) > max_p else prompt_bytes
        c_use = comp[: cfg.window - len(p_use)]
        seqs.append(p_use + c_use)
        p_lens.append(len(p_use))
    width = min(cfg.window, max(max(len(s) for s in seqs), 2))
    tokens = torch.full((g, width), 32, dtype=torch.long, device=device)  # space pad, weight=0.0
    tw = torch.zeros((g, width - 1), dtype=torch.float32, device=device)
    for bi, (seq, p_len) in enumerate(zip(seqs, p_lens)):
        n = min(len(seq), width)
        tokens[bi, :n] = torch.tensor(seq[:n], dtype=torch.long, device=device)
        a_val = float(torch.clamp(advantages[bi], -cfg.adv_clip, cfg.adv_clip).item())
        if a_val < 0.0:
            a_val *= cfg.neg_scale
        # Targets live at indices j where target token is seq[j + 1]; completion starts at seq[p_len].
        start_j = max(0, p_len - 1)
        end_j = max(start_j, n - 1)
        if end_j > start_j and a_val != 0.0:
            tw[bi, start_j:end_j] = a_val
    return tokens, tw


def grpo_step(
    model,
    prompt: str,
    expected: str,
    kind: str,
    cfg: RLVRConfig,
    device: torch.device,
    step_seed: int | None = None,
) -> dict:
    """Sample G rollouts, score via local deterministic verifier, and apply signed completion-only GRPO update."""
    prompt_bytes = list(prompt.encode("utf-8"))
    stop_nl = kind != "BUG-FIX"
    base_seed = cfg.seed if step_seed is None else int(step_seed)
    comp_bytes: list[list[int]] = []
    cands: list[str] = []
    rewards: list[float] = []
    for gi in range(cfg.group_size):
        gen_ids = generate_fast(
            model,
            prompt_bytes[-cfg.window :],
            max_new=cfg.max_new,
            width=cfg.window,
            temperature=cfg.temperature,
            top_p=cfg.top_p,
            seed=base_seed + gi * 1009,
            stop_on_newline=stop_nl,
            sticky_decode_span=cfg.sticky_decode_span,
            reset_memory=True,
            live_memory=False,
        )
        if not gen_ids:
            gen_ids = [10]
        comp_bytes.append(gen_ids)
        cand = decode(gen_ids)
        cands.append(cand)
        rewards.append(score_python_fim_or_fix(cand, expected, kind))

    r_t = torch.tensor(rewards, dtype=torch.float32)
    adv = group_advantage(r_t)
    mean_r = float(r_t.mean().item())
    max_r = float(r_t.max().item())
    if float(adv.abs().max().item()) < 1e-6:
        return {"skipped": True, "mean_reward": mean_r, "max_reward": max_r, "loss": 0.0}

    tokens, tw = build_grpo_batch(prompt_bytes, comp_bytes, adv, cfg, device)
    if float(tw.abs().sum().item()) == 0.0:
        return {"skipped": True, "mean_reward": mean_r, "max_reward": max_r, "loss": 0.0}

    info = model.step(tokens, token_weights=tw)
    return {
        "skipped": False,
        "mean_reward": mean_r,
        "max_reward": max_r,
        "loss": float(info.get("loss", 0.0)),
        "visited": int(info.get("visited", 0)),
        "peak_resident": int(info.get("peak_resident", 0)),
    }
