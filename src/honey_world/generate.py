"""Sample text and decode latent reasoning steps from a saved run (work/runs/<name>/model.pt)."""
from __future__ import annotations

import argparse
from pathlib import Path
import torch

from .config import RunConfig
from .model import StepJEPAModel
from .tasks import decode_tokens, encode_texts, generate_procedural_twins, generate_twins, symbol_table


def load_run(run_dir: Path, device: str = "cpu") -> tuple[RunConfig, StepJEPAModel]:
    """Rebuild the model from the checkpoint's embedded config."""
    ckpt = torch.load(run_dir / "model.pt", map_location=device, weights_only=True)
    cfg = RunConfig.from_dict(ckpt["config"])
    model = StepJEPAModel(cfg.model).to(device)
    model.load_state_dict(ckpt["state_dict"])
    return cfg, model.eval()


def main() -> None:
    p = argparse.ArgumentParser(description="Generate text and decode latent steps from a saved run.")
    p.add_argument("run_dir", type=Path)
    p.add_argument("--prompt", default=None, help="default: first eval twin prompt")
    p.add_argument("--max-new", type=int, default=16)
    p.add_argument("--step-tokens", type=int, default=8)
    p.add_argument("--steps", type=int, default=None, help="latent steps (default: task hops)")
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--samples", type=int, default=1)
    p.add_argument("--device", default="cpu")
    args = p.parse_args()

    cfg, model = load_run(args.run_dir, args.device)
    tc, tok = cfg.task, cfg.task.tokenizer
    make = generate_procedural_twins if tc.mode == "procedural" else generate_twins
    kwargs = {"split_mode": tc.split} if tc.mode == "procedural" else {}
    known = make("train", count=tc.train_pairs, hops=tc.hops, seed=cfg.train.seed, **kwargs)
    evals = make("eval", count=4, hops=tc.hops, seed=cfg.train.seed + 100, **kwargs)
    prompt = args.prompt or evals[0].prompt_a
    texts = [prompt] + [s for t in known + evals for s in (t.prompt_a, t.prompt_b, *t.steps_a, *t.steps_b)]
    table = symbol_table(texts, cfg.model.vocab_size) if tok == "symbol" else None

    tokens, _ = encode_texts([prompt], tokenizer=tok, vocab_size=cfg.model.vocab_size, max_len=cfg.model.max_seq_len)
    tokens = tokens.to(args.device)
    print(f"prompt: {prompt}")
    for i in range(args.samples):
        new = model.generate(tokens, args.max_new, args.temperature)[0].tolist()
        print(f"sample {i}: {decode_tokens(new, tok, table)}")
    steps = model.decode_latent_steps(tokens, args.steps or tc.hops, args.step_tokens, args.temperature)
    for t, ids in enumerate(steps, 1):
        print(f"step {t}: {decode_tokens(ids, tok, table)}")


if __name__ == "__main__":
    main()
