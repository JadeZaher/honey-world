"""Tests for Arm V8-R1: AST-verified Python FIM/bug-fix corpus builder and verifier retry loop."""
from __future__ import annotations

import ast
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from build_py_fim_ast import build_corpus
from eval_py_fim_ast import verify_and_retry_fix


def test_build_py_fim_ast_zero_overlap_and_ast_valid(tmp_path) -> None:
    repo = Path(__file__).resolve().parents[1]
    out_dir = tmp_path / "py_fim"
    stats = build_corpus(repo, out_dir, n_total=600, seed=23)
    assert stats["ident_overlap"] == 0
    assert stats["repo_held_pool"] >= 24

    probes = json.loads((out_dir / "fim_probes.json").read_text(encoding="utf-8"))["categories"]
    assert len(probes["REPO-FIM"]) == 24
    assert len(probes["SYNTH-FIM"]) == 24
    assert len(probes["BUG-FIX"]) == 24

    for it in probes["SYNTH-FIM"]:
        spliced = "\n".join(part for part in (it["prefix"], it["middle"], it["suffix"]) if part)
        ast.parse(spliced)

    for it in probes["BUG-FIX"]:
        ast.parse(it["fixed"])
        try:
            ast.parse(it["broken"])
            raise AssertionError("Broken snippet unexpectedly parsed!")
        except SyntaxError:
            pass


def test_verify_and_retry_fix_recovers_on_retry() -> None:
    calls: list[tuple[str, float]] = []

    def fake_gen(prompt: str, temp: float) -> str:
        calls.append((prompt, temp))
        if len(calls) == 1:
            return "def f(a, b)\n    return a + b"
        return "def f(a, b):\n    return a + b"

    out, ok, retries = verify_and_retry_fix(fake_gen, "<BUG>\ndef f(a, b)\n    return a + b\n<FIX>\n", max_retries=2)
    assert ok is True and retries == 1
    assert "SyntaxError" in calls[1][0]
    ast.parse(out)
