"""Config-driven run schema for honey-world training and queue execution."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path

from .model import StepJEPAConfig


@dataclass(frozen=True)
class TaskConfig:
    mode: str = "procedural"  # "natural" | "procedural"
    split: str = "shared"  # procedural only: "shared" (hold out combinations) | "disjoint" (hold out symbols)
    tokenizer: str = "byte"  # "byte" | "symbol"
    hops: int = 2
    train_pairs: int = 2048
    eval_pairs: int = 128


@dataclass(frozen=True)
class TrainConfig:
    steps: int = 600
    batch_size: int = 16
    lr: float = 1e-3
    weight_decay: float = 1e-2
    jepa_weight: float = 0.5
    contrastive_weight: float = 0.0
    shuffle_control: bool = False
    lm_weight: float = 0.0  # weight of the tied-LM next-token loss (needs model.lm_head)
    save: bool = False  # write model.pt (state + config) into the run dir
    device: str = "cuda"
    seed: int = 7


@dataclass(frozen=True)
class RunConfig:
    name: str
    model: StepJEPAConfig = field(default_factory=StepJEPAConfig)
    task: TaskConfig = field(default_factory=TaskConfig)
    train: TrainConfig = field(default_factory=TrainConfig)

    @classmethod
    def from_json(cls, path: Path) -> "RunConfig":
        return cls.from_dict(json.loads(path.read_text(encoding="utf-8")))

    @classmethod
    def from_dict(cls, raw: dict) -> "RunConfig":
        return cls(
            name=raw["name"],
            model=StepJEPAConfig(**raw.get("model", {})),
            task=TaskConfig(**raw.get("task", {})),
            train=TrainConfig(**raw.get("train", {})),
        )

    def to_json(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")
