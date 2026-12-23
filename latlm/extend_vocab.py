"""Expand the pretrained embedding table for the task tokenizer.

  python -m latlm.extend_vocab --checkpoint runs/stage1/checkpoint.pt --output runs/task_init.pt
"""

from __future__ import annotations

import argparse

from dataclasses import asdict

import torch

from .model import LatLMConfig, FrontierCoupledTransformer, strip_legacy_state
from .stage1 import Stage1ExperimentConfig, _load_tokenizer


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--tokenizer-name", default="tokenizers/tasks")
    p.add_argument("--output", required=True)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    tokenizer = _load_tokenizer(Stage1ExperimentConfig(
        tokenizer_name=args.tokenizer_name, local_files_only=True))
    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    old_cfg = dict(ck["model_config"])
    new_size = len(tokenizer)
    if new_size < old_cfg["vocab_size"]:
        raise ValueError(f"tokenizer ({new_size}) smaller than checkpoint vocab ({old_cfg['vocab_size']})")
    torch.manual_seed(args.seed)
    new_cfg = LatLMConfig.from_dict({**old_cfg, "vocab_size": new_size})
    model = FrontierCoupledTransformer(new_cfg)
    state = model.state_dict()
    old = strip_legacy_state(ck["model"])
    grown = []
    for key, value in old.items():
        if state[key].shape != value.shape:
            state[key][: value.shape[0]] = value
            grown.append(key)
        else:
            state[key] = value
    model.load_state_dict(state)
    out = {
        "format_version": ck.get("format_version", 1),
        "step": ck.get("step"),
        "model_config": asdict(new_cfg),
        "experiment_config": {**ck.get("experiment_config", {}),
                              "vocab_extended_from": args.checkpoint},
        "model": model.state_dict(),
    }
    torch.save(out, args.output)
    print({"grown": grown, "vocab": f"{old_cfg['vocab_size']} -> {new_size}",
           "step": ck.get("step"), "output": args.output})


if __name__ == "__main__":
    main()
