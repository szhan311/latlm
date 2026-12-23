"""Export the LatLM text checkpoint and check local Transformers inference."""
import argparse
from dataclasses import asdict
from pathlib import Path
import shutil

import torch
from transformers import AutoModel, AutoTokenizer

from latlm.configuration_latlm import LatLMConfig
from latlm.modeling_latlm import LatLMModel
from latlm.model import FrontierCoupledTransformer
from latlm.lattice import ProductLatticeState
from latlm.pretraining import StructuralTokens


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--output", type=Path, default=Path("hf_model"))
    args = parser.parse_args()
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    tok = AutoTokenizer.from_pretrained("tokenizers/base", local_files_only=True)
    sp = StructuralTokens.from_tokenizer(tok)
    ck = torch.load(args.checkpoint, weights_only=False, map_location="cpu", mmap=True)
    native = FrontierCoupledTransformer.from_checkpoint(ck, sp)
    assert native.void_token_id == sp.void and len(tok) == native.config.vocab_size
    params = asdict(native.config)
    params["tie_word_embeddings"] = params.pop("tie_embeddings")
    cfg = LatLMConfig(**params, column_scale=native.column_scale, row_scale=native.row_scale,
                      row_window=native.row_window, rows=ck["experiment_config"]["rows"],
                      cols=ck["experiment_config"]["max_line_tokens"] + 2,
                      bos_token_id=sp.bos, sot_token_id=sp.sot, eos_token_id=sp.eol,
                      pad_token_id=sp.void, auto_map={
                          "AutoConfig": "configuration_latlm.LatLMConfig",
                          "AutoModel": "modeling_latlm.LatLMModel"})
    model = LatLMModel(cfg)
    model.lattice.load_state_dict(native.state_dict())
    model.save_pretrained(out, safe_serialization=True)
    del model
    for name in ("configuration_latlm", "modeling_latlm", "model", "data", "lattice"):
        shutil.copyfile(Path("latlm") / (name + ".py"), out / (name + ".py"))
    for path in Path("tokenizers/base").glob("*.json"):
        shutil.copyfile(path, out / path.name)
    for name in ("README.md", "demo.py"):
        shutil.copyfile(Path("hf") / name, out / name)
    loaded = AutoModel.from_pretrained(out, trust_remote_code=True, local_files_only=True)
    restored = AutoTokenizer.from_pretrained(out, local_files_only=True)
    assert restored.get_vocab() == tok.get_vocab()
    for key, val in native.state_dict().items():
        assert torch.equal(val, loaded.lattice.state_dict()[key]), key
    state = ProductLatticeState.empty(cfg.rows, cfg.cols)
    for pos, token in [((0, 0), sp.bos), ((0, 1), 123), ((1, 0), sp.sot)]:
        state.commit([pos], [token])
    with torch.no_grad():
        expected = native.score_frontier(state).logits
        actual = loaded.lattice.score_frontier(state).logits
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        print("Exact parameter and frontier parity:", loaded.num_parameters(), actual.shape)
        print(loaded.generate_lines(restored, "The first", max_rounds=3))


if __name__ == "__main__":
    main()
