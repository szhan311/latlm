import pytest
import torch

pytest.importorskip("transformers")
from transformers import AutoTokenizer
from latlm.configuration_latlm import LatLMConfig
from latlm.modeling_latlm import LatLMModel


def test_local_pretrained_round_trip(tmp_path):
    tok = AutoTokenizer.from_pretrained("tokenizers/base", local_files_only=True)
    model = LatLMModel(LatLMConfig(d_model=16, n_layers=1, d_ff=32, n_heads=2)).eval()
    model.save_pretrained(tmp_path)
    copy = LatLMModel.from_pretrained(tmp_path)
    assert copy.get_input_embeddings().weight is copy.get_output_embeddings().weight
    for a, b in zip(model.parameters(), copy.parameters(), strict=True):
        assert torch.equal(a, b)
    for policy in ("raster", "fixed", "defer"):
        result = copy.generate_lines(tok, "The", policy=policy, max_rounds=3, return_trace=True)
        assert result["text"].startswith("The")
        assert result["rounds"] == len(result["trace"]) == 3
        assert result["cells"] == sum(c["committed"] for row in result["trace"] for c in row)
    with pytest.raises(ValueError):
        copy.generate_lines(tok, "<void>")
