from latlm.gap import _corpus_label
from latlm.reasoning_trace_eval import file_id


def test_report_paths(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    checkpoint = tmp_path / "models" / "checkpoint.pt"
    checkpoint.parent.mkdir()
    checkpoint.touch()
    assert file_id("models/checkpoint.pt")["path"] == "models/checkpoint.pt"
    assert file_id(checkpoint)["path"] == "checkpoint.pt"
    assert _corpus_label({"tokenized_corpus": str(tmp_path / "tokens")}) == "tokens"
    assert _corpus_label({"tokenized_corpus": "data/tokens"}) == "data/tokens"
    assert _corpus_label({}) is None
