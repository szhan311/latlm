"""End to end on a tiny corpus: build, train, resume; and resuming a
checkpoint written with the retired heads."""

import json

import pyarrow as pa
import pyarrow.parquet as pq
import torch

from latlm.corpus_build import build
from latlm.model import LatLMConfig, FrontierCoupledTransformer
from latlm.stage1 import Stage1ExperimentConfig, _load_tokenizer, _strip_legacy_optimizer_state, run_stage1_experiment


def _corpus(tmp_path):
    shard = tmp_path / "shards" / "a.parquet"
    shard.parent.mkdir()
    docs = ["\n".join(f"Line {i} {j} says something about the weather today." for j in range(6 + i % 4))
            for i in range(60)]
    pq.write_table(pa.table({"text": docs}), shard)
    build([str(shard)], str(tmp_path / "corpus"), "tokenizers/base", max_line_tokens=16, min_lines=6,
          workers=1, wrap=True)
    return str(tmp_path / "corpus")


def test_tiny_run_resumes_and_writes_a_report(tmp_path):
    corpus = _corpus(tmp_path)
    common = dict(tokenized_corpus=corpus, output_dir=str(tmp_path / "run"), device="cpu", rows=2,
                  max_line_tokens=16, column_scale=18, drop_void=True, d_model=16, n_heads=2, n_layers=1,
                  d_ff=32, batch_size=2, learning_rate=1e-2, eval_examples=4, eval_batch_size=2,
                  log_every=1, checkpoint_every=1)
    tokenizer = _load_tokenizer(Stage1ExperimentConfig(**common))
    run_stage1_experiment(Stage1ExperimentConfig(train_steps=1, **common), tokenizer=tokenizer)
    checkpoint_path = tmp_path / "run" / "checkpoint.pt"
    report = run_stage1_experiment(
        Stage1ExperimentConfig(train_steps=2, resume=str(checkpoint_path), **common), tokenizer=tokenizer)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    assert checkpoint["step"] == 2 and checkpoint["optimizer"]
    assert report == json.loads((tmp_path / "run" / "report.json").read_text())
    assert report["training"]["resumed_from_step"] == 1
    assert report["validation"]["after"]["content"]["tokens"] > 0
    assert report["validation"]["after"]["line_start"]["tokens"] > 0


def test_optimizer_state_of_a_legacy_checkpoint_drops_the_head_entries():
    model = FrontierCoupledTransformer(LatLMConfig(vocab_size=16, d_model=16, n_heads=2, n_layers=1, d_ff=32))
    legacy = torch.nn.Linear(4, 4)  # stands in for the decision/coupling heads, registered last
    optimizer = torch.optim.AdamW(list(model.parameters()) + list(legacy.parameters()), lr=1e-3)
    (sum(p.sum() for p in model.parameters()) + legacy.weight.sum() + legacy.bias.sum()).backward()
    optimizer.step()
    checkpoint = {
        "model": {**model.state_dict(), "decision_head.0.weight": legacy.weight, "decision_head.0.bias": legacy.bias},
        "optimizer": optimizer.state_dict(),
    }
    stripped = _strip_legacy_optimizer_state(checkpoint, model)
    fresh = torch.optim.AdamW(model.parameters(), lr=1e-3)
    fresh.load_state_dict(stripped)
    keep = sum(1 for _ in model.parameters())
    assert len(fresh.state_dict()["param_groups"][0]["params"]) == keep
    assert set(fresh.state_dict()["state"]) == set(range(keep))
    torch.testing.assert_close(fresh.state_dict()["state"][0]["exp_avg"], optimizer.state_dict()["state"][0]["exp_avg"])


def test_config_without_a_corpus_still_loads_the_tokenizer():
    """Every evaluation module builds the config this way just for the tokenizer."""
    tokenizer = _load_tokenizer(Stage1ExperimentConfig(tokenizer_name="tokenizers/base", local_files_only=True))
    assert len(tokenizer) == 8192


def test_twin_trains_and_resumes_on_the_tiny_corpus(tmp_path):
    from latlm.ar_baseline import ARConfig, run

    corpus = _corpus(tmp_path)
    common = dict(tokenized_corpus=corpus, output_dir=str(tmp_path / "twin"), device="cpu", rows=2, max_line_tokens=16,
                  d_model=16, n_heads=2, n_layers=1, d_ff=32, context=32, batch_size=2, warmup_steps=1,
                  schedule="wsd", eval_documents=4, log_every=1, checkpoint_every=1)
    run(ARConfig(train_steps=2, **common))
    ck = torch.load(tmp_path / "twin" / "checkpoint.pt", map_location="cpu", weights_only=False)
    assert ck["step"] == 2 and "optimizer" in ck
    report = run(ARConfig(train_steps=4, resume=str(tmp_path / "twin" / "checkpoint.pt"), **common))
    assert report["final"]["step"] == 4 and report["final"]["tokens"] > 0
