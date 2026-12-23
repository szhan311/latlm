from dataclasses import asdict

import pytest
import torch

from latlm.data import TrainingExample
from latlm.lattice import pack_token_lines
from latlm.model import LatLMConfig, FrontierCoupledTransformer
from latlm.task_decode import prefill
from latlm.task_finetune import collate


@pytest.mark.parametrize("legacy_task", [None, "task_args", "context_rows"])
@pytest.mark.parametrize("versioned", [False, True])
def test_checkpoint_coordinate_convention(legacy_task, versioned):
    config = LatLMConfig(vocab_size=64, d_model=32, n_heads=2, n_layers=2, d_ff=64)
    model = FrontierCoupledTransformer(config)
    settings = {"column_scale": 66, "row_scale": 0}
    if legacy_task:
        settings[legacy_task] = {"task": "arith"} if legacy_task == "task_args" else 4
    if versioned:
        settings["coordinate_version"] = 1
    loaded = FrontierCoupledTransformer.from_checkpoint({
        "model": model.state_dict(), "model_config": asdict(config),
        "experiment_config": settings,
    })
    expected = (None, None) if legacy_task and not versioned else (66, 0)
    assert (loaded.column_scale, loaded.row_scale) == expected


@pytest.mark.parametrize("column_scale,row_scale", [(66, 0), (66, 8), (None, None)])
@pytest.mark.parametrize("row_window", [1, 6])
def test_training_prefill_and_incremental_cache_agree(column_scale, row_scale, row_window):
    torch.manual_seed(7)
    model = FrontierCoupledTransformer(
        LatLMConfig(vocab_size=64, d_model=32, n_heads=2, n_layers=2, d_ff=64)
    ).eval()
    model.column_scale, model.row_scale = column_scale, row_scale
    model.row_window, model.void_token_id = row_window, 63
    packed = pack_token_lines([[1, 2, 3, 4, 5], [6, 7, 8], [9, 10]],
                              bos_token_id=60, sot_token_id=61,
                              eol_token_id=62, void_token_id=63)
    state, cache = prefill(model, packed, 2)
    # Probe a content cell (column 1), where the column scale affects the
    # query itself as well as the prompt's cached representations.
    anchor = (2, 0)
    token = int(packed.targets[anchor])
    state.commit([anchor], [token])
    cache = model.append_committed(cache, state, [anchor], [token])
    training_state = state.clone()
    frontier = state.frontier()
    training_state.commit(frontier, [int(packed.targets[c]) for c in frontier])
    example = TrainingExample(training_state, packed.targets, packed.content_mask)
    batch = collate([(example, None)], row_window, 63,
                    column_scale=column_scale, row_scale=row_scale)
    reference = model.build_cache(state)
    for a, b in zip(cache.keys, reference.keys):
        torch.testing.assert_close(a, b, atol=2e-6, rtol=1e-5)
    for a, b in zip(cache.values, reference.values):
        torch.testing.assert_close(a, b, atol=2e-6, rtol=1e-5)
    with torch.no_grad():
        scores = model.score_frontier(state, cache=cache)
        full = model(batch)[0]
    positions = [i for i in range(len(batch.coords[0]))
                 if tuple(batch.coords[0, i].tolist()) in scores.coords]
    torch.testing.assert_close(full[positions], scores.logits, atol=2e-6, rtol=1e-5)
