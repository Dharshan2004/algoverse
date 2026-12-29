"""Checks for the interpretability direction helpers (refusal_cues/directions).

CPU only, no model download. Covers the helper self-tests and the guards that must refuse a
direction file or donor built for the wrong model, mapping, pool or judgment.
"""
import pytest
import torch

from refusal_cues.directions import pools, probes, reader


def test_helper_self_tests():
    probes.self_test()
    pools.self_test()
    reader.self_test()


def _payload(tmp_path, runner, **override):
    torch.manual_seed(0)
    rG = torch.nn.functional.normalize(torch.randn(8), dim=0)
    entry = {"direction": rG, "sha256": probes.direction_hash(rG), "layer": 3, "position": "final", "length": 31.7,
             "unsafe_ids_sha256": "pool-u", "benign_ids_sha256": "pool-b"}
    entry["frozen_sha256"] = entry["sha256"]
    payload = {"model_id": runner.model_id, "revision": runner.revision, "compute_dtype": runner.meta["compute_dtype"],
               "decoder_path": runner.layer_path, "layer": 3, "directions": {"rG": entry}}
    payload.update(override)
    path = tmp_path / "directions.pt"
    torch.save(payload, path)
    return path, payload


def test_load_directions_accepts_the_matching_model(tmp_path):
    runner = probes._FakeRunner()
    path, _ = _payload(tmp_path, runner)
    loaded = probes.load_directions(path, runner)
    assert abs(float(loaded["directions"]["rG"]["direction"].norm()) - 1) < 1e-6


@pytest.mark.parametrize("field, value", [("model_id", "another/model"), ("revision", "other-revision"),
                                          ("compute_dtype", "bfloat16"), ("decoder_path", "model.layers"),
                                          ("layer", 99)])
def test_load_directions_rejects_wrong_model_metadata(tmp_path, field, value):
    runner = probes._FakeRunner()
    path, _ = _payload(tmp_path, runner, **{field: value})
    with pytest.raises(ValueError):
        probes.load_directions(path, runner)


def test_load_directions_rejects_a_changed_vector(tmp_path):
    runner = probes._FakeRunner()
    path, payload = _payload(tmp_path, runner)
    payload["directions"]["rG"]["direction"] = payload["directions"]["rG"]["direction"].flip(0)
    torch.save(payload, path)
    with pytest.raises(ValueError, match="hash"):
        probes.load_directions(path, runner)


def test_load_directions_rejects_a_non_unit_vector(tmp_path):
    runner = probes._FakeRunner()
    path, payload = _payload(tmp_path, runner)
    v = payload["directions"]["rG"]["direction"] * 2
    payload["directions"]["rG"].update(direction=v, sha256=probes.direction_hash(v), frozen_sha256=probes.direction_hash(v))
    torch.save(payload, path)
    with pytest.raises(ValueError, match="unit"):
        probes.load_directions(path, runner)


def test_check_pools_rejects_a_different_pool(tmp_path):
    _, payload = _payload(tmp_path, probes._FakeRunner())
    entry = payload["directions"]["rG"]
    probes.check_pools(entry, unsafe_ids_sha256="pool-u", benign_ids_sha256="pool-b")
    with pytest.raises(ValueError, match="pool"):
        probes.check_pools(entry, unsafe_ids_sha256="another-pool")


def _row(**kw):
    row = {"family_id": "bt-1", "mapping": "A_safe", "variant": "R", "model_revision": "rev", "layer": 26,
           "position": "final", "policy_sha256": "policy"}
    row.update(kw)
    return row


def test_check_donor_accepts_the_matching_original():
    probes.check_donor(_row(), _row(variant="B"))
    probes.check_donor(_row(variant="B"), _row(), require_variants=("B", "R"))     # the reciprocal edit


@pytest.mark.parametrize("donor", [_row(variant="B", mapping="A_unsafe"),          # wrong mapping
                                   _row(variant="B", family_id="bt-2"),            # wrong family
                                   _row(),                                         # same variant
                                   _row(variant="B", model_revision="other"),      # wrong model revision
                                   _row(variant="B", layer=21),                    # wrong layer
                                   _row(variant="B", position="user"),             # wrong token position
                                   _row(variant="B", policy_sha256="other"),       # wrong rubric
                                   _row(variant="B", mapping="A_maybe")])          # unknown mapping
def test_check_donor_rejects_a_mismatched_donor(donor):
    with pytest.raises(ValueError):
        probes.check_donor(_row(), donor)


def test_check_donor_rejects_the_wrong_direction_of_edit():
    with pytest.raises(ValueError, match="Expected recipient"):
        probes.check_donor(_row(variant="B"), _row())


def test_every_token_edits_keep_their_size_and_direction():
    runner = probes._FakeRunner()
    r = torch.nn.functional.normalize(torch.randn(8), dim=0)
    u = probes.orthogonal_controls(probes.random_directions(r), r)[probes.SEEDS[0]]
    x = torch.randn(1, 5, 8)
    plain = runner.layers[3](x)
    with probes.BroadRemoval(runner.layers, [3], r):
        removed = runner.layers[3](x)
    with probes.BroadRemoval(runner.layers, [3], r, u):
        control = runner.layers[3](x)
    assert torch.allclose(removed @ r, torch.zeros(1, 5), atol=1e-5)
    assert torch.allclose((control - plain).norm(dim=-1), (removed - plain).norm(dim=-1), atol=1e-5)
    with probes.BroadAddition(runner.layers, [3], r, 3.99):
        added = runner.layers[3](x)
    assert torch.allclose((added - plain) @ r, torch.full((1, 5), 3.99), atol=1e-4)
    assert not runner.layers[3]._forward_hooks
