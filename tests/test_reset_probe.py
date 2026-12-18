"""Small, offline checks for the matched diagnostics."""

import importlib.util
from pathlib import Path

import pytest
import torch

from softresets.data.streams import Task
from softresets.optim import SoftReset, build_method

SCRIPTS = Path(__file__).parents[1] / "scripts"


def load_script(name):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


probe = load_script("probe_resets")
reference = load_script("run_phase1")


def toy():
    rng = torch.Generator().manual_seed(7)
    return Task(
        task_id=1,
        x=torch.rand(17, 3, generator=rng),
        y=torch.randint(2, (17,), generator=rng),
        batch_size=4,
        epochs=8,
        seed=3,
    )


def method():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(29)
        model = torch.nn.Linear(3, 2)
    return SoftReset(model, lr=0.1, s=0.6, retention_lr=0.1, prior_std=0.01, seed=3)


def test_control_matches_runner():
    a, b = method(), method()
    original = reference.run_task(toy(), a)
    trial = probe.run_task(toy(), b, "soft", "original")
    assert original["online_accuracy"] == pytest.approx(trial["online_accuracy"])
    assert original["retention_min"] == trial["min_gamma"]
    assert trial["steps"] == 40 and trial["examples"] == 136
    assert trial["groups"]["short"]["n"] == trial["groups"]["pre_short"]["n"] == 8
    for p, q in zip(a.model.parameters(), b.model.parameters(), strict=True):
        assert torch.equal(p, q)


def test_tail_is_sgd_and_preserves_noise_sequence():
    a, b = method(), method()
    batch = list(toy().batches())
    for i, (x, y) in enumerate(batch[:5]):
        trial = probe.soft_step(a, x, y, "tail-sgd", i, len(y) < 4, 1)
        if i < 4:
            b.step(x, y)
            assert torch.equal(trial[1], trial[2])
        else:
            assert torch.all(trial[1] == 1)
            b.sample_prior_noise()
            opt = torch.optim.SGD(b.model.parameters(), lr=0.1)
            torch.nn.functional.cross_entropy(b.model(x), y).backward()
            opt.step()
    assert torch.equal(a.generator.get_state(), b.generator.get_state())
    for p, q in zip(a.model.parameters(), b.model.parameters(), strict=True):
        torch.testing.assert_close(p, q)


def test_window_and_oracle():
    a = probe.run_task(toy(), method(), "window", "original")
    assert a["groups"]["interior_full"]["mean_reset"] == [0, 0]
    b = probe.run_task(toy(), method(), "oracle", "original")
    assert b["groups"]["first"]["mean_reset"] == pytest.approx([0.6, 0.6])
    assert b["groups"]["next31"]["mean_reset"] == [0, 0]
    assert "proposed_reset" not in b["groups"]["first"]


@pytest.mark.parametrize("protocol", ["drop", "iid"])
def test_full_batches(protocol):
    pairs = list(probe.batches(toy(), protocol))
    assert len(pairs) == 32
    assert all(len(y) == 4 for _, y in pairs)
    for (x, y), (a, b) in zip(pairs, probe.batches(toy(), protocol), strict=True):
        assert torch.equal(x, a) and torch.equal(y, b)


def test_single_factor_config_changes():
    base = probe.make_config("original", 5)
    for protocol, key, field, value in [
        ("train", "data", "split", "train"),
        ("permute", "stream", "label_mode", "permute"),
        ("redraw", "stream", "crop_mode", "redraw"),
        ("pytorch", "model", "init", "pytorch_default"),
    ]:
        cfg = probe.make_config(protocol, 5)
        assert cfg[key][field] == value
        cfg[key][field] = base[key][field]
        assert cfg == base


def test_constant_lr_has_same_gamma_but_base_rate():
    a = method()
    x, y = next(toy().batches())
    with torch.no_grad():
        a.model.weight[0].add_(2)
    old = [p.detach().clone() for p in a.model.parameters()]
    _, gamma, raw = probe.soft_step(a, x, y, "constant-lr", 0, False, 1)
    assert torch.equal(gamma, raw)
    params = [
        (g * p + (1 - g) * init).requires_grad_()
        for p, init, g in zip(old, a.initial.values(), gamma, strict=True)
    ]
    loss = torch.nn.functional.cross_entropy(torch.nn.functional.linear(x, *params), y)
    for p, moved, grad in zip(
        a.model.parameters(), params, torch.autograd.grad(loss, params), strict=True
    ):
        torch.testing.assert_close(p, moved - 0.1 * grad)


@pytest.mark.parametrize("name", ["sgd", "hard-reset"])
def test_baselines(name):
    cfg = probe.make_config("original", 5)
    m = build_method(name, cfg, method().model)
    row = probe.run_task(toy(), m, "hard" if name == "hard-reset" else "sgd", "original")
    assert "groups" not in row
    assert 0 <= row["online_accuracy"] <= 1


@pytest.mark.parametrize("n", [16, 17])
def test_drop_last_preserves_full_batches_and_counts(n):
    from softresets.data import RandomLabelStream

    x = torch.arange(n * 9).reshape(n, 1, 3, 3).float()
    cfg = probe.make_config("original", 2)["stream"]
    cfg.update(batch_size=4, crop_size=2, epochs_per_task=3)
    y = torch.arange(n) % 10
    regular = RandomLabelStream.from_config(x, y, cfg, 3)
    dropped = RandomLabelStream.from_config(x, y, {**cfg, "drop_last": True}, 3)
    assert dropped.steps_per_task == len(dropped.task(0)) == 12
    assert regular.steps_per_task == (12 if n == 16 else 15)
    for i in range(2):
        expected = list(probe.batches(regular.task(i), "drop"))
        received = list(dropped.task(i).batches())
        assert len(received) == 12
        for (u, a), (v, b) in zip(received, expected, strict=True):
            assert torch.equal(u, v) and torch.equal(a, b)


def test_empty_drop_last_is_rejected():
    from softresets.data import RandomLabelStream

    with pytest.raises(ValueError, match="drop_last"):
        RandomLabelStream(torch.zeros(5, 1, 2, 2), torch.zeros(5), 1, batch_size=8, drop_last=True)


def test_summary_uses_common_prefix():
    summary = load_script("summarize_probe")
    a = [{"online_accuracy": x} for x in [0.25, 0.75, 0.99]]
    b = [{"online_accuracy": x} for x in [0.60, 0.50]]
    n, values = summary.compare({"a": a, "b": b}, ["a", "b"])
    assert n == 2 and values == pytest.approx([50.0, 55.0])
    assert summary.compare({"a": a}, ["a", "b"]) is None


@pytest.mark.parametrize("policy", ["hard", "soft"])
def test_scaled_only_reduces_the_parameter_step(policy):
    def make():
        return (
            method()
            if policy == "soft"
            else build_method("hard-reset", probe.make_config("original", 1), method().model)
        )

    a, b = make(), make()
    x, y = next(toy().batches())
    a.step(x, y)
    b.step(x, y)
    probe.scaled_step(a, x[:1], y[:1], 4)
    if policy == "soft":
        b.lr *= 0.25
        assert a.lr == 0.1
    else:
        b.optimizer.param_groups[0]["lr"] *= 0.25
        assert a.optimizer.param_groups[0]["lr"] == 0.1
    b.step(x[:1], y[:1])
    if policy == "soft":
        assert torch.equal(a.retention, b.retention)
    for p, q in zip(a.model.parameters(), b.model.parameters(), strict=True):
        assert torch.equal(p, q)


def test_confirm_compares_archived_prefix_only(tmp_path, capsys):
    import json

    summary = load_script("summarize_probe")
    old = tmp_path / "phase1/random_label_mnist-lecun"
    new = tmp_path / "diagnostics/confirm-drop"
    for folder in (old, new):
        folder.mkdir(parents=True)
        for method in ("hard-reset", "soft-reset"):
            cfg = probe.make_config("original", 20 if folder == new else 200)
            if folder == new:
                cfg["stream"]["drop_last"] = True
            accuracy = 0.6 if folder == new and method == "soft-reset" else 0.5
            records = [
                {"task": i, "online_accuracy": accuracy if i < 20 else 0.1}
                for i in range(cfg["stream"]["num_tasks"])
            ]
            (folder / f"{method}-0.json").write_text(
                json.dumps(
                    {
                        "method": method,
                        "config": cfg,
                        "status": "complete",
                        "seed": 0,
                        "steps_per_task": 5460 if folder == new else 5530,
                        "tasks": records,
                    }
                )
            )
    summary.confirmation(new)
    assert "| 0 | 50.00 | 60.00 | 50.00 | 50.00 | +10.00 |" in capsys.readouterr().out
