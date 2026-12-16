"""Continuous training with synthetic telemetry, small CPU networks and file-backed receipts."""

import json
from dataclasses import asdict, replace
from itertools import pairwise
from pathlib import Path
from shutil import copyfile
from threading import Event

import numpy as np
import pytest
import torch

from lerobot.force_rl.fv05_continuous import CONTINUOUS, Program, resolve_actor
from lerobot.force_rl.fv05_learning_v3 import Options
from lerobot.force_rl.fv05_reward import RandomUtility, same_schedule
from lerobot.force_student.pilot_data import sha256_file
from tests.force_rl.test_fv05_learning import inputs as legacy_inputs
from tests.force_rl.test_fv05_learning_v3 import pair

inputs = legacy_inputs


def spec(**changes):
    return dict(
        {
            "min_n": 1.8,
            "max_n": 3.6,
            "step_n": 0.3,
            "max_jump_n": 0.9,
            "seed": 3931,
            "dwell_s": [3, 3.5, 3, 3.25, 3.5],
        },
        **changes,
    )


def test_pairs_are_reproducible_out_of_order_and_independent_of_algorithm():
    p = Program(101, random=spec(), probe1="step", probe2="hold")
    q = replace(Program(**json.loads(json.dumps(asdict(p)))), route="R")
    draws = {i: q.cycle(i) for i in reversed(range(1, 102))}
    assert len({tuple(c.goals) for c in draws.values()}) > 20
    for i in range(1, 101, 2):
        c = p.cycle(i)
        assert c == p.cycle(i + 1) == draws[i] == draws[i + 1]
        assert c.dwell_s == spec()["dwell_s"]
        assert all(1.8 <= v <= 3.6 for v in c.goals)
        assert all(0 < abs(a - b) <= 0.9 + 1e-12 for a, b in pairwise(c.goals))
        assert p.slot(i).sign != p.slot(i + 1).sign
        assert p.slot(i).version == p.slot(i + 1).version
        assert c.probe_stage == (1 if i % 4 == 1 else 4)
        for stage, ns in enumerate(c.deadlines_ns[:-1]):
            assert c.stage(ns - 1) == stage and c.stage(ns) == stage + 1
    assert p.slot(101).version == "A100"
    with pytest.raises(ValueError):
        p.slot(102)


def test_reference_grid_coverage_and_mutually_distinct_targets():
    p = Program(30, random=spec(min_n=2, max_n=3, step_n=0.5, max_jump_n=1, dwell_s=[4, 4, 5, 5]))
    for i in range(1, 31):
        c = p.cycle(i)
        assert set(c.goals) == {2, 2.5, 3}
        assert all(a != b for a, b in pairwise(c.goals))
        assert c.duration_ns == 18_000_000_000
    p = Program(1, random=spec(min_n=2.1, max_n=2.1, dwell_s=[3]))
    assert p.cycle(1).goals == [2.1]


@pytest.mark.parametrize(
    "bad",
    [
        {"dwell_s": [2.99]},
        {"max_jump_n": 0.2},
        {"step_n": 0.4},
        {"min_n": 0},
        {"max_n": float("nan")},
        {"seed": -1},
    ],
)
def test_invalid_spec(bad):
    with pytest.raises(ValueError):
        Program(20, random=spec(**bad))


@pytest.fixture
def session(inputs, tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "examples/force_student"))
    from fv05_between import ContinuousTraining

    s0, retention = inputs
    site = tmp_path / "site"
    folder = site / "inputs"
    folder.mkdir(parents=True)
    copyfile(s0, folder / "S0.pt")
    copyfile(retention, folder / "retention.npz")

    def create(route):
        program = Program(9, route, second="X")
        opts = Options(route, r_steps=2, q_ratio=0.003, batch=16, actor_interval=2)
        lock = {
            "study": CONTINUOUS,
            "program": asdict(program),
            "s0": sha256_file(s0),
            "retention": sha256_file(retention),
            "configs": {route: asdict(opts)},
        }
        (site / "lock.json").write_text(json.dumps(lock))
        return ContinuousTraining(site, lock, Event(), evidence="mock")

    prior = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield create
    finally:
        torch.set_num_threads(prior)


def append_grasp(run, *, unmatched=False):
    from fv05_loop import record

    n = len(run.records) + 1
    slot = run.program.slot(n)
    e = pair()[int(slot.sign == "-")]
    if unmatched and slot.sign == "-":
        e.x[0, 0] = 1
    e = replace(
        e,
        uid=f"uid{n}",
        pair=slot.block,
        condition=slot.condition,
        visible=slot.learn,
        parent=run.learner.parent,
        version=run.program.base_epoch + run.learner.version,
    )
    folder = run.site / f"F{n:03}"
    trace = folder / "mock/trace"
    trace.mkdir(parents=True)
    for file in (trace / "control.jsonl", trace / "raw_force.jsonl", trace.parent / "execution.json"):
        file.write_text("{}")
    digest = sha256_file(trace / "control.jsonl")
    audit = {
        "backend": "fake",
        "sha256": digest,
        "control_sha256": digest,
        "raw_sha256": digest,
        "uid": e.uid,
        "number": n,
        "version": slot.version,
        "parent": e.parent,
        "complete": True,
        "intervention": False,
        "actual_end": "timed",
        "condition": slot.condition,
        "score_ms": e.score_ms,
    }
    record(folder, slot, "mock", audit, e)
    run.accept(slot, json.loads((folder / "record.json").read_bytes()))


@pytest.mark.parametrize("route", ["A", "R"])
def test_two_updates_reloaded_into_next_group_and_tail_kept(session, route):
    run = session(route)
    for n in range(1, 10):
        path, name = resolve_actor(run.site, run.lock, run.program.slot(n), evidence="mock")
        assert name == run.last_release and sha256_file(path) == run.learner.parent
        append_grasp(run)
        if n % 4:
            with pytest.raises(ValueError):
                run.update()
        else:
            update = run.update()
            assert update["version"] == route + str(n)
            assert update["actor_steps"] > 0
            assert run.summary()["last_used"] == name
            assert run.learner.parent != update["parent"]
    assert run.updates[0]["sha256"] == run.updates[1]["parent"]
    assert run.summary()["last_used"] == route + "8" and run.summary()["tail"] == 1
    assert len(run.learner.experience) == 8 and not run.summary()["deployed"]
    with pytest.raises(ValueError):
        resolve_actor(run.site, run.lock, run.program.slot(9), evidence="physical")
    (run.site / "F001/record.json").write_text("{}")
    with pytest.raises(ValueError):
        resolve_actor(run.site, run.lock, run.program.slot(9), evidence="mock")
    run.abort.set()
    with pytest.raises(InterruptedError):
        run.update()


def start_another(source, name, mode="resume", *, revised=None, tuning=None):
    from fv05_between import ContinuousTraining
    from fv05_checkpoint import stage_start
    from fv05_sources import choices_for

    dest = source.site.parent / name
    (dest / "inputs").mkdir(parents=True)
    for file in ("S0.pt", "retention.npz"):
        copyfile(source.inputs / file, dest / "inputs" / file)
    choice = next(c for c in choices_for(source.site, evidence="mock") if c["mode"] == mode)
    p = revised or source.program
    if mode == "weights":
        p = replace(p, base_epoch=int(choice["version"][1:]))
    configs = {p.route: {**source.lock["configs"][p.route], **(tuning or {})}}
    start = stage_start(dest.parent, dest, choice, p, configs, evidence="mock")
    lock = {**source.lock, "continuation": start, "program": asdict(p), "configs": configs}
    (dest / "lock.json").write_text(json.dumps(lock))
    return ContinuousTraining(dest, lock, Event(), evidence="mock")


@pytest.mark.parametrize("route,completed", [("A", 2), ("A", 4), ("A", 5), ("A", 7), ("A", 8), ("R", 6)])
def test_resume_matches_uninterrupted_training(session, route, completed):
    a = session(route)
    for n in range(1, completed + 1):
        append_grasp(a)
        if n == 4:
            a.update()
    (a.site / "STOP").touch()
    b = start_another(a, "continued")
    assert len(b.records) == completed and len(b.pending) == completed - b.learner.version
    assert (a.site / "STOP").is_file() and not (b.site / "STOP").exists()
    assert b.learner.parent == a.learner.parent
    # Release only the synthetic test fixture so it can finish as the uninterrupted reference.
    (a.site / "STOP").unlink()
    for run in (a, b):
        if len(run.records) == 8:
            run.update()
        while len(run.records) < 8:
            append_grasp(run)
            if len(run.records) % 4 == 0:
                run.update()
        assert resolve_actor(run.site, run.lock, run.program.slot(9), evidence="mock")[1] == f"{route}8"
    assert (a.learner.a_steps, a.learner.q_steps) == (b.learner.a_steps, b.learner.q_steps)
    assert [e.uid for e in a.learner.experience] == [e.uid for e in b.learner.experience]
    for key in ["actor", "q", "target"] if route == "A" else ["actor"]:
        left = getattr(a.learner, key).state_dict()
        right = getattr(b.learner, key).state_dict()
        assert all(torch.equal(t, right[k]) for k, t in left.items())
    if route == "A":
        assert torch.equal(a.learner.log_alpha, b.learner.log_alpha)
        assert torch.equal(a.learner.log_sigma, b.learner.log_sigma)
    if completed == 5:
        again = start_another(b, "again")
        assert len(again.learner.experience) == 8


@pytest.mark.parametrize("done", [4, 5, 8, 9])
def test_changed_plan_retains_state_and_pending_original_schedule(session, done):
    run = session("A")
    for n in range(1, done + 1):
        append_grasp(run)
        if n == 4 or (n == 8 and done == 9):
            run.update()
    plan = Program(
        12,
        random=spec(),
        starts_deg=[-253.0],
        bursts={"counts": [2] * 5, "amplitudes": [0.04] * 5, "ticks": [5] * 5, "seed": 194},
    )
    new = start_another(run, "edited", revised=plan)
    assert new.program == plan and new.learner.parent == run.learner.parent
    assert len(new.records) == done and len(new.pending) == done - run.learner.version
    assert [e.uid for e in new.learner.experience] == [e.uid for e in run.learner.experience]
    for key in ("opt", "q_opt", "temp_opt"):
        a = getattr(run.learner, key).state_dict()
        b = getattr(new.learner, key).state_dict()
        assert a["param_groups"] == b["param_groups"]
        for i, state in a["state"].items():
            assert all(torch.equal(value, b["state"][i][k]) for k, value in state.items())
    if done == 8:
        assert new.update()["version"] == "A8"
    assert (
        resolve_actor(new.site, new.lock, plan.slot(done + 1), evidence="mock")[1]
        == plan.slot(done + 1).version
    )
    with pytest.raises(ValueError, match="总抓数"):
        start_another(run, "too-short", revised=Program(done - 1))


@pytest.mark.parametrize("route", ["A", "R"])
def test_resume_retunes_future_steps_preserving_moments_and_replay(session, route):
    run = session(route)
    for _ in range(4):
        append_grasp(run)
    run.update()
    append_grasp(run)
    old = run.learner
    tuning = {"actor_lr": 3e-5, "batch": 32, "steady": 0.15, "match_n": 0.3}
    if route == "A":
        tuning.update(q_lr=2e-4, q_ratio=0.005, actor_interval=1, scope="A")
    else:
        tuning.update(r_steps=3)
    new = start_another(run, "tuned", tuning=tuning)
    learner = new.learner
    assert learner.options == replace(old.options, **tuning)
    assert learner.cfg == learner.options.config()
    assert learner.parent == old.parent and len(new.pending) == 1
    assert [e.uid for e in learner.experience] == [e.uid for e in old.experience]
    assert learner.a_steps == old.a_steps and learner.q_steps == old.q_steps
    assert torch.equal(old.rng.get_state(), learner.rng.get_state())
    assert old.sampling.bit_generator.state == learner.sampling.bit_generator.state
    for name in ["opt", "q_opt", "temp_opt"] if route == "A" else ["opt"]:
        opt = getattr(learner, name)
        rate = tuning["actor_lr" if name == "opt" else "q_lr"]
        assert all(g["lr"] == rate for g in opt.param_groups)
        before = getattr(old, name).state_dict()["state"]
        after = opt.state_dict()["state"]
        assert before and before.keys() == after.keys()
        for i, d in before.items():
            assert all(torch.equal(value, after[i][k]) for k, value in d.items())
    for _ in range(3):
        append_grasp(new)
    result = new.update()
    assert result["actor_steps"] == (result["q_steps"] if route == "A" else 3)
    again = start_another(new, "retuned")
    assert again.learner.options == learner.options
    assert again.learner.a_steps == learner.a_steps and len(again.learner.experience) == 8
    assert again.learner.opt.param_groups[0]["lr"] == 3e-5
    changed = start_another(run, "seed", tuning={"seed": 51})
    assert changed.learner.parent == old.parent and changed.learner.a_steps == old.a_steps
    assert changed.learner.rng.initial_seed() == 51
    with pytest.raises(ValueError, match="训练方法"):
        start_another(run, "bad", tuning={"q_scale": 0.8})


def test_start_from_actor_and_reject_changed_state(session):
    run = session("A")
    for _ in range(4):
        append_grasp(run)
    run.update()
    warm = start_another(run, "warm", "weights")
    assert warm.program.slot(1).version == "A4" and warm.learner.parent == run.learner.parent
    assert not warm.learner.a_steps and not warm.learner.experience
    assert all(
        torch.equal(v, warm.learner.actor.state_dict()[k]) for k, v in run.learner.actor.state_dict().items()
    )
    for _ in range(4):
        append_grasp(warm)
    assert warm.update()["version"] == "A8"
    assert resolve_actor(warm.site, warm.lock, warm.program.slot(5), evidence="mock")[1] == "A8"
    (run.site / "training/A4/trainer.pt").write_bytes(b"changed")
    with pytest.raises(ValueError):
        start_another(run, "tampered")


def test_no_valid_pair_does_not_publish_or_continue(session):
    run = session("R")
    for _ in range(4):
        append_grasp(run, unmatched=True)
    with pytest.raises(RuntimeError):
        run.update()
    assert not (run.site / "training/R4/release.json").exists()
    assert run.last_release == "S0"
    with pytest.raises(ValueError):
        append_grasp(run)


def test_variable_stage_utility_roundtrip_and_full_pair_agreement():
    e = pair()[0]
    u = RandomUtility(**vars(e.utility), goals=np.array([2.0, 3.0, 2.0]), dwell_s=np.array([5.0, 5.0, 8.0]))
    changed = replace(u, goals=np.array([2.0, 3.0, 2.5]))
    e = replace(e, utility=u)
    restored = type(e).restore(e.state())
    assert same_schedule(u, restored.utility)
    assert not same_schedule(u, changed)
    assert not same_schedule(u, replace(u, dwell_s=np.array([4.99, 5.01, 8.0])))
    assert np.array_equal(e.remaining, restored.remaining)
    with pytest.raises(ValueError):
        replace(e, utility=changed)
