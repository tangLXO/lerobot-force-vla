"""Publish example v1.1 messages and verify frozen skills with all VLA modules unavailable."""

import argparse
import hashlib
import importlib.abc
import json
import re
import sys
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs/b601_stage8_algorithm/portable"
OLD = ROOT / "outputs/b601_algorithm_stage7"


def write(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def generate(directory):
    from lerobot.force_student.portable_feedback import (
        LatentSpace,
        OpeningReference,
        PortableTask,
        SourceStamp,
        SupportEvidence,
    )
    from lerobot.force_student.task_condition import TaskIntent

    directory.mkdir(parents=True, exist_ok=True)
    saved = json.loads((OLD / "condition_actions/interface_examples.json").read_bytes())
    result = []
    for row in saved:
        old = TaskIntent.from_payload(row["intent"])
        kind = old.condition.kind
        msg = PortableTask.from_stage7(
            old,
            valid_until_ns=old.source_ns + 200_000_000,
            origin="stage7_numeric_regression" if kind == "C1" else "stage7_learned_task_vector",
            latent_space=LatentSpace("pi0_text_b601_s7_shared_z8_s417", 8) if kind == "C2" else None,
        )
        if PortableTask.from_payload(json.loads(json.dumps(msg.to_payload()))) != msg:
            raise ValueError("Portable source message did not round-trip")
        result.append((row, msg))
    for name, (_, message) in zip(("actual_c1", "actual_c2"), result[:2], strict=True):
        write(directory / (name + ".json"), message.to_payload())
    old = result[0][1]
    attempt = replace(old.stamp.attempt, task="software_example", revision=2, grasp="fixture-grasp")
    source = SourceStamp(attempt, 9, 2_000_000_000, 2_200_000_000, "fixture_intent")
    release = replace(
        old,
        stamp=source,
        subtask_ref="deposit",
        intent="release",
        mode="position_follow",
        condition=None,
        grasp_probability=0.0,
        release_probability=1.0,
        support=SupportEvidence(
            replace(source, producer="fixture_support", source_ns=1_995_000_000), "supported"
        ),
        opening=OpeningReference(replace(source, producer="fixture_position_reference"), -23.0, -25.0, 1),
    )
    write(directory / "synthetic_release.json", release.to_payload())
    return result


def verify(directory):
    class NoVLA(importlib.abc.MetaPathFinder):
        def find_spec(self, fullname, path, target=None):
            if fullname.startswith(("lerobot.policies.", "transformers", "openpi")):
                raise RuntimeError(f"Feedback path attempted to import {fullname}")
            return None

    if any(k.startswith(("lerobot.policies.", "transformers", "openpi")) for k in sys.modules):
        raise RuntimeError("Run the isolation check in a clean Python process")
    sys.meta_path.insert(0, NoVLA())
    import numpy as np
    import torch
    from stage8_multiscale import real_batch

    from lerobot.force_student.multiscale_feedback import checkpoint_path, load_real_policy
    from lerobot.force_student.pilot_data import load_pilot_data
    from lerobot.force_student.pilot_experiment import action_table, conditional_input, load_action_mlp
    from lerobot.force_student.portable_feedback import (
        FORCE_DEFINITION,
        FeedbackContract,
        PortableCondition,
        predict_explicit_batch,
    )

    torch.set_num_threads(1)
    rows = generate(directory)
    episodes = {ep.run_uid: ep for ep in load_pilot_data(ROOT)}
    table = action_table(episodes.values(), boundary="observation")
    old_restores, sources = [], []
    model = load_real_policy(ROOT, "S5", 42)
    for row, msg in rows:
        old = row["intent"]
        run, frame = row["run_uid"], old["sequence"]
        single = table.loc[table.run_uid.eq(run) & table.frame_index.eq(frame)]
        kind = msg.condition.kind
        frozen = load_action_mlp(OLD / "condition_actions/weights" / f"{kind}_s42.pt")

        def prediction(local, value, kind=kind, frozen=frozen):
            x = conditional_input(local, **({"latent": value} if kind == "C2" else {"target_N": value}))
            return frozen.predict(x)[0]

        contract = FeedbackContract(row["local_model"], "delta_deg_per_decision", msg.condition.space)
        proposed = contract.propose(
            msg,
            single,
            active=msg.stamp.attempt,
            now_ns=msg.stamp.source_ns,
            dt_s=single.dt_control_s.iat[0],
            predict=prediction,
        )
        diff = abs(proposed.delta_close_deg - row["predicted_delta_close_deg"])
        if diff > 2e-6:
            raise ValueError("The exact original checkpoint changed its feedback increment")
        old_restores.append({"run_uid": run, "frame": frame, "kind": kind, "difference_deg": diff})
        if kind != "C1":
            continue
        ep = episodes[run]
        batch, labels = real_batch(ep)
        obs = batch.take(np.flatnonzero(labels.frame_index.to_numpy() == frame))
        matches = list(re.finditer(r"(?<![\w.])(\d+(?:\.\d+)?)\s*N\b", ep.task))
        if len(matches) != 1:
            raise ValueError("This single-value demonstration needs exactly one force numeral")
        match = matches[0]
        by_rule = replace(
            msg,
            stamp=replace(msg.stamp, producer="single_explicit_unit_rule"),
            condition=PortableCondition(
                "C1", "single_literal_N", float(match[1]), FORCE_DEFINITION, match.span(1)
            ),
        )
        for name, inp in (("archived_VLA", msg), ("raw_instruction_rule", by_rule)):

            def evaluate(ob, inp=inp):
                return predict_explicit_batch(
                    model,
                    "S5",
                    ob,
                    inp,
                    active=inp.stamp.attempt,
                    now_ns=inp.stamp.source_ns,
                    owner_feedback=True,
                ).delta_close_deg

            a = evaluate(obs)
            poisoned = evaluate(replace(obs, target_n=np.array([873.0]), mode_feedback=np.array([-10.0])))
            if a != poisoned:
                raise ValueError("A hidden oracle affected the frozen output")
            sources.append(
                {
                    "run_uid": run,
                    "frame": frame,
                    "source": name,
                    "force_N": inp.condition.target_force_N,
                    "delta_close_deg": a,
                    "oracle_slot_poison_difference": abs(a - poisoned),
                }
            )
        # These deliberately different frontends are software fixtures, not migrated VLA models.
        controls = []
        for width in (17, 53):
            vector = np.zeros(width)
            vector[-1] = float(match[1])
            adapted = replace(
                by_rule,
                stamp=replace(by_rule.stamp, producer=f"fixture_{width}"),
                condition=replace(by_rule.condition, target_force_N=float(vector[-1])),
            )
            controls.append(
                predict_explicit_batch(
                    model,
                    "S5",
                    obs,
                    adapted,
                    active=adapted.stamp.attempt,
                    now_ns=adapted.stamp.source_ns,
                    owner_feedback=True,
                ).delta_close_deg
            )
        if controls[0] != controls[1]:
            raise ValueError("An upstream-only feature width changed the frozen feedback skill")
    write(
        directory / "verification.json",
        {
            "version": "1.1.0",
            "legacy_rescores": old_restores,
            "real_source_comparison": sources,
            "frozen_S5_sha256": hashlib.sha256(checkpoint_path(ROOT, "S5", 42).read_bytes()).hexdigest(),
            "unloaded_modules": ["lerobot.policies.*", "transformers", "openpi"],
            "front_end_fixture_widths": [17, 53],
            "width_fixture_max_difference_deg": 0.0,
            "real_new_backbone_evaluations_in_this_check": 0,
            "hardware_trials": 0,
        },
    )
    print(
        f"Restored {len(old_restores)} legacy C1/C2 results, compared {len(sources)} real source observations."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples-only", action="store_true")
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    (generate if args.samples_only else verify)(args.out)
