"""Offline companion labels and whole-trial isolation for B601 collection."""

import hashlib
import json
import math
from pathlib import Path

STAGES = {"approach", "lift", "carry", "lower", "supported_unstable", "stable", "withdraw", "unknown"}
SOURCES = {"operator_marker", "task_record", "dual_camera_review", "control_log", "unknown"}
SCENARIOS = {"arm_transfer", "object_force_binding", "grasp_authorization", "delayed_release", "recovery"}
PERMISSIONS = {"allow", "deny", "revoked", "unknown"}


def digest(path):
    with Path(path).open("rb") as fp:
        return hashlib.file_digest(fp, "sha256").hexdigest()


def read(path):
    return json.loads(Path(path).read_bytes())


def finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def template(manifest, uid):
    """Populate immutable recording facts only. An empty annotation stays unknown."""
    return {
        "schema": "b601_collection_companion_v1",
        "episode_uid": manifest["episode_uid"],
        "run_uid": uid,
        "frames_sha256": manifest["files"]["frames"]["sha256"],
        "control_sha256": manifest["files"]["control"]["sha256"],
        "session_id": None,
        "trial_id": None,
        "role": None,
        "force_claim": "none",
        "purposes": [],
        "raw_instruction": manifest["config"]["task"],
        "contact_class": "unknown",
        "objects": [],
        "bindings": [],
        "stages": [],
        "authorization": [],
        "release": [],
        "events": [],
        "recovery": [],
        "task_outcome": manifest["task_result"],
    }


def assess_labels(labels, context, frame_ticks):
    """Return missing evidence for the declared trial conditions; reject contradictory labels."""
    for key in (
        "schema",
        "episode_uid",
        "run_uid",
        "control_sha256",
        "frames_sha256",
        "raw_instruction",
        "task_outcome",
    ):
        require(labels[key] == context[key], f"Companion and sealed recording disagree on {key}")
    n = len(frame_ticks)
    missing = []
    purposes = set(labels["purposes"])
    require(purposes <= SCENARIOS, "Unknown trial purpose")
    require(labels["contact_class"] in {"soft", "hard", "unknown"}, "Unknown contact class")
    require(labels.get("force_claim", "none") in {"none", "strict_unseen_setpoint"}, "Unknown force claim")
    if not (
        purposes
        and labels["session_id"]
        and labels["trial_id"]
        and labels["role"] in {"train", "development", "sealed"}
    ):
        missing.append("assign complete trial/session, split and intended purposes")
    objects = labels["objects"]
    require(
        isinstance(objects, list)
        and all(isinstance(o, str) and o.strip() for o in objects)
        and len(set(objects)) == len(objects),
        "Object instance IDs must be unique names",
    )
    if not objects:
        missing.append("identify scene object instances")
    if labels["role"] == "sealed" and labels["task_outcome"] == "unknown":
        missing.append("final physical outcome for this complete test attempt")

    def evidence(row):
        require(row.get("source") in SOURCES, "Unrecognized annotation source")
        require(
            isinstance(row.get("evidence"), str) and bool(row["evidence"].strip()),
            "Missing marker, view or uncertainty reference",
        )

    def intervals(key, values=None):
        rows = labels[key]
        previous = 0
        for row in rows:
            evidence(row)
            a, b = row["start"], row["stop"]
            require(
                type(a) is int and type(b) is int and previous <= a < b <= n,
                f"Invalid or overlapping {key} range",
            )
            previous = b
            if values is not None:
                require(row["value"] in values, f"Invalid {key} value")
            if row.get("source") == "unknown":
                require(
                    row.get("value", "unknown") == "unknown", "Unknown source cannot establish a known label"
                )
        return rows

    binding = intervals("bindings")
    last_version = -1
    for row in binding:
        require(
            row["source"] in {"operator_marker", "task_record"}
            and type(row["task_version"]) is int
            and row["task_version"] >= 0,
            "Binding must cite the task record/version",
        )
        require(row["task_version"] >= last_version, "Task version regressed")
        last_version = row["task_version"]
        pairs = row["object_targets_N"]
        require(
            isinstance(pairs, dict)
            and row["active_object"] in pairs
            and set(pairs) <= set(objects)
            and all(finite(v) and v > 0 for v in pairs.values()),
            "Invalid supervised object–force binding",
        )
    stages = intervals("stages", STAGES)

    def identity(row):
        return row.get("object"), row.get("grasp_id"), row.get("task_version")

    for row in stages:
        if row["value"] != "unknown":
            require(
                row["source"] in {"dual_camera_review", "operator_marker"},
                "Physical stage requires visual or operator evidence",
            )
            require(
                row.get("object") in objects
                and bool(row.get("grasp_id"))
                and type(row.get("task_version")) is int,
                "Stage requires an object, grasp ID and task version",
            )
    auth = intervals("authorization", PERMISSIONS)
    release = intervals("release", {"allow", "deny", "unknown"})
    for channel, allowed_sources in (
        (auth, {"operator_marker", "task_record"}),
        (release, {"operator_marker", "dual_camera_review"}),
    ):
        for row in channel:
            if row["value"] != "unknown":
                require(
                    row["source"] in allowed_sources and row["object"] in objects,
                    "Known permission requires a matching evidence source and object",
                )
                require(
                    type(row["task_version"]) is int
                    and row["task_version"] >= 0
                    and isinstance(row["grasp_id"], str)
                    and bool(row["grasp_id"].strip()),
                    "Permission requires task version and grasp ID",
                )
                for part in binding:
                    if part["start"] < row["stop"] and row["start"] < part["stop"]:
                        require(
                            row["task_version"] == part["task_version"], "Permission crosses a task version"
                        )
                        if row["value"] == "allow":
                            require(
                                row["object"] == part["active_object"],
                                "Authorized object differs from active binding",
                            )
    for row in release:
        if row["value"] == "allow":
            for part in stages:
                if (
                    identity(row) == identity(part)
                    and row["start"] < part["stop"]
                    and part["start"] < row["stop"]
                ):
                    require(
                        part["value"] not in {"lift", "carry", "lower", "supported_unstable"},
                        "Release permitted in a confirmed unready stage",
                    )

    known_events = {
        "intent_started",
        "cancelled",
        "wrong_contact",
        "contact_reset",
        "first_feedback",
        "support",
        "stable",
        "hand_open",
        "separated",
        "slip",
        "drop",
        "operator_intervention",
        "object_changed",
        "disturbance",
        "in_band",
    }
    for event in labels["events"]:
        evidence(event)
        require(
            event["type"] in known_events and type(event["frame"]) is int and 0 <= event["frame"] < n,
            "Invalid event or frame reference",
        )
        require(event.get("object") in objects, "Event object is absent from scene")
        require(
            event.get("source") != "unknown"
            and bool(event.get("grasp_id"))
            and type(event.get("task_version")) is int,
            "Observed event requires an evidence source, grasp and task version",
        )
    recovery = intervals("recovery", {"under", "over", "contact_change", "unknown"})
    for row in recovery:
        if row["value"] != "unknown":
            require(
                row["object"] in objects
                and row.get("outcome") in {"recovered", "unrecovered", "interrupted", "unknown"},
                "Recovery must identify the object and observed outcome",
            )
            require(
                row["source"] != "unknown"
                and isinstance(row.get("event_id"), str)
                and row["event_id"].strip(),
                "Recovery requires an event ID and evidence",
            )
    if "arm_transfer" in purposes and not {x["value"] for x in stages} & {"lift", "carry", "lower"}:
        missing.append("confirm a movement stage for six-axis scoring")
    if "object_force_binding" in purposes and not any(
        len(set(r["object_targets_N"].values())) >= 2 for r in binding
    ):
        missing.append("two different force labels in one original instruction with current-object intervals")
    if "grasp_authorization" in purposes and not any(r["value"] != "unknown" for r in auth):
        missing.append("task-authoritative grant, denial or revocation for this approach")
    if "delayed_release" in purposes:
        openings = {}
        for event in labels["events"]:
            if event["type"] == "hand_open":
                key = identity(event)
                openings[key] = min(openings.get(key, n), event["frame"])
        if not any(
            max(r["start"], s["start"]) < min(r["stop"], s["stop"], openings.get(identity(r), -1))
            for r in release
            if r["value"] == "allow"
            for s in stages
            if s["value"] == "stable" and identity(s) == identity(r)
        ):
            missing.append("stable and release-permitted before recorded hand opening")
    if "recovery" in purposes and (
        labels["contact_class"] == "unknown"
        or not any(r["value"] in {"over", "under", "contact_change"} for r in recovery)
    ):
        missing.append("soft/hard contact condition and independently identified recovery event")
    return missing


def isolation(labels, registry, base):
    """Check whole attempts, sessions and audited upstream exposure for a strict force claim."""
    problems = []
    trials = registry["trials"]
    for key in ("episode_uid", "trial_id"):
        values = [r[key] for r in trials]
        require(
            all(isinstance(v, str) and v.strip() for v in values) and len(set(values)) == len(values),
            f"Duplicate or missing whole-trial {key}",
        )
    for key in ("session_id", "run_uid"):
        roles = {}
        for trial in trials:
            require(
                trial["role"] in {"train", "development", "sealed"}
                and isinstance(trial[key], str)
                and trial[key].strip(),
                "Invalid trial assignment",
            )
            roles.setdefault(trial[key], set()).add(trial["role"])
        if any(len(s) != 1 for s in roles.values()):
            problems.append(f"{key} crosses train/development/sealed")
    for field in ("control_sha256", "frames_sha256"):
        fingerprints = {}
        for trial in trials:
            value = trial[field]
            require(
                isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value),
                f"Missing whole-trial {field}",
            )
            if value in fingerprints and fingerprints[value] != trial["episode_uid"]:
                problems.append(f"same saved recording registered twice ({field})")
            fingerprints[value] = trial["episode_uid"]
    matched = [r for r in trials if r["episode_uid"] == labels["episode_uid"]]
    if len(matched) != 1 or any(
        matched[0][k] != labels[k]
        for k in ("role", "run_uid", "trial_id", "session_id", "control_sha256", "frames_sha256")
    ):
        problems.append("complete trial does not match the registered split")

    review = {}
    if labels.get("force_claim") == "strict_unseen_setpoint" and (
        labels["role"] != "sealed" or registry.get("strict_unseen_N") is None
    ):
        problems.append("strict unseen-force claim requires a sealed trial and preregistered target")
    if labels["role"] == "sealed" and registry.get("strict_unseen_N") is not None:
        force = registry["strict_unseen_N"]
        require(finite(force) and force > 0, "Invalid prespecified held-out force")
        nodes = registry["weights"]
        seen, stack = set(), set()

        def visit(name):
            if name in seen:
                return
            require(name not in stack, "Cyclic parent-weight lineage")
            stack.add(name)
            node = nodes[name]
            require(len(name) == 64 and all(c in "0123456789abcdef" for c in name), "Need exact model SHA256")
            require(
                digest(base / node["weight_path"]) == name,
                "Frozen or parent weight bytes do not match their SHA256",
            )
            weight_path = base / node["weight_path"]
            if weight_path.suffix == ".pt":
                import torch

                checkpoint = torch.load(weight_path, map_location="cpu", weights_only=True)
                embedded = [
                    checkpoint.get("multicontact", {}).get("base_sha256"),
                    checkpoint.get("pilot_adaptation", {}).get("initial_sha256"),
                ]
                require(
                    all(p in node["parents"] for p in embedded if p),
                    "Weight metadata identifies an unregistered parent",
                )
            if not node["source_complete"] or not node["exposure"]:
                problems.append(f"unknown upstream target exposure at {name}")
            if not node.get("trial_sources"):
                problems.append(f"missing training/development trial provenance at {name}")
            for use in node.get("trial_sources", []):
                path = base / use["path"]
                require(digest(path) == use["sha256"], "Historical trial-registration digest mismatch")
                used = read(path)
                for k in use["json_keys"]:
                    used = used[k]
                identity = use["identity"]
                require(
                    identity in {"session_id", "run_uid", "episode_uid", "control_sha256", "frames_sha256"}
                    and isinstance(used, list),
                    "Historical split needs a declared whole-trial identity",
                )
                values = [r[use["field"]] if use.get("field") else r for r in used]
                require(all(isinstance(v, str) for v in values), "Invalid historical trial identifiers")
                if labels[identity] in values:
                    problems.append(
                        f"formal trial already used by the training/development lineage at {name}"
                    )
            for parent in node["parents"]:
                visit(parent)
            for item in node["exposure"]:
                path = base / item["path"]
                require(digest(path) == item["sha256"], "Force exposure ledger hash mismatch")
                value = read(path)
                for k in item["json_keys"]:
                    value = value[k]
                require(
                    item["stage"] in {"initialization", "training", "normalization", "development"},
                    "Invalid exposure stage",
                )
                require(
                    isinstance(value, (list, dict)), "Force exposure ledger needs a list or value-count map"
                )
                values = [float(v) for v in value]
                require(all(math.isfinite(v) for v in values), "Invalid historical target")
                review.setdefault(item["stage"], set()).update(values)
                if force in values:
                    problems.append(f"{force:g} N already exposed during {item['stage']} at {name}")
            stack.remove(name)
            seen.add(name)

        if not registry["frozen_model_sha256"]:
            problems.append("missing frozen model and parent ledger")
        for name in registry["frozen_model_sha256"]:
            visit(name)
        if {"training", "normalization", "development"} - set(review):
            problems.append("incomplete training, normalization or model-development exposure ledger")
        if not any(
            force == value
            for row in labels["bindings"]
            for value in [row["object_targets_N"][row["active_object"]]]
        ):
            problems.append("held-out force absent from active trial binding")
    return problems, {stage: sorted(v) for stage, v in review.items()}
