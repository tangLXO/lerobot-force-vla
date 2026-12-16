"""List local FV05 starting points. Model loading and the full evidence checks run in the worker."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from lerobot.force_rl.fv05_continuous import CONTINUOUS, GROUP, Program


def choices_for(site: Path, *, evidence="physical"):
    """A release commits an update. Only contiguous fully recorded grasps can advance progress."""
    raw = (site / "lock.json").read_bytes()
    lock = json.loads(raw)
    if lock.get("study") != CONTINUOUS:
        return []
    sha = hashlib.sha256(raw).hexdigest()
    if evidence == "physical":
        grant = json.loads((site / "grant.json").read_bytes())
        if (
            grant["lock"] != sha
            or grant.get("study") != CONTINUOUS
            or grant["path"] != site.resolve().as_posix()
        ):
            raise ValueError("现场批次与原计划不一致")
    p = Program(**lock["program"])
    start = lock.get("continuation", {})
    done = len(start.get("records", []))
    through = start.get("through", 0)
    initial_done = done
    while done < p.total:
        record = site / f"F{done + 1:03}/record.json"
        if not record.is_file():
            break
        row = json.loads(record.read_bytes())
        if (
            not row.get("episode")
            or row["reason"] != "timed"
            or row["evidence"] != evidence
            or (evidence == "physical" and not row.get("opening"))
        ):
            break
        done += 1
    warm = []
    release = start.get("release")
    actor = start.get("sha256", lock["s0"])

    def choice(mode):
        return {
            "mode": mode,
            "source": site.name,
            "source_lock": sha,
            "through": through,
            "completed": done if mode == "resume" else 0,
            "version": p.version_at(through),
            "route": p.route,
            "total": p.total,
            "release": release,
            "sha256": actor,
            "base_epoch": p.base_epoch,
        }

    while through + GROUP <= done:
        next_n = through + GROUP
        label = p.version_at(next_n)
        folder = site / "training" / label
        file = folder / "release.json"
        if not file.is_file():
            break
        data = file.read_bytes()
        doc = json.loads(data)
        if (
            doc["evidence"] != evidence
            or doc["study"] != CONTINUOUS
            or doc["lock"] != sha
            or doc["route"] != p.route
            or doc["version"] != label
            or doc["parent"] != actor
            or doc["previous"] != release
            or not (folder / "candidate.pt").is_file()
        ):
            raise ValueError("权重发布链与现场记录不一致")
        through = next_n
        actor = doc["sha256"]
        release = hashlib.sha256(data).hexdigest()
        warm.append(choice("weights"))
    if done - through > GROUP:
        raise ValueError("中间更新回执缺失")
    result = list(reversed(warm))
    if done and (done > initial_done or warm) and (done < p.total or done - through == GROUP):
        result.insert(0, choice("resume"))
    return result


def list_sources(field):
    result = []
    for grant in sorted(field.glob("*/grant.json"), reverse=True):
        try:
            result.extend(choices_for(grant.parent))
        except (OSError, ValueError, TypeError, KeyError, AttributeError):
            continue
    return result
