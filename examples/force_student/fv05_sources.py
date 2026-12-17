"""List local FV05 starting points. Model loading and the full evidence checks run in the worker."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from lerobot.force_rl.fv05_continuous import CONTINUOUS, GROUP, Program


def interrupted_hold(number, closed, score):
    """Explain the recorded decision without authorizing a return or changing the score."""
    reason = "保持过程未通过核验"
    if closed["operator_stop"]:
        reason = "收到停止请求"
    elif not closed["closed"]:
        reason = "失能或设备连接关闭未确认"
    elif score.get("within_window_fault") and any(
        "gripper: TimeoutError: B601 read has less than one millisecond remaining" in str(failure)
        for failure in score.get("failures", ())
    ):
        reason = "夹爪指令反馈超时，B601 剩余读取时间不足 1 ms，执行结果未确认"
    elif score.get("intervention") or score.get("within_window_fault"):
        reason = "保持期间出现干预或故障"
    elif score.get("status") == "incomplete":
        limit = score["window"]["max_gap_ns"]
        metrics = max((score["primary"], score["diagnostic"]), key=lambda m: m.get("longest_gap_ns") or 0)
        gap = metrics.get("longest_gap_ns") or 0
        if gap > limit:
            stage = next(
                (
                    f"第 {i} 段"
                    for i, part in enumerate(metrics.get("segments", []), 1)
                    if part.get("longest_gap_ns") == gap
                ),
                "",
            )
            reason = f"{stage}有效测力最大间隔 {gap / 1e6:.4f} ms，超过 {limit / 1e6:g} ms"
    force = closed.get("after_N")
    reading = f"停后记录均力 {force:.2f} N。" if isinstance(force, (int, float)) else ""
    return f"第 {number} 抓{reason}，未执行回开。{reading}请现场确认卸载后再启动。"


def resume_warning(site, number):
    """Read the previous attempt only, including runs saved before detailed fault reporting."""
    folder = site / f"F{number:03}"
    if not (folder / "interrupted.json").is_file():
        return ""
    try:
        closed = json.loads((folder / "closed.json").read_bytes())
        run = json.loads((folder / "physical-01/execution.json").read_bytes())
        if not closed["reviewed"] and not (folder / "opening-01").exists():
            return interrupted_hold(number, closed, run["score"])
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        pass
    return f"第 {number} 抓曾中断，请现场确认卸载后再启动。"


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
    if done and (done > initial_done or warm):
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
