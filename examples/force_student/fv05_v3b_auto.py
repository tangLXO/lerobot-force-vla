"""Run one authorized fixed-bottle screen, never cross a bottle boundary or retry an attempt."""

from __future__ import annotations

import argparse
import time
import uuid

import torch
from fv04_regrasp import exclusive
from fv04_unload import review_opening
from fv05_v3b_screen import cycle, prepare, summarize, verify_ready
from fv05_v3b_supervised import Supervisor

from lerobot.force_rl.fv05_v3b.common import read, sha
from lerobot.force_student.fv04_station import digest, opening_manifest
from lerobot.force_student.fv05_screen import LIMITS, PURPOSE, check_batch
from lerobot.force_student.fv05_screen_fixed import (
    FIXED,
    SLOTS,
    block_path,
    check_origin,
    checked_previous,
    prior_hash,
)


def enroll_block(base, slot, lock):
    directive = read(base / "direction.json")
    if (
        any(base.glob("V3B-*"))
        or any((base / f).exists() for f in ("onsite.json", "completed.json", "fault.json", "STOP"))
        or not 0 < time.perf_counter_ns() - directive["issued_ns"] < 300_000_000_000
    ):
        raise ValueError("Stopped, started or expired block")
    batch = {
        "purpose": PURPOSE,
        "mode": FIXED,
        "path": base.resolve().as_posix(),
        "authority_id": uuid.uuid4().hex,
        "code": lock["code"],
        "through": 24,
        "lock": sha(base / "lock.json"),
        "direction": sha(base / "direction.json"),
        "fixed_slot": slot,
        "numbers": list(SLOTS[slot]),
        "origin": check_origin(slot),
        "authorization_source": directive["user_instruction"],
        "opening_authorization": "同一瓶固定摆位，每抓正常定时结束并确认失能后，单次受监护向外回到 −255°。",
        "opening_rehearsal": sha(base / "opening.json"),
    }
    check_batch(base, batch, lock)
    exclusive(base / "onsite.json", batch)
    return batch


def scheduled(base, batch, lock, index):
    check_batch(base, batch, lock)
    numbers = batch["numbers"]
    item = lock["order"][numbers[index] - 1]
    if {d.name for d in base.glob("V3B-*")} != {f"V3B-{n:02}" for n in numbers[:index]}:
        raise ValueError("Different active station")
    checked_previous(base, batch, lock, index)
    return {
        "decision": FIXED,
        "site": base.resolve().as_posix(),
        "id": uuid.uuid4().hex,
        "item": item,
        "ordinal": index + 1,
        "batch_sha256": digest(batch),
        "direction": batch["direction"],
        "safety_confirmed": True,
        "role": item["plan"]["role"],
        "previous": prior_hash(base, batch, index),
        "repositioned": False,
        "return_limits": LIMITS,
        "one_monitored_return": True,
        "when": time.perf_counter_ns(),
    }


def block(supervisor, slot):
    base = supervisor.base
    lock = verify_ready(base)
    batch = enroll_block(base, slot, lock)
    return run_slots(supervisor, base, slot, lock, batch)


def run_slots(supervisor, base, slot, lock, batch):
    total = len(batch["numbers"])
    try:
        for index in range(total):
            supervisor.guard()
            decision = scheduled(base, batch, lock, index)
            item = decision["item"]
            site = base / item["station"]
            version = item["plan"].get("version")
            stage = (
                "学习采集"
                if item["plan"]["role"] == "learning"
                else {"parent": "原版复测", "child": "更新版复测"}.get(version, item["method"])
            )
            label = f"{slot} 瓶 {index + 1}/{total}  ·  {stage}  ·  {item['target_N']:g} N"

            def notify(title, message, label=label):
                phase = {"read": "回开前核验", "active": "向外回开", "post": "核验空载"}.get(title, title)
                supervisor.notify(label + "  ·  " + phase, message)

            notify("冻结权重", "本组原位自动采集，全程请勿触碰。")
            metrics = cycle(base, lock, decision, supervisor.channel, notify)
            supervisor.guard()
            if not metrics["window"] or metrics["contact_loss"] or not metrics["verified_student_writes"]:
                raise RuntimeError("未通过计分窗或反馈复核")
            exclusive(
                site / "reviewed.json",
                {
                    "source": "independent_disabled_and_unloaded_read",
                    "operator_observation": None,
                    "prior": decision["previous"],
                    "closed_sha256": sha(site / "closed.json"),
                    "metrics_sha256": sha(site / "metrics.json"),
                    "opening_sha256": opening_manifest(site),
                    "checked_ns": time.perf_counter_ns(),
                },
            )
            review_opening(site)
            checked_previous(base, batch, lock, index + 1)
            supervisor.guard()
            notify("回开完成", f"双指空载均力 {metrics['unloaded_N']:.4f} N。保持本瓶原位。")
            summarize(base)
    except BaseException:
        supervisor.stop()
        raise
    finally:
        progress = summarize(base)
    if progress["machine_checked_unloaded"] != total or progress["windows"] != total:
        raise ValueError("Incomplete final block ledger")
    return {
        "slot": slot,
        "n": total,
        "progress": progress,
        "last": sha(site / "reviewed.json"),
        "message": f"{slot} 瓶 {total} 抓已结束。末次已核实开位、失能、双指空载。本组不再动作。",
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("prepare", "collect"))
    parser.add_argument("slot", choices=("A", "B"))
    args = parser.parse_args()
    torch.set_num_threads(1)
    base = block_path(args.slot)
    if args.action == "prepare":
        prepare(base, fixed=True)
    else:
        Supervisor(base).display(
            f"{args.slot} 瓶  ·  固定摆位  ·  S0 / v3b 自动筛选", lambda s: block(s, args.slot)
        )


if __name__ == "__main__":
    main()
