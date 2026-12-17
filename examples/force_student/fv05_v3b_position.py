"""One site-directed, outward-only B positioning. No grip, training or implicit recovery."""

from __future__ import annotations

import argparse
import time

import torch
from fv04_bench import revision
from fv04_regrasp import exclusive, local_read, pin_sources, stop_pending, unchanged
from fv04_unload import config, run_motion, test_move, verify_return
from fv05_v3b_screen import CAL_ROOT, DESKTOP, external_stop, settings_check
from fv05_v3b_supervised import Supervisor

from lerobot.force_rl.fv05_v3b.common import read, sha
from lerobot.force_student.fv04_station import check_return_read
from lerobot.force_student.fv05_screen import LIMITS, SETTINGS
from lerobot.force_student.fv05_screen_position import (
    BASE,
    COMMAND,
    DIRECTION,
    OBSERVATION,
    OPTIONS,
    POSE,
    prior,
    state_at_b,
)


def rehearse():
    prior()
    settings_check()
    version = revision()
    unchanged(version)
    case = (POSE, 0.153, 0.275, 0.04)
    result = test_move(DESKTOP, CAL_ROOT, BASE / "mock", case, **OPTIONS)
    if not result["valid"] or result["physical"] or result["code"] != version:
        raise ValueError("Rehearsal failed")
    print("Disconnected B outward rehearsal verified", flush=True)


def execute(supervisor):
    prior()
    settings_check()
    version = revision()
    unchanged(version)
    probe, _ = pin_sources(DESKTOP, CAL_ROOT)
    practice = BASE / "mock/return.json"
    rehearsal = read(practice)
    if not rehearsal["valid"] or rehearsal["physical"] or rehearsal["code"] != version:
        raise ValueError("Missing verified B position rehearsal")
    site = BASE / "B"
    dest = site / "opening-01"
    site.mkdir(exist_ok=False)
    dest.mkdir(exist_ok=False)
    live = supervisor.channel(site)
    supervisor.notify("B 瓶 · 只读核对", "确认七轴失能，核对当前夹角与双指力。请勿触碰。")
    request = {
        "trigger": COMMAND,
        "direction": DIRECTION,
        "observation": OBSERVATION,
        "code": version,
        "when": time.perf_counter_ns(),
        "rehearsal": sha(practice),
    }
    exclusive(dest / "request.json", request)
    stop_pending(BASE, site, live)
    before, _ = local_read(probe, DESKTOP, dest / "unload-before.json")
    state = state_at_b(before)
    cfg, move, profile = config(DESKTOP, CAL_ROOT, dest, state["deg"], physical=True, **OPTIONS)
    exclusive(dest / "profile.json", profile)
    exclusive(
        dest / "bound.json",
        {
            "request": sha(dest / "request.json"),
            "before": sha(dest / "unload-before.json"),
            "profile": sha(dest / "profile.json"),
        },
    )
    stop_pending(BASE, site, live)
    supervisor.notify("B 瓶 · 仅向外定位", "第七轴向外至 −255°，20°/秒。请保持监护。")
    result = run_motion(cfg, move, live, dest)
    if not result["released"] or not (result["shutdown"] or {}).get("transport_closed"):
        raise RuntimeError("未确认通信关闭")
    supervisor.notify("B 瓶 · 核验开位", "独立只读核对七轴失能、角度和双指空载。仍请勿触碰。")
    post, _ = local_read(probe, DESKTOP, dest / "unload-after.json")
    ended = check_return_read(post, SETTINGS, ending=True, goal_deg=LIMITS["goal_deg"])
    disposition = result["shutdown"]["fault_disposition"]
    if (
        external_stop(live)
        or not result["valid"]
        or not result["physical"]
        or not disposition["disabled_feedback_observed"]
        or disposition.get("error")
        or disposition["reason"] != "fv04_open_position_reached"
        or not (dest / "owner-claimed.json").exists()
        or any(result[k] != v for k, v in verify_return(dest / "trace", move, True).items())
    ):
        raise RuntimeError("未确认单次向外回开")
    supervisor.guard()
    data = {
        "state": ended,
        "before": state,
        "scope": DIRECTION,
        "submitted": result["submitted"],
        "files": {f.name: sha(f) for f in dest.glob("*.json")},
        "message": f"实测 {ended['deg']:.2f}°，均力 {ended['mean_N']:.4f} N。保持 B 瓶原位，等待自动采集。",
    }
    exclusive(dest / "closed.json", data)
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("mock", "position"))
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.action == "mock":
        rehearse()
    else:
        Supervisor(BASE).display("B 瓶  ·  独立向外定位  ·  无需点击", execute)
