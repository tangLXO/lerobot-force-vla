"""FV05 supervised, single-route training. This module never reads or moves a device."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

import numpy as np
from fv05_checkpoint import load_start, save_state
from fv05_publish import verified_batch
from fv05_train_v3 import cold_start, receipt

from lerobot.force_rl.fv05_continuous import CONTINUOUS, GROUP, Program, resolve_actor
from lerobot.force_rl.fv05_learning_v3 import Options, Trainer, replay_masks
from lerobot.force_rl.fv05_release import bound, read_json
from lerobot.force_rl.fv05_reward import RandomUtility
from lerobot.force_student.fv04 import CONTRACT
from lerobot.force_student.inference import load_inference
from lerobot.force_student.pilot_data import sha256_file


class ContinuousTraining:
    """The same actor, Adam moments, critics, target, temperature and replay live for the entire run."""

    def __init__(self, site: Path, lock, abort, *, evidence):
        self.site = site
        self.lock = lock
        self.abort = abort
        self.require_running()
        self.program = Program(**lock["program"])
        self.route = self.program.route
        self.evidence = evidence
        self.lock_sha = sha256_file(site / "lock.json")
        if (
            read_json(site / "lock.json") != lock
            or lock["study"] != CONTINUOUS
            or evidence not in ("mock", "physical")
            or set(lock["configs"]) != {self.route}
        ):
            raise ValueError("Unbound training plan")
        self.inputs = site / "inputs"
        bound(self.inputs / "S0.pt", lock["s0"])
        bound(self.inputs / "retention.npz", lock["retention"])
        opts = Options(**lock["configs"][self.route])
        if opts.route != self.route or opts.shuffle or opts.equal or opts.reward != "v3a":
            raise ValueError("Wrong route or offline control variant")
        self.learner = Trainer(self.inputs, opts, source=evidence)
        self.records = []
        self.updates = []
        self.previous = None
        self.last_used = None
        self.last_release = "S0"
        self.pending = []
        start = lock.get("continuation")
        if start:
            if start["evidence"] != evidence or start["version"] != self.program.version_at(start["through"]):
                raise ValueError("断点与当前训练来源不一致")
            self.pending = load_start(site, lock, self.learner)
            self.records = list(start["records"])
            self.previous = start["release"]
            self.last_release = start["version"]
            if self.records:
                self.last_used = self.program.slot(len(self.records)).version
        elif self.program.base_epoch:
            raise ValueError("缺少指定起始权重")

    def require_running(self):
        if self.abort.is_set() or (self.site / "STOP").exists() or not self.site.is_dir():
            raise InterruptedError("已停止，本批不再训练或切换权重。")

    def accept(self, slot, record):
        """Retain the receipt only after the caller has verified the actual unload."""
        self.require_running()
        n = len(self.records) + 1
        directory = self.site / f"F{n:03}"
        if (
            slot != self.program.slot(n)
            or slot.version != self.last_release
            or record["slot"] != asdict(slot)
            or record["evidence"] != self.evidence
            or record["reason"] != "timed"
            or not record.get("episode")
            or read_json(directory / "record.json") != record
        ):
            raise ValueError("本抓记录、版本或训练分路不一致")
        audit = read_json(bound(directory / "audit.json", record["audit"]))
        if (
            audit["version"] != slot.version
            or audit["parent"] != self.learner.parent
            or not audit["complete"]
            or audit["intervention"]
            or audit["actual_end"] != "timed"
            or (self.evidence == "physical" and (not record.get("opening") or not audit["unloaded"]))
        ):
            raise ValueError("本抓实际运行权重或完成状态不一致")
        self.records.append(sha256_file(directory / "record.json"))
        self.last_used = slot.version
        return audit

    def _progress(self, n, total):
        self.require_running()
        print(f"正在训练 {self.program.version_at(len(self.records))}　{n}/{total}", flush=True)

    def update(self):
        """Publish an immutable release only after a successful optimizer step and exact reload."""
        self.require_running()
        n = len(self.records)
        if not n or n % GROUP or n != self.learner.version + GROUP:
            raise ValueError("新一组须含四个不同的完整抓次")
        bound(self.site / "lock.json", self.lock_sha)
        slots = [self.program.slot(i) for i in range(n - GROUP + 1, n + 1)]
        expected_path, version = resolve_actor(self.site, self.lock, slots[0], evidence=self.evidence)
        parent = self.learner.parent
        bound(expected_path, parent)
        carried = len(self.pending)
        eps, missing, sources = verified_batch(self.site, slots[carried:], self.evidence)
        if carried:
            eps = self.pending + eps
            sources.update({f"F{s.number:03}": self.records[s.number - 1] for s in slots[:carried]})
        if (
            missing
            or len(eps) != GROUP
            or version != self.last_release
            or sources != {f"F{s.number:03}": self.records[s.number - 1] for s in slots}
            or any(
                e.parent != parent
                or e.version != self.program.base_epoch + n - GROUP
                or e.end_reason != "timed"
                for e in eps
            )
        ):
            raise ValueError("同组抓次、权重、来源或回执不一致")
        if any(
            e.bursts != self.program.events(s.number)
            or e.burst_budget_deg != (self.program.bursts or {}).get("budget_deg")
            for s, e in zip(slots, eps, strict=True)
        ):
            raise ValueError("实录探针时间表、幅度、拍数或方向与已确认的计划不符")
        if self.program.random is not None:
            for slot, episode in zip(slots, eps, strict=True):
                planned = self.program.cycle(slot.number)
                u = episode.utility
                if (
                    not isinstance(u, RandomUtility)
                    or not np.array_equal(u.goals, planned.goals)
                    or not np.array_equal(u.dwell_s, planned.dwell_s)
                    or u.probe != planned.probe_stage
                ):
                    raise ValueError("实录目标力、各段时长或探针阶段与本批计划不符")
        new_version = self.program.version_at(n)
        folder = self.site / "training" / new_version
        folder.mkdir(parents=True, exist_ok=False)
        print(f"正在更新 {version} → {new_version}，当前组 {n - 3}–{n} 抓。", flush=True)
        before = self.learner.rank(eps) if version != "S0" else cold_start(self.learner, self.inputs, eps)
        self.require_running()
        stats = self.learner.fit(eps, self._progress)
        report = {
            "previous": version,
            "parent": parent,
            "before_replay": before,
            "sources": sources,
            "version": new_version,
            "cumulative_actor": self.learner.a_steps,
            "cumulative_q": self.learner.q_steps,
            "config": asdict(self.learner.options),
            **stats,
        }
        receipt(folder / "update.json", report)
        self.require_running()
        if not stats["actor_steps"] or not any(m["changed"] for m in stats["change"].values()):
            raise RuntimeError(f"本组没有有效策略更新，停止本批。请查看 {folder / 'update.json'}")
        if self.route == "A":
            np.savez_compressed(
                folder / "masks.npz", **replay_masks(self.learner.experience, self.learner.options.scope)
            )
        x = np.concatenate([e.x for e in eps])
        sha = self.learner.save_candidate(
            folder, x, continuous_lock=self.lock_sha, base_epoch=self.program.base_epoch
        )
        model = load_inference(bound(folder / "candidate.pt", sha), history_contract=CONTRACT)
        predicted = model.net.predict(x)
        expected = self.learner.deployment().predict(x)
        old = self.learner.deployment(previous=True).predict(x)
        changed = int(np.count_nonzero(predicted != old))
        if (
            not changed
            or not np.isfinite(predicted).all()
            or not np.array_equal(expected, predicted)
            or model.identity["sha256"] != sha
            or model.origin["parent"] != parent
            or model.origin["continuous_study"] != CONTINUOUS
            or model.origin["lock_sha256"] != self.lock_sha
        ):
            raise RuntimeError("重载验证失败或实际输出未更新，停止本批。")
        self.require_running()
        trainer_sha = save_state(folder / "trainer.pt", self.learner, self.records)
        detail = {
            "trainer_sha256": trainer_sha,
            "study": CONTINUOUS,
            "version": new_version,
            "parent": parent,
            "route": self.route,
            "sha256": sha,
            "lock": self.lock_sha,
            "previous": self.previous,
            "sources": sources,
            "uids": [e.uid for e in eps],
            "update_sha256": sha256_file(folder / "update.json"),
            "actor_steps": stats["actor_steps"],
            "q_steps": stats["q_steps"],
            "cumulative_actor": self.learner.a_steps,
            "cumulative_q": self.learner.q_steps,
            "changed_outputs": changed,
            "reload_max_deg": 0.0,
            "evidence": self.evidence,
        }
        self.require_running()
        receipt(folder / "release.json", detail)
        self.pending = []
        self.last_release = new_version
        self.previous = sha256_file(folder / "release.json")
        self.updates.append(detail)
        if n < self.program.total:
            path, selected = resolve_actor(
                self.site, self.lock, self.program.slot(n + 1), evidence=self.evidence
            )
            if selected != new_version or sha256_file(path) != sha:
                raise ValueError("下一抓版本未匹配，停止本批。")
            message = f"第 {n + 1} 抓将使用新权重"
        else:
            message = "已达设定抓数，末版保存后结束"
        print(f"已更新 {new_version}　SHA-256 {sha[:12]}　{message}。", flush=True)
        return detail

    def summary(self):
        """Distinguish the final saved policy from the last one used for a completed grasp."""
        return {
            "study": CONTINUOUS,
            "program": asdict(self.program),
            "evidence": self.evidence,
            "completed": len(self.records),
            "inherited": len(self.lock.get("continuation", {}).get("records", [])),
            "start_version": self.lock.get("continuation", {}).get("version", "S0"),
            "tail": len(self.records) % GROUP,
            "updates": self.updates,
            "last_version": self.last_release,
            "last_used": self.last_used,
            "deployed": self.last_used not in (None, "S0") and self.evidence == "physical",
        }
