"""A single, fixed-grasp training lineage. Scheduling is separate from device authorization."""

from __future__ import annotations

import math
from bisect import bisect_right
from dataclasses import dataclass
from decimal import Decimal
from itertools import accumulate, pairwise
from random import Random

from . import fv05_bursts
from .fv05_plan import Slot

CONTINUOUS = "fv05.b23.continuous.v3a"
ROLE = "v3a连续训练"
GROUP = 4
PROBES = ("build", "step", "return_step", "hold")
RANDOM = "fv05.random.paired.v3a"
NS = 1_000_000_000
# Post-grasp force coverage only. Older saved episodes had no explicit gap field.
LEGACY_FORCE_GAP_NS = 10_000_000
CONTINUOUS_FORCE_GAP_NS = 15_000_000
DEFAULT_START_DEG = -252.0
MAX_RETURN_DEG = 50.0
DEFAULT_RETURN_TIMEOUT_S = 3.5


def return_motion(max_travel_deg, max_seconds):
    """Validate a foreground choice for normal outward returns, never first positioning."""
    if not _number(max_travel_deg) or not 1 < max_travel_deg <= MAX_RETURN_DEG:
        raise ValueError("回开行程上限须大于 1° 且不超过 50°")
    minimum = max_travel_deg / 20.0
    if not _number(max_seconds) or not math.isfinite(max_seconds * NS) or max_seconds <= minimum:
        raise ValueError(f"回开超时须大于 {minimum:g} 秒，才能按 20°/秒覆盖所设行程")
    return {"max_travel_deg": max_travel_deg, "max_seconds": max_seconds}


def return_stroke(goal):
    """Extend only the open end of the old -252 to -226 range, within the two-second budget."""
    # Reserve 0.5 s for startup and settling plus 1 degree for the readback tolerance.
    return min(20.0 * (2.0 - 0.5) - 1.0, 26.0 + max(0.0, DEFAULT_START_DEG - goal))


def _number(x):
    return type(x) in (int, float) and math.isfinite(x) and x > 0


def _deadlines(seconds):
    if not isinstance(seconds, list) or not seconds or any(not _number(v) or v < 3 for v in seconds):
        raise ValueError("请填写各段时长，每段至少 3 秒，以保留 v3a 评分窗。")
    if sum(seconds) > 2**62 / NS:
        raise ValueError("计划时长超出计时范围")
    return tuple(accumulate(round(v * NS) for v in seconds))


@dataclass(frozen=True)
class RandomCycle:
    """One concrete paired target schedule. Keep JSON round trips lossless."""

    goals: list[float]
    dwell_s: list[float]
    probe: str
    protocol: str = RANDOM

    def __post_init__(self):
        """Validate a whole schedule before any decision can address a stage."""
        deadlines = _deadlines(self.dwell_s)
        if (
            self.protocol != RANDOM
            or not isinstance(self.goals, list)
            or len(self.goals) != len(deadlines)
            or any(not _number(g) for g in self.goals)
            or any(a == b for a, b in pairwise(self.goals))
            or self.probe not in PROBES
            or (len(deadlines) == 1 and self.probe in ("step", "return_step"))
        ):
            raise ValueError("单段只可使用首触建力或稳态探针，连续两段目标必须不同。")
        object.__setattr__(self, "goals", list(self.goals))
        object.__setattr__(self, "dwell_s", list(self.dwell_s))
        object.__setattr__(self, "_deadlines", deadlines)

    @property
    def initial(self):
        """Target used when registering the grasp."""
        return self.goals[0]

    @property
    def deadlines_ns(self):
        """Nominal times relative to contact, including the final stop."""
        return self._deadlines

    @property
    def duration_ns(self):
        """Time from contact to the final stop."""
        return self.deadlines_ns[-1]

    @property
    def probe_stage(self):
        """Zero-based index of the single selected intervention."""
        return {"build": 0, "step": 1, "return_step": len(self.goals) - 1, "hold": len(self.goals) - 1}[
            self.probe
        ]

    def stage(self, elapsed_ns):
        """Only targets whose scheduled start has arrived may be selected."""
        if not 0 <= elapsed_ns < self.duration_ns:
            raise ValueError("Outside the registered contact interval")
        return bisect_right(self.deadlines_ns, elapsed_ns)

    def at(self, stage):
        """Return the positive setpoint of one active stage."""
        if not 0 <= stage < len(self.goals):
            raise ValueError("Invalid target stage")
        return self.goals[stage]

    def direction(self, stage):
        """Use the direction of the step for the probe trigger."""
        return 1 if stage == 0 or self.at(stage) > self.at(stage - 1) else -1


def _grid(spec):
    if (
        not isinstance(spec, dict)
        or set(spec) != {"min_n", "max_n", "step_n", "dwell_s", "seed", "max_jump_n"}
        or type(spec["seed"]) is not int
        or not 0 <= spec["seed"] < 2**32
    ):
        raise ValueError("随机参数不完整，种子须为 0 到 4294967295 的整数。")
    _deadlines(spec["dwell_s"])
    raw = [spec[key] for key in ("min_n", "max_n", "step_n", "max_jump_n")]
    if not all(_number(v) for v in raw):
        raise ValueError("目标范围、步长、最大跳幅必须为正数。0 N 仅供释放使用。")
    low, high, step, jump = (Decimal(str(x)) for x in raw)
    if low > high or (high - low) % step:
        raise ValueError("上限须不低于下限，力值范围应为步长的整数倍。")
    if len(spec["dwell_s"]) > 1 and (low == high or jump < step):
        raise ValueError("多段至少需要两个力档，最大跳幅不能小于步长。")
    if high != low and step <= high * Decimal("0.00000012"):
        raise ValueError("力值步长过小，79 维输入无法区分相邻力档。")
    return low, step, int((high - low) / step), int(jump / step)


@dataclass(frozen=True)
class Program:
    """One selected route, a user-sized budget and two predeclared opposite-sign pairs."""

    total: int
    route: str = "A"
    first: str = "X"
    second: str = "Y"
    probe1: str = "build"
    probe2: str = "build"
    random: dict | None = None
    bursts: dict | None = None
    starts_deg: list[float] | None = None
    base_epoch: int = 0

    def __post_init__(self):
        """Only the registered B23 contact programs are supported on this station."""
        if (
            type(self.total) is not int
            or type(self.base_epoch) is not int
            or self.base_epoch < 0
            or self.base_epoch % GROUP
            or self.total < 1
            or self.route not in ("A", "R")
            or self.first not in ("X", "Y")
            or self.second not in ("X", "Y")
            or self.probe1 not in PROBES
            or self.probe2 not in PROBES
        ):
            raise ValueError("Invalid continuous schedule")
        if self.starts_deg is not None:
            if not isinstance(self.starts_deg, list) or len(self.starts_deg) not in (1, self.total):
                raise ValueError(f"起始开位请填一个统一值，或按抓次填写 {self.total} 个角度")
            if any(type(q) not in (int, float) or not -270.0 < q < 0.0 for q in self.starts_deg):
                raise ValueError("起始开位须在工位软限位 −270° 和 0° 之间，不含端点")
            object.__setattr__(self, "starts_deg", list(self.starts_deg))
        if self.random is not None:
            _grid(self.random)
            if len(self.random["dwell_s"]) == 1 and any(
                p in ("step", "return_step")
                for p in ([self.probe1, self.probe2] if self.total > 2 else [self.probe1])
            ):
                raise ValueError("单段没有换力，请改选首触建力或末段稳态。")
            object.__setattr__(self, "random", {**self.random, "dwell_s": list(self.random["dwell_s"])})
        if self.bursts is not None:
            if self.probe1 != "build" or self.probe2 != "build":
                raise ValueError("随机多探针和单次触发规则不能同时启用。")
            object.__setattr__(self, "bursts", fv05_bursts.validate(self.bursts, self.dwell_s))

    @property
    def dwell_s(self):
        """Nominal durations of the selected force schedule."""
        return self.random["dwell_s"] if self.random is not None else [5, 5, 8]

    def events(self, number):
        """Use the same time, shape and secondary direction for both members of this pair."""
        slot = self.slot(number)
        if self.bursts is None:
            return ()
        return fv05_bursts.draw(self.bursts, self.dwell_s, number, 1 if slot.sign == "+" else -1)

    def burst_total_deg(self):
        """Absolute angular increments for one complete multi-probe grasp."""
        return fv05_bursts.cost(self.bursts) if self.bursts else 0.0

    def exposure(self):
        """Upper envelope only. The signed events are scheduled independently of force error."""
        from .fv05_data import Exposure

        if not self.bursts:
            raise ValueError("The single-probe mode requires an explicit template")
        return Exposure(max(self.bursts["amplitudes"]), max(self.bursts["ticks"]), 650, 0.04, 0.85)

    def _position(self, number):
        if type(number) is not int or not 1 <= number <= self.total:
            raise ValueError("Trial outside the approved schedule")
        return divmod(number - 1, GROUP)

    def start_at(self, number):
        """The independently verified open position for this grasp, in signed motor degrees."""
        self._position(number)
        if self.starts_deg is None:
            return DEFAULT_START_DEG
        return self.starts_deg[0 if len(self.starts_deg) == 1 else number - 1]

    def return_at(self, number):
        """The normal outward return sets up the next grasp. The last restores its own start."""
        self._position(number)
        return self.start_at(min(number + 1, self.total))

    def max_return_stroke(self):
        """Largest return in this batch, excluding a first pose never used as a return."""
        goals = self.starts_deg or [DEFAULT_START_DEG]
        return return_stroke(min(goals[1:] or goals))

    def probe(self, number):
        """Keep both signs of an event in the same stage."""
        _, offset = self._position(number)
        return self.probe1 if offset < 2 else self.probe2

    def cycle(self, number):
        """Derive the sequence from a pair key, independent of preview order and training RNG."""
        self._position(number)
        spec = self.random
        if spec is None:
            raise ValueError("Fixed plans use the original B23 cycle")
        low, step, last, jump = _grid(spec)
        rng = Random(f"{RANDOM}/{spec['seed']}/{(number - 1) // 2}")
        count = len(spec["dwell_s"])
        # As in the four-stage design, cover every available level when it fits.
        # If the grid is wider, sample only reachable neighbors without replacement
        # of the current value. No force outside the approved grid can enter a pair.
        if last + 1 <= count:
            indices = list(range(last + 1))
            if jump >= last:
                rng.shuffle(indices)
            elif rng.randrange(2):
                indices.reverse()
        else:
            indices = [rng.randrange(last + 1)]
        while len(indices) < count:
            i = indices[-1]
            lo, hi = max(0, i - jump), min(last, i + jump)
            pick = rng.randrange(lo, hi)
            indices.append(pick + int(pick >= i))
        if rng.randrange(2):
            indices.reverse()
        return RandomCycle([float(low + j * step) for j in indices], spec["dwell_s"], self.probe(number))

    def version_at(self, through):
        """Keep actor epochs cumulative even when starting a new schedule from existing weights."""
        epoch = self.base_epoch + through
        return f"{self.route}{epoch}" if epoch else "S0"

    def slot(self, number: int) -> Slot:
        """Alternate sign order by pair and group without exposing a future target."""
        group, offset = self._position(number)
        pair = offset // 2
        signs = "+--+" if group % 2 == 0 else "-++-"
        return Slot(
            number,
            group + 1,
            offset + 1,
            ROLE,
            f"G{group + 1}P{pair + 1}-{self.probe(number)}",
            f"pair{(number + 1) // 2}" if self.random is not None else (self.first, self.second)[pair],
            self.route,
            self.version_at(group * GROUP),
            signs[offset],
            self.route,
        )

    def slots(self) -> tuple[Slot, ...]:
        """Return exactly the requested number of opportunities, without padding a partial group."""
        return tuple(self.slot(n) for n in range(1, self.total + 1))


def first_grasp(lock):
    """The first new physical attempt follows only independently closed records."""
    return len(lock.get("continuation", {}).get("records", [])) + 1


def check_resume_total(total, completed, through):
    """The total includes the verified prefix. An unfinished full update needs no new motion."""
    if total < completed or (total == completed and completed - through != GROUP):
        raise ValueError(
            f"已有 {completed} 抓完成，总抓数须大于 {completed}。例如再采 4 抓请填 {completed + 4}。"
        )


def actor_lock(lock, version, current_sha):
    """An imported actor retains the original signed-off plan in its provenance."""
    start = lock.get("continuation")
    return start["actor_lock"] if start and version == start["version"] else current_sha


def resolve_actor(base, lock, slot, *, evidence="physical"):
    """Select the released parent of this group, including any imported starting actor."""
    program = Program(**lock["program"])
    if slot != program.slot(slot.number):
        raise ValueError("Unregistered continuous policy request")
    return resolve_release(base, lock, ((slot.number - 1) // GROUP) * GROUP, evidence=evidence)


def resolve_release(base, lock, through, *, evidence="physical"):
    """Verify the release chain, including the final checkpoint of a completed schedule."""
    from lerobot.force_student.fv04_ds42 import DS_ID
    from lerobot.force_student.pilot_data import sha256_file

    from .fv05_release import bound, read_json

    program = Program(**lock["program"])
    start = lock.get("continuation", {})
    prior = start.get("through", 0)
    prefix = start.get("records", [])
    if (
        lock.get("study") != CONTINUOUS
        or type(through) is not int
        or through % GROUP
        or not 0 <= prior <= through <= program.total
        or (program.base_epoch and not start)
        or (start and (start["evidence"] != evidence or start["version"] != program.version_at(prior)))
        or evidence not in ("mock", "physical")
        or lock["s0"] != DS_ID["sha256"]
    ):
        raise ValueError("Unregistered continuous policy request")
    path = bound(base / "inputs/S0.pt", lock["s0"])
    if not through and not start:
        return path, "S0"
    lock_path = base / "lock.json"
    if read_json(lock_path) != lock:
        raise ValueError("Changed continuous lock")
    lock_sha = sha256_file(lock_path)
    parent = start.get("sha256", lock["s0"])
    previous = start.get("release")
    if start:
        path = bound(base / "inputs/start.pt", parent)
        if through == prior:
            if start["version"] == "S0" and parent != lock["s0"]:
                raise ValueError("Invalid S0 resume")
            return path, start["version"]
    for n in range(prior + GROUP, through + 1, GROUP):
        label = program.version_at(n)
        folder = base / "training" / label
        receipt = folder / "release.json"
        doc = read_json(receipt)
        if (
            doc["study"] != CONTINUOUS
            or doc["lock"] != lock_sha
            or doc["evidence"] != evidence
            or doc["version"] != label
            or doc["route"] != program.route
            or doc["parent"] != parent
            or doc["previous"] != previous
            or doc["actor_steps"] <= 0
            or doc["sha256"] == parent
            or doc["reload_max_deg"] != 0
            or doc["changed_outputs"] <= 0
            or doc["sources"]
            != {
                f"F{i:03}": prefix[i - 1]
                if i <= len(prefix)
                else sha256_file(base / f"F{i:03}" / "record.json")
                for i in range(n - 3, n + 1)
            }
        ):
            raise ValueError("Broken update lineage or different physical records")
        previous = sha256_file(receipt)
        parent = doc["sha256"]
        path = folder / "candidate.pt"
    bound(folder / "update.json", doc["update_sha256"])
    deployed = bound(path, parent)
    from lerobot.force_student.fv04 import load_policy

    _, _, identity = load_policy(deployed)
    if (
        identity.get("continuous_study") != CONTINUOUS
        or identity["lock_sha256"] != lock_sha
        or identity["epoch"] != program.base_epoch + n
        or identity["parent"] != doc["parent"]
        or identity["config"] != lock["configs"][program.route]
        or identity["s0"] != lock["s0"]
        or identity["evidence"] != f"v3a_{evidence}_replay"
        or identity["updates"] != doc["cumulative_actor"]
        or identity["training_uids"][-GROUP:] != doc["uids"]
        or identity["behavior_parents"][-GROUP:] != [doc["parent"]] * GROUP
    ):
        raise ValueError("Wrong model, training scope or parent in continuous checkpoint")
    return deployed, program.version_at(through)
