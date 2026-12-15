"""Exact candidate identities for the separately approved supported tests. No environment or device access."""

from fv04_evaluate import checkpoint

from lerobot.force_student.fv04 import CONTRACT, NORMALIZATION, RELATIVE
from lerobot.force_student.inference import load_inference

PILOT = "pilot"
SYNTHETIC = "open_fixed"
MODERATE = "open_b"
SIMULATED = (SYNTHETIC, MODERATE)
PROFILES = {
    PILOT: ("main/pilot", NORMALIZATION, "2b41e64b79bdcdff3b2d2b9d05ce4b88eb051c90797ca56afb5db94bf4442b1c"),
    MODERATE: (
        "aligned_clock/aligned/open_b",
        RELATIVE,
        "15e52611dd6aa8d5e80dcb0d3e45fd4ce39da1df28a7aaca6271c4fd49e7eee8",
    ),
    SYNTHETIC: (
        "aligned_clock/aligned/open_fixed",
        RELATIVE,
        "1c83a740934861e29867a9b661061249e2a358358c774b321512a56407766575",
    ),
}


def station_model(root, key):
    """Require the preselected s42 checkpoint, replayed successfully on a separate process."""
    if key not in PROFILES:
        raise ValueError("Unknown station weights")
    folder, scale, expected = PROFILES[key]
    weights, sha = checkpoint(root / folder, "MLP-Summary_s42", "best")
    if sha != expected:
        raise ValueError("Different model than the frozen station candidate")
    net = load_inference(weights, history_contract=CONTRACT)
    if (
        net.identity["sha256"] != sha
        or net.identity["method"] != "MLP-Summary"
        or net.origin["source"] != key
        or net.origin["epoch"] != (100 if key == MODERATE else 40)
        or net.origin["seed"] != 42
        or net.identity["normalization"] != scale
    ):
        raise ValueError("Wrong checkpoint, source or units for station")
    return weights, sha, net
