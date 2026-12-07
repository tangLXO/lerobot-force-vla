"""Repeat the existing read-only check in a fresh evidence directory."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "causal_real_evidence_20261112"))
import readonly_hardware

if __name__ == "__main__":
    readonly_hardware.OUT = HERE
    readonly_hardware.main()
