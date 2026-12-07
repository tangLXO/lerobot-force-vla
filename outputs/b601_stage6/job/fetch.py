"""Fetch small Stage 6 receipts and verify archive digest before unpacking."""
import argparse
import hashlib
from pathlib import Path
import subprocess
import tarfile
import tempfile

ROOT = Path(__file__).resolve().parents[1]
REMOTE = "work/force-vla/runs/b601-stage6-20261202"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=["fit", "extend", "noise"])
    args = parser.parse_args()
    paths = ["job/jobids.tsv", "job/slurm-*.log", "source_receipt.json", "stage6_native.patch",
             "locations.json", "single.json", "six.json"]
    modes = ["single", "six"] if args.phase == "fit" else ["extend"]
    if args.phase == "noise":
        paths = ["job/jobids.tsv", "job/slurm-*.log", "multinoise/extension_1000"]
    else:
        paths.extend(f"training/{mode}/diagnostics" for mode in modes)
    name = f"receipts-{args.phase}.tar.gz"
    command = (f"cd ~/{REMOTE} && tar --exclude='*.safetensors' --exclude='*.pyc' "
               f"-czf {name} {' '.join(paths)} && sha256sum {name}")
    digest = subprocess.check_output(["ssh", "-o", "BatchMode=yes", "cluster-login", command],
                                     text=True).split()[0]
    with tempfile.TemporaryDirectory() as folder:
        archive_path = Path(folder) / name
        subprocess.run(["scp", "-q", f"cluster-login:{REMOTE}/{name}", str(archive_path)], check=True)
        with archive_path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                raise ValueError("Archive transfer checksum mismatch")
        with tarfile.open(archive_path) as archive:
            archive.extractall(ROOT, filter="data")
    (ROOT / "job" / (name + ".sha256")).write_text(f"{digest}  {name}\n", encoding="utf-8")
    print(name, digest)


if __name__ == "__main__":
    main()
