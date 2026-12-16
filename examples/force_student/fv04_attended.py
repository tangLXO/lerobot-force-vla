"""Light launcher. The scheduled operations here are entirely in memory. Only the UI accepts local starts."""


def main():
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=["prepare", "returns", "supplement", "check", "attend", "preview"])
    p.add_argument("--desktop", required=True)
    p.add_argument("--frozen", required=True)
    p.add_argument("--site")
    p.add_argument("--station")
    p.add_argument("--mock-workers", type=int, default=1, choices=(1, 2, 3, 4))
    p.add_argument(
        "--fixed-q", action="store_true", help="Offline rehearsal for separately authorized fixed Q segments"
    )
    p.add_argument(
        "--q-layout", choices=("AB", "A"), help="Offline DS42 vs 2/25 budget, never site authority"
    )
    args = p.parse_args()
    if args.mock_workers != 1 and args.command != "prepare":
        p.error("Only offline preparation accepts multiple workers")
    if args.q_layout and args.command != "prepare":
        p.error("The layout is selected only when creating a new offline batch")
    if args.fixed_q and (args.command != "prepare" or args.q_layout != "AB"):
        p.error("Fixed Q requires prepare --q-layout AB")
    from pathlib import Path

    import torch
    from fv04_regrasp import ROOT, add_fixture, check_rehearsal, prepare

    torch.set_num_threads(1)
    root = ROOT / "outputs/fv04"
    desktop, frozen = Path(args.desktop).resolve(), Path(args.frozen).resolve()
    if args.command == "prepare":
        prepare(
            desktop, root, frozen, workers=args.mock_workers, q_layout=args.q_layout, fixed_q=args.fixed_q
        )
    elif args.command == "returns":
        from fv04_unload import rehearse_returns

        rehearse_returns(desktop, root, frozen)
    elif args.command == "check":
        from fv04_observed import read

        from lerobot.force_student.fv04_ds42 import Q_PURPOSE

        rows = check_rehearsal(root, frozen)
        lock = read(frozen / "lock.json")
        if lock["purpose"] == Q_PURPOSE:
            from fv04_q_report import templates, write_results

            if not lock["automatic_regrasp"]:
                templates(frozen, lock)
            write_results(
                frozen / "scores",
                [{**r, "started": True, "physical": False} for r in rows],
                physical=False,
                code=lock["code"],
            )
    elif args.command == "supplement":
        if not args.station:
            p.error("Specify one incomplete rehearsal")
        add_fixture(desktop, root, frozen, args.station)
    elif args.command in ("attend", "preview"):
        if not args.site:
            p.error("A separate site directory is required")
        from fv04_observed import read
        from fv04_regrasp_ui import display

        if (frozen / "lock.json").is_file() and read(frozen / "lock.json").get("automatic_regrasp"):
            p.error("Fixed Q requires the dedicated attended supervisor")

        display(desktop, root, frozen, Path(args.site).resolve(), preview=args.command == "preview")


if __name__ == "__main__":
    main()
