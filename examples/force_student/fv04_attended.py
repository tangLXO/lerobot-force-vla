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
    args = p.parse_args()
    if args.mock_workers != 1 and args.command != "prepare":
        p.error("Only offline preparation accepts multiple workers")
    from pathlib import Path

    import torch
    from fv04_regrasp import ROOT, add_fixture, check_rehearsal, prepare

    torch.set_num_threads(1)
    root = ROOT / "outputs/fv04"
    desktop, frozen = Path(args.desktop).resolve(), Path(args.frozen).resolve()
    if args.command == "prepare":
        prepare(desktop, root, frozen, workers=args.mock_workers)
    elif args.command == "returns":
        from fv04_unload import rehearse_returns

        rehearse_returns(desktop, root, frozen)
    elif args.command == "check":
        check_rehearsal(root, frozen)
    elif args.command == "supplement":
        if not args.station:
            p.error("Specify one incomplete rehearsal")
        add_fixture(desktop, root, frozen, args.station)
    elif args.command in ("attend", "preview"):
        if not args.site:
            p.error("A separate site directory is required")
        from fv04_regrasp_ui import display

        display(desktop, root, frozen, Path(args.site).resolve(), preview=args.command == "preview")


if __name__ == "__main__":
    main()
