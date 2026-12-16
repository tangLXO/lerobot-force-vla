"""Foreground supervision of one currently authorized fixed-placement object only."""


def main():
    import argparse
    from pathlib import Path

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["check-prior", "preview", "supervise", "release-Q07"])
    p.add_argument("--desktop", required=True, type=Path)
    p.add_argument("--frozen", required=True, type=Path)
    p.add_argument("--site", required=True, type=Path)
    args = p.parse_args()
    import torch
    from fv04_bench import ROOT
    from fv04_cycles import display, first_receipt, interrupted_receipt, prior_six

    torch.set_num_threads(1)
    root = ROOT / "outputs/fv04"
    if args.mode == "check-prior":
        print(
            "Prior actual visits",
            [(q["station"], q["accepted"], q["complete"], q["opening_submitted"]) for q in prior_six(root)],
        )
        v = first_receipt(root)
        previous = interrupted_receipt(root)
        print(
            "Recorded failed post-read",
            previous["station"],
            previous["accepted"],
            previous["opening_submitted"],
        )
        print(
            "One prior independent grip and unload verified",
            v["station"],
            v["accepted"],
            v["opening_submitted"],
        )
        return
    display(
        args.desktop.resolve(),
        root,
        args.frozen.resolve(),
        args.site.resolve(),
        preview=args.mode == "preview",
        release=args.mode == "release-Q07",
    )


if __name__ == "__main__":
    main()
