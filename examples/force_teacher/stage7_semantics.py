"""Train and verify the frozen-backbone stage-seven semantic and intent readouts."""

import argparse

import torch
from stage7_semantic_experiment.assets import OUT, pack_text, pack_visual


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=["text", "visual", "fit", "score"])
    parser.add_argument("--out", type=type(OUT), default=OUT)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    args = parser.parse_args()
    torch.set_num_threads(3)
    args.out.mkdir(parents=True, exist_ok=True)
    if args.step == "text":
        pack_text(args.out, args.device)
    elif args.step == "visual":
        pack_visual(args.out)
    else:
        from stage7_semantic_experiment.training import fit, score

        (fit if args.step == "fit" else score)(args.out)


if __name__ == "__main__":
    main()
