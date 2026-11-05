"""Check actual forward, backward and optimizer execution on the selected device."""

import argparse
import json
import platform
from importlib.metadata import version
from pathlib import Path

import torch

from .cache import write_json
from .data import FEATURES
from .model import ForceStudent, resolve_device


def main():
    """Check both networks and report actual peak CUDA allocation."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    device = resolve_device(args.device)
    cuda = device.type == "cuda"
    report = {
        "python": platform.python_version(),
        "torch": str(torch.__version__),
        "torchvision": version("torchvision"),
        "cuda_build": torch.version.cuda,
        "device": str(device),
        "gpu": torch.cuda.get_device_name(device) if cuda else None,
        "compute_capability": torch.cuda.get_device_capability(device) if cuda else None,
        "models": {},
    }
    for model_type, history in (("mlp", 1), ("gru", 20)):
        if cuda:
            torch.cuda.reset_peak_memory_stats(device)
        model = ForceStudent(model_type).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        inputs = torch.randn(128, history, len(FEATURES) + 1, device=device)
        loss = model(inputs).square().mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        report["models"][model_type] = {
            "forward_backward_optimizer": True,
            "loss": loss.item(),
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(device) if cuda else None,
            "parameters": sum(param.numel() for param in model.parameters()),
        }
        del model, optimizer, inputs, loss
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        write_json(args.output, report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
