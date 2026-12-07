"""Measure the indexed decoding/CPU portion of a real microbatch, without creating a model."""
import argparse
import json
import os
import platform
import time
from pathlib import Path

import numpy as np
import torch
from lerobot.configs.train import TrainPipelineConfig
from lerobot.datasets.factory import make_train_eval_datasets
from lerobot.policies.pi0.configuration_pi0 import PI0Config  # registers pi0
from lerobot.utils.collate import lerobot_collate_fn

parser = argparse.ArgumentParser()
parser.add_argument("config")
parser.add_argument("output",type=Path)
args=parser.parse_args()
cfg=TrainPipelineConfig.from_pretrained(args.config,cli_args=[])
assert isinstance(cfg.policy, PI0Config)
torch.set_num_threads(1)
train,_=make_train_eval_datasets(cfg)
rng=np.random.default_rng(417)
chosen=rng.choice(len(train), size=(13,2), replace=False)
times=[]
for row in chosen:
    start=time.perf_counter()
    batch=lerobot_collate_fn([train[int(i)] for i in row])
    times.append(time.perf_counter()-start)
    assert batch["action"].shape == (2,50,6)
args.output.write_text(json.dumps(dict(host=platform.node(), threads=1, micro_batch=2, seed=417,
    measured_path="indexed video decoding, dataset action read and CPU collation only",
    cold_seconds=times[0], warm_seconds=times[1:], median=float(np.median(times[1:])),
    p95=float(np.quantile(times[1:],.95)), sample_ids=chosen.tolist()), indent=2)+"\n")

