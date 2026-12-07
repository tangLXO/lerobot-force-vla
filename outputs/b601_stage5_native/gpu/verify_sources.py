"""Compare the GPU-tested modules and final training sources, ignoring whitespace."""
import ast
import hashlib
import json
from pathlib import Path

base=Path.cwd()
tests=[
    ("configs/default.py",None), ("datasets/teacher_pilot.py",None),("datasets/teacher_action_view.py",None),
    ("policies/factory.py",None),("policies/pi0/configuration_pi0.py",None),
    ("policies/pi0/modeling_pi0.py",None),("policies/pi0/processor_pi0.py",None),
    ("scripts/lerobot_train.py","_preprocess_dataset_batch"),
]
records={}
for rel,symbol in tests:
    hashes=[]
    for name in ("source","training-source"):
        path=base/name/"src"/"lerobot"/rel
        node=ast.parse(path.read_text(encoding="utf8"))
        if symbol:
            node=next(n for n in node.body if getattr(n,"name",None)==symbol)
        hashes.append(hashlib.sha256(ast.dump(node,include_attributes=False).encode()).hexdigest())
    records[rel+(f"::{symbol}" if symbol else "")]=hashes
print(json.dumps(records,indent=2))
assert all(v[0]==v[1] for v in records.values())

