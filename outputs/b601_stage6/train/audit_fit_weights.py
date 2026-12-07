"""Compare saved delta bytes on the cluster CPU to the verified dtype-matched base tensor digests."""
import hashlib
import json
from pathlib import Path


def main():
    root=Path.home()/"work/force-vla/runs/b601-stage6-20261202"
    evidence={}
    for mode in ("single","six"):
        out=root/"training"/mode/"diagnostics"
        for step in (300,500):
            score=json.loads((out/f"step_{step:06d}"/"score.json").read_text())["delta"]
            path=out/score["file"]
            with path.open("rb") as f:
                prefix=f.read(8); raw=f.read(int.from_bytes(prefix,"little"));header=json.loads(raw)
                offset=f.tell(); whole=hashlib.sha256(prefix+raw); values={}
                meta=header.pop("__metadata__")
                assert meta["mode"]==mode and meta["step"]==str(step) and meta["base_fp"]==score["base_parameter_sha"]
                for name,t in sorted(header.items(),key=lambda x:x[1]["data_offsets"][0]):
                    lo,hi=t["data_offsets"]
                    assert offset+lo==f.tell()
                    h=hashlib.sha256()
                    remaining=hi-lo
                    while remaining:
                        b=f.read(min(4*1024*1024,remaining));assert b
                        whole.update(b);h.update(b);remaining-=len(b)
                    values[name]={"sha":h.hexdigest(),"dtype":t["dtype"]}
                assert not f.read(1)
            assert whole.hexdigest()==score["sha256"] and len(values)==score["tensor_count"]
            evidence[f"{mode}_{step}"]={"file":str(path),"file_bytes":path.stat().st_size,
              "sha256":whole.hexdigest(),"metadata":meta,"tensors":values}
    print(json.dumps(evidence))


if __name__=="__main__":main()

