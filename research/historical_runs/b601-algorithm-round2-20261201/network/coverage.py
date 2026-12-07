"""Counterfactual schedule with unchanged observation timestamps and measured RPC durations.

No Owner settings or deployed policy are changed. Calculate timing coverage only.
"""
import csv
import json
import math
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent
PERIOD=20.0
SLOTS=50

def schedule(durations, ttl):
    # Optimistic one-in-flight pipeline. Dispatch next freshly sampled request exactly when latest result arrives.
    completes=np.cumsum(durations)
    origins=np.r_[0.,completes[:-1]]
    fractions=[]
    for shift in range(20):
        ticks=np.arange(shift,completes[-1],PERIOD)
        ticks=ticks[ticks>=completes[0]]  # Remove cold start and righthand terminal extrapolation.
        idx=np.searchsorted(completes,ticks,side="right")-1
        age=ticks-origins[idx]
        live=(age<=ttl) & (age<PERIOD*SLOTS)
        fractions.append(float(np.mean(live)))
    return {"percent_covered_min":min(fractions)*100,"percent_covered_max":max(fractions)*100}

def grid_dispatch(durations, ttl):
    # Each observation originates on a 50 Hz owner tick. A new observation and
    # request are issued on the first tick on or after the previous arrival.
    origin=0
    plans=[]
    for duration in durations:
        first=origin+math.ceil(duration/PERIOD)
        plans.append((origin,first))
        origin=first
    scored=range(plans[0][1],plans[-1][1])
    covered=sum(any(first<=t and 0<=t-origin<SLOTS and (t-origin)*PERIOD<=ttl
                    for origin,first in plans) for t in scored)
    return {"covered":covered,"ticks":len(scored),"pct":100*covered/len(scored)}

def main():
    tables={}
    for tag in ["V100","H100"]:
        file=HERE/f"requests-{tag}.csv"
        if not file.exists(): continue
        with file.open(encoding="utf-8-sig") as stream: rows=list(csv.DictReader(stream))
        gpu={}
        for n in (2,10):
            part=[r for r in rows if int(r["steps"])==n]
            times=[float(r["roundtrip_ms"]) for r in part]
            usable=[max(0,SLOTS-math.ceil(t/PERIOD)) for t in times]
            gpu[str(n)]={"n":len(part),"if_only_horizon_remaining_slots_min":min(usable),
                         "if_only_horizon_remaining_slots_max":max(usable),
                         "ttl_200ms":schedule(times,200.),"horizon_only":schedule(times,PERIOD*SLOTS),
                         "grid_dispatch_ttl200":grid_dispatch(times,200.),
                         "grid_dispatch_horizon_only":grid_dispatch(times,PERIOD*SLOTS)}
            assert gpu[str(n)]["ttl_200ms"]["percent_covered_min"]<=gpu[str(n)]["horizon_only"]["percent_covered_min"]
        tables[tag]=gpu
    (HERE/"counterfactual.json").write_text(json.dumps(tables,indent=2)+"\n",encoding="utf8")
    print(json.dumps(tables,indent=2))

if __name__=="__main__": main()

