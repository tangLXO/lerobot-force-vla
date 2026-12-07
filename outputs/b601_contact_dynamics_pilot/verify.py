"""Independent readback of source receipts, clocks, model scoring and accepted windows."""
import hashlib
import json
from pathlib import Path
import platform

import numpy as np
import pandas as pd
import pyarrow
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def comparison(p, n, ticks, wide):
    suffix = "_wide_ridge" if wide else ""
    data = pd.read_parquet(p / f"force_prediction_samples{suffix}.parquet")
    grid = "wide_ridge" if wide else "initial_ridge"
    combined = pd.read_csv(p / "force_prediction_metrics.csv")
    scores = combined[combined.ridge_search==grid].drop(columns="ridge_search").reset_index(drop=True)
    pd.testing.assert_frame_equal(scores,pd.read_csv(p / f"force_prediction_metrics_{grid}.csv"),check_exact=False)
    config = json.loads((p / f"prediction_config{suffix}.json").read_text(encoding="utf8"))
    assert not data.duplicated(["run_uid","tick_id","horizon_ms"]).any()
    by_uid = ticks.set_index(["run_uid","tick_id"])
    ref = by_uid.loc[pd.MultiIndex.from_frame(data[["run_uid","tick_id"]])]
    np.testing.assert_array_equal(data.grip_send_end_ns, ref.grip_send_end_ns)
    assert (ref.split == "dev").all()
    set_index = data.groupby(["run_uid","tick_id"]).horizon_ms.apply(frozenset)
    assert set(set_index) == {frozenset((20,40,100,200))}
    for uid,g in data.groupby("run_uid"):
        src = n[(n.run_uid==uid) & n.is_valid & (n.status=="ok")].sort_values("sequence")
        lookup = src.set_index("sequence")
        current = lookup.loc[g.force_input_seq]
        target = lookup.loc[g.target_seq]
        np.testing.assert_allclose(g.force_input_N, current.force_mean_N,rtol=0,atol=1e-8)
        np.testing.assert_allclose(g.target_force_N, target.force_mean_N,rtol=0,atol=1e-8)
        t = g.grip_send_end_ns.to_numpy()
        assert (np.maximum(current.timestamp_ns, current.arrival_timestamp_ns).to_numpy() <= t).all()
        eligible = np.maximum(src.timestamp_ns,src.arrival_timestamp_ns).to_numpy()
        np.testing.assert_array_equal(src.sequence.to_numpy()[np.searchsorted(eligible,t,side="right")-1],g.force_input_seq)
        future = t + 1000000*g.horizon_ms.to_numpy()
        # Check the chosen label against both of its immediate time neighbours, independently of the selector.
        ts = src.timestamp_ns.to_numpy()
        pos = pd.Index(src.sequence).get_indexer(g.target_seq)
        err = np.abs(future-ts[pos])
        assert (err<=np.minimum(np.abs(future-ts[np.maximum(0,pos-1)]),np.abs(future-ts[np.minimum(len(ts)-1,pos+1)]))).all()
        assert (ts[pos]>t).all() and err.max()<=config["calibration_train_only"]["label_tolerance_ns"]
    recomputed = 0
    for metric in scores.itertuples():
        sub = data[data.horizon_ms==metric.horizon_ms]
        if metric.grouping=="run_stage":
            uid,stage = metric.group.split("/")
            sub = sub[(sub.run_uid==uid)&(sub.stage==stage)]
        elif metric.grouping=="object_contact_group":
            obj,contact = metric.group.split("/")
            sub = sub[(sub.object_id==obj)&(sub.contact_group==contact)]
        elif metric.grouping!="overall":
            sub = sub[sub[metric.grouping].astype(str)==metric.group]
        truth = (sub.target_force_N-sub.force_input_N).to_numpy()
        pred = sub[metric.model + "_delta_N"].to_numpy()
        assert len(sub)==metric.n
        true_class = np.sign(truth)*(abs(truth)>metric.deadband_N)
        predicted_class = np.sign(pred)*(abs(pred)>metric.deadband_N)
        np.testing.assert_allclose([np.abs(pred-truth).mean(),np.sqrt(np.mean((pred-truth)**2)),np.mean(true_class==predicted_class)],
                                   [metric.mae_N,metric.rmse_N,metric.direction_accuracy_3way],rtol=1e-10,atol=1e-13)
        recomputed += 1
    return dict(paired_origins=len(set_index),label_rows=len(data),metric_rows_recomputed=recomputed)


def main():
    ticks = pd.read_parquet(HERE / "aligned_ticks.parquet")
    raw = pd.read_parquet(HERE / "native_force.parquet")
    segments = pd.read_csv(HERE / "contact_segments.csv")
    events = pd.read_csv(HERE / "contact_events.csv")
    extraction = json.loads((HERE / "extraction.json").read_text(encoding="utf8"))
    index = json.loads((ROOT/extraction["source_index"]).read_text(encoding="utf8"))["episodes"]
    held = set(json.loads((ROOT/extraction["split_source"]).read_text(encoding="utf8"))["held_out_run_uids"])
    assert set(ticks.query("split=='dev'").run_uid)==held
    assert len(set(ticks.run_uid))==10 and not ticks.duplicated(["run_uid","tick_id"]).any()
    assert sum(segments.n_ticks)==len(ticks) and raw.episode_uid.nunique()==10
    manifest_hashes = {}
    for ep in index:
        root = ROOT/ep["root"]
        uid = ep["run_uid"]
        mpath = root / ep["manifest"]
        manifest = json.loads(mpath.read_text(encoding="utf8"))
        source = root / "raw" / "sensors" / "gripper_force" / (ep["episode_uid"] + ".parquet")
        manifest_hashes[uid] = {k:digest(root/manifest["files"][k]["path"]) for k in ("control","frames")}
        for k in ("control","frames"):
            assert manifest_hashes[uid][k] == ep[k+"_sha256"] == manifest["files"][k]["sha256"]
        manifest_hashes[uid]["raw_force_parquet"] = digest(source)
        nr = pq.read_table(source)
        rr = raw[raw.run_uid==uid]
        for k in ("timestamp_ns","arrival_timestamp_ns","sequence","is_valid"):
            np.testing.assert_array_equal(rr[k], nr[k].to_numpy())
        vv = nr["values"].combine_chunks()
        for side in ("left","right"):
            np.testing.assert_allclose(rr["force_"+side+"_N"], vv.field(side+".normal_force").to_numpy(),rtol=0,atol=0)
        d = ticks[ticks.run_uid==uid]
        ss = segments[segments.run_uid==uid]
        assert list(np.repeat(ss.stage,ss.n_ticks))==list(d.stage)
        event_rows = events[(events.run_uid==uid)&events.found]
        event_ticks = d.set_index("tick_id")
        assert len(events[events.run_uid==uid])==8
        for marker in event_rows.itertuples():
            assert event_ticks.loc[marker.tick_id,marker.time_field]==marker.event_time_ns
        assert np.all(np.diff(d.tick_id)==1)
        assert np.all((d.grip_rx_ns<=d.decision_anchor_ns)&(d.decision_anchor_ns<=d.grip_write_start_ns)&
                      (d.grip_write_start_ns<=d.grip_write_end_ns)&(d.grip_write_end_ns<=d.grip_send_end_ns))
    models = {k:comparison(HERE,raw,ticks,k=="wide") for k in ("original","wide")}
    stiffness = pd.read_csv(HERE / "stiffness_analysis.csv")
    ok = stiffness[stiffness.valid]
    cfg = json.loads((HERE / "stiffness_config.json").read_text(encoding="utf8"))
    assert (ok.n_feedback == cfg["window_feedbacks"]).all()
    assert (ok.s_span_deg>=cfg["min_position_span_deg"]-1e-7).all() and (ok.max_arm_span_deg<=cfg["arm_limit_deg"]).all()
    assert (ok.residual_rmse_N>=0).all() and ok.K_N_per_deg.notna().all()
    assert (ok.groupby(["run_uid","start_tick","end_tick"]).channel.nunique()==3).all()
    travel = pd.read_csv(HERE / "common_force_travel.csv").query("quality=='ok'")
    assert (travel.delta_s_bracket_low_deg<=travel.delta_s_deg).all() and (travel.delta_s_deg<=travel.delta_s_bracket_high_deg).all()
    verified = dict(python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,pyarrow=pyarrow.__version__,
                    saved_ticks=len(ticks),native_samples=len(raw),segments=len(segments),models=models,source_sha256=manifest_hashes)
    (HERE/"verification.json").write_text(json.dumps(verified,indent=2),encoding="utf8")
    print(f"Passed readback of {len(ticks)} saved ticks, {len(raw)} native samples and {models}.")


if __name__=="__main__":
    main()
