"""Read the indexed B601 Teacher evidence and its original split, on CPU."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
INDEX = ROOT / "outputs/model_development_20261126/teacher_pilot_index.json"
SPLIT = ROOT / "outputs/b601_stage5_paired500/protocol.json"
sys.path.insert(0, str(ROOT / "src/lerobot/datasets"))
from sensor_window_selection import empty_window, reduce_candidates


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def stream(path):
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            yield json.loads(line)


def extract_episode(info, split):
    folder = ROOT / info["root"]
    uid = info["episode_uid"]
    manifest = read_json(folder / info["manifest"])
    meta = read_json(folder / "meta/sensor_episodes" / f"{uid}.json")["streams"]["gripper_force"]
    table = pq.read_table(folder / "raw/sensors/gripper_force" / f"{uid}.parquet")
    sync = pq.read_table(folder / "raw/sync" / f"{uid}.parquet").to_pylist()
    n = table.select(["episode_uid", "sequence", "timestamp_ns", "arrival_timestamp_ns", "is_valid",
                      "status", "error", "hardware_timestamp_ns", "hardware_sequence"]).to_pandas()
    n["run_uid"] = info["run_uid"]
    for field, column in [("left", "force_left_N"), ("right", "force_right_N")]:
        n[column] = table["values"].combine_chunks().field(field + ".normal_force").to_numpy()
    for channel in (1, 2):
        n[f"reg_{channel}"] = table["native_values"].combine_chunks().field(f"channel_{channel}.register").to_numpy()
    n["force_mean_N"] = (n.force_left_N.astype(float) + n.force_right_N) / 2
    assert n.sequence.is_unique and n.arrival_timestamp_ns.is_monotonic_increasing
    axes = manifest["joint_names"]
    assert axes[-1] == "gripper"
    object_family = {"bottle":"bottle","red_cap_bottle":"bottle","small_plush_toy":"small_plush_toy"}[info["object_id"]]
    frames = {r["control_tick_id"]: r for r in stream(folder / manifest["files"]["frames"]["path"])}
    ctrls = stream(folder / manifest["files"]["control"]["path"])
    config = manifest["provenance"]["run_config"]
    keys = """tick_id decision_anchor_ns q_measured_deg q_prev_sent_deg q_sent_deg close_sign
    force_sequence force_timestamp_ns force_arrival_timestamp_ns force_left_N force_right_N force_mean_N
    force_valid feedback_valid force_target_effective_N force_target_requested_N contact_force_threshold_N
    phase_before phase_after hybrid_transition capture_stage feedback_stage contact_estimate gripper_action_source
    delta_i_deg delta_p_deg teacher_active control_reference_reset_ns send_status event_kind event_timestamp_ns
    safety_override feedback_time_source""".split()
    rows = []
    excluded = []
    for ctrl in ctrls:
        if ctrl["tick_id"] not in frames:
            excluded.append((ctrl["tick_id"], ctrl.get("send_status"), ctrl.get("failure_reason")))
            continue
        assert ctrl.get("send_status") == "submitted" and ctrl.get("action_label_valid")
        frame = frames.pop(ctrl["tick_id"])
        i = frame["frame_index"]
        sj = sync[i]
        assert i == len(rows) and ctrl["tick_id"] == frame["control_tick_id"] and ctrl["run_uid"] == info["run_uid"]
        assert ctrl["decision_anchor_ns"] == sj["frame_anchor_ns"] == frame["decision_anchor_ns"]
        assert ctrl["force_sequence"] == sj["sensors"]["gripper_force"]["sequence"] == frame["force_sequence"]
        feedback = {x["name"]: x for x in frame["joint_feedback"]}
        receipt = next(x for x in ctrl["per_joint_results"] if x["name"] == "gripper")
        write = ctrl["device_io_evidence"]["command_feedback_group"]["commands"]["gripper"]
        assert receipt["status"] == "success" and write["submission"] == "complete"
        assert receipt["submitted_deg"] == ctrl["q_sent_deg"] == frame["action_deg"][-1]
        assert feedback["gripper"]["position_deg"] == ctrl["q_measured_deg"] == frame["state_deg"][-1]
        assert ctrl["force_metric"] == "mean_normal" and all(x["is_valid"] for x in feedback.values())
        assert ctrl["feedback_valid"] and ctrl["force_valid"] and ctrl["contact_estimate_valid"]
        assert max(ctrl["force_timestamp_ns"], ctrl["force_arrival_timestamp_ns"], feedback["gripper"]["receive_timestamp_ns"]) <= ctrl["decision_anchor_ns"]
        row = {key: ctrl.get(key) for key in keys}
        row.update(run_uid=info["run_uid"], episode_uid=uid, split=split, object_id=object_family, source_object_id=info["object_id"],
                   frame_index=i, contact=ctrl["contact_estimate"] == "contact",
                   grip_rx_ns=feedback["gripper"]["receive_timestamp_ns"],
                   grip_rx_seq=feedback["gripper"]["receive_sequence"],
                   grip_reused=frame["feedback_reused"]["gripper"],
                   grip_send_start_ns=receipt["send_start_ns"], grip_send_end_ns=receipt["send_end_ns"],
                   grip_write_start_ns=write["write_entered_ns"], grip_write_end_ns=write["write_completed_ns"],
                   grip_hw_ack=receipt["hardware_ack"],clip_flags="|".join(ctrl["clip_flags"]))
        for j, name in enumerate(axes[:-1]):
            row[f"arm_{j}_deg"] = feedback[name]["position_deg"]
            row[f"arm_{j}_rx_ns"] = feedback[name]["receive_timestamp_ns"]
        rows.append(row)
    assert not frames and len(rows) == info["frames"] == len(sync)
    df = pd.DataFrame(rows)
    matched = n.set_index("sequence").loc[df.force_sequence]
    for key in ["timestamp_ns", "arrival_timestamp_ns"]:
        np.testing.assert_array_equal(matched[key], df["force_" + key])
    for key in ["force_left_N", "force_right_N", "force_mean_N"]:
        np.testing.assert_allclose(matched[key], df[key], atol=1e-6, rtol=0)
    replay = empty_window(df.decision_anchor_ns.to_numpy(), 2)
    for batch in table.to_batches(max_chunksize=1024):
        reduce_candidates(replay, batch, ["left.normal_force", "right.normal_force"],
                          int(1e6 * meta["resolved_max_age_ms"]), int(n.sequence.min()))
    grip_ns = np.unique(df.grip_rx_ns)
    def rate(t):
        return (len(t) - 1) * 1e9 / float(t[-1] - t[0])
    def timing(t):
        return [float(x) for x in np.percentile(t, [5, 50, 95])]
    report = dict(run_uid=info["run_uid"], episode_uid=uid, root=info["root"], split=split, object_id=object_family, source_object_id=info["object_id"],
                  target_N=info["target_N"], ticks=len(df), raw_samples=len(n), excluded_control=excluded,
                  raw_hz=rate(n.timestamp_ns.to_numpy()), feedback_distinct_rx_hz=rate(grip_ns),
                  anchor_hz=rate(df.decision_anchor_ns.to_numpy()), feedback_distinct_rx=len(grip_ns),
                  feedback_dt_ms_p05_p50_p95=timing(np.diff(grip_ns)/1e6),
                  force_dt_ms_p05_p50_p95=timing(np.diff(n.timestamp_ns)/1e6),
                  feedback_age_ms_p05_p50_p95=timing((df.decision_anchor_ns-df.grip_rx_ns)/1e6),
                  force_arrival_lag_ms_p05_p50_p95=timing((n.arrival_timestamp_ns-n.timestamp_ns)/1e6),
                  recorded_sync_diff_from_latest_raw=int((replay.sequence != df.force_sequence).sum()),
                  raw_invalid=int((~n.is_valid).sum()), raw_gap_count=meta["sequence_gaps"],
                  force_clock=meta["provenance"]["timestamp_source"], feedback_clock=list(df.feedback_time_source.unique()),
                  channel_mapping=meta["provenance"]["channel_mapping"], close_sign=list(map(int,df.close_sign.unique())),
                  arm_order=axes[:-1], teacher=config["teacher"], max_force_one_finger_N=float(n[["force_left_N","force_right_N"]].max().max()))
    return df, n, report


STAGES = ["no_contact","initial_contact","loading","stable_hold","underforce_recovery","overforce_correction","unloading_release"]


def classify(df, band):
    """Mode and contact describe the context. Out-of-band excursions require prior target attainment."""
    reached = False
    stages = []
    for r in df.itertuples():
        if r.feedback_stage == "reset":
            reached = False
            stage = "initial_contact"
        elif not r.contact:
            stage = "no_contact"
        elif r.capture_stage == "release":
            stage = "unloading_release"
        elif r.feedback_stage != "force_feedback":
            stage = "initial_contact"
        else:
            error = r.force_target_effective_N - r.force_mean_N
            if abs(error) <= band:
                reached = True
                stage = "stable_hold"
            elif error < -band:
                reached = True  # target crossed between two observed samples
                stage = "overforce_correction"
            else:
                stage = "underforce_recovery" if reached else "loading"
        stages.append(stage)
    return stages


def summarize_segments(df, band):
    rows = []
    for uid, g in df.groupby("run_uid", sort=False):
        g = g.reset_index(drop=True)
        changes = g.stage.ne(g.stage.shift()) | g.tick_id.diff().ne(1)
        for _, s in g.groupby(changes.cumsum()):
            a,b = s.iloc[0],s.iloc[-1]
            next_i = int(b.name)+1
            next_band = next_i<len(g) and g.stage.iat[next_i]=="stable_hold"
            delta_cmd = a.close_sign * (b.q_sent_deg-a.q_prev_sent_deg)
            delta_q = a.close_sign * (b.q_measured_deg-a.q_measured_deg)
            sign = {"underforce_recovery":1, "overforce_correction":-1}.get(a.stage, 0)
            # Flags distinguish a short threshold crossing from a sustained corrective movement.
            effect = float(sign*(b.force_mean_N-a.force_mean_N))
            fresh = int(s.grip_rx_seq.nunique())
            qualified = bool(sign and fresh>=3 and sign*delta_cmd>0 and effect>0 and next_band)
            span_s = (b.decision_anchor_ns-a.decision_anchor_ns)/1e9
            # Stage tags describe controller context. Qualify sustained evidence separately.
            delta_force = b.force_mean_N-a.force_mean_N
            if sign:
                supported = qualified
            elif a.stage == "stable_hold":
                supported = span_s >= 0.2 and fresh >= 10
            elif a.stage == "loading":
                supported = fresh >= 3 and delta_q>0 and delta_force>0
            elif a.stage == "unloading_release":
                supported = fresh >= 3 and delta_q<0 and delta_force<0
            else:
                supported = True
            rows.append(dict(run_uid=uid,episode_uid=a.episode_uid,object_id=a.object_id,split=a.split,stage=a.stage,
                first_frame=a.frame_index,last_frame=b.frame_index,first_tick=a.tick_id,last_tick=b.tick_id,
                start_anchor_ns=a.decision_anchor_ns,last_anchor_ns=b.decision_anchor_ns,n_ticks=len(s),n_distinct_grip_rx=fresh,
                observed_span_s=span_s,stage_evidence_supported=supported,net_mean_force_change_N=delta_force,
                mean_force_N=s.force_mean_N.mean(),min_force_N=s.force_mean_N.min(),max_force_N=s.force_mean_N.max(),
                target_N=a.force_target_effective_N,pos_change_close_deg=delta_q,cmd_change_close_deg=delta_cmd,
                contact_fraction=s.contact.mean(),delta_i_sum_deg=s.delta_i_deg.sum(),delta_p_sum_deg=s.delta_p_deg.sum(),
                next_in_band=next_band,qualified_closed_loop_return=qualified,band_N=band))
    return pd.DataFrame(rows)


def events(df, position_quantum):
    records = []
    for uid, g in df.groupby("run_uid", sort=False):
        g = g.reset_index(drop=True)
        exit_i = np.flatnonzero(g.hybrid_transition.eq("FORCE_TRACK->FOLLOW_WAIT_CLEAR"))[0]
        exit_time = g.decision_anchor_ns.iat[exit_i]
        q_ref = g.q_measured_deg[g.grip_rx_ns<=exit_time].iat[-1]
        cmd_ref = g.q_prev_sent_deg.iat[exit_i]
        post = g.index>=exit_i
        clear = (~g.contact & post).to_numpy()
        sustained = np.r_[clear[:-2] & clear[1:-1] & clear[2:],False,False]
        markers = [
            ("first_recorded_contact","force_timestamp_ns",g.contact),
            ("teacher_reference_reset","decision_anchor_ns",g.feedback_stage.eq("reset")),
            ("first_teacher_feedback","decision_anchor_ns",g.feedback_stage.eq("force_feedback")),
            ("first_in_target_band","decision_anchor_ns",g.stage.eq("stable_hold")),
            ("exit_force_track","decision_anchor_ns",g.index==exit_i),
            ("first_submitted_open_after_exit","grip_write_end_ns",post & (g.close_sign*(cmd_ref-g.q_sent_deg)>=1.99*position_quantum)),
            ("first_measured_open_after_exit","grip_rx_ns",(g.grip_rx_ns>=exit_time) & (g.close_sign*(q_ref-g.q_measured_deg)>=1.99*position_quantum)),
            ("first_sustained_below_threshold_after_exit","force_timestamp_ns",sustained)]
        for name,clock,mask in markers:
            matches = g.loc[mask]
            r = matches.iloc[0] if len(matches) else None
            records.append(dict(run_uid=uid,episode_uid=g.episode_uid.iat[0],split=g.split.iat[0],
                object_id=g.object_id.iat[0],event=name,found=r is not None,time_field=clock,
                event_time_ns=None if r is None else r[clock],tick_id=None if r is None else r.tick_id,
                frame_index=None if r is None else r.frame_index,
                decision_anchor_ns=None if r is None else r.decision_anchor_ns,
                q_measured_deg=None if r is None else r.q_measured_deg,q_sent_deg=None if r is None else r.q_sent_deg,
                force_at_decision_N=None if r is None else r.force_mean_N))
    return pd.DataFrame(records)


def main():
    index = read_json(INDEX)["episodes"]
    dev = set(read_json(SPLIT)["held_out_run_uids"])
    assert len(index)==10 and len(dev)==2 and dev.issubset({e["run_uid"] for e in index})
    all_ticks, all_raw, reports = [], [], []
    for item in index:
        ticks, native, report = extract_episode(item, "dev" if item["run_uid"] in dev else "train")
        all_ticks.append(ticks)
        all_raw.append(native)
        reports.append(report)
    ticks = pd.concat(all_ticks,ignore_index=True)
    # Define a force band from the latter half of each training feedback period; each grasp has one vote.
    train = ticks[(ticks.split=="train") & (ticks.feedback_stage=="force_feedback") & ticks.contact]
    band_by_run = {}
    for uid, g in train.groupby("run_uid"):
        tail = g.iloc[len(g)//2:]
        band_by_run[uid] = float(np.quantile(abs(tail.force_target_effective_N-tail.force_mean_N), 0.95))
    band = float(np.median(list(band_by_run.values())))
    ticks["stage"] = sum((classify(g, band) for g in all_ticks),[])
    ticks.to_parquet(HERE / "aligned_ticks.parquet",index=False)
    pd.concat(all_raw,ignore_index=True).to_parquet(HERE / "native_force.parquet",index=False)
    segments = summarize_segments(ticks,band)
    segments.to_csv(HERE / "contact_segments.csv",index=False)
    resolutions = []
    for _, g in ticks[ticks.split=="train"].groupby("run_uid"):
        steps = np.diff(np.sort(np.unique(g.q_measured_deg)))
        resolutions.append(np.min(steps[steps>1e-5]))
    quantum = float(np.median(resolutions))
    events(ticks,quantum).to_csv(HERE / "contact_events.csv",index=False)
    coverage = pd.crosstab(ticks.run_uid,ticks.stage).reindex(columns=STAGES,fill_value=0)
    coverage.to_csv(HERE / "stage_coverage.csv")
    info = dict(source_index=str(INDEX.relative_to(ROOT)),split_source=str(SPLIT.relative_to(ROOT)),
                band_training_run_tail_absolute_errors_p95_N=band_by_run,hold_band_N=band,
                open_event_position_quantum_deg=quantum,episodes=reports)
    (HERE / "extraction.json").write_text(json.dumps(info,indent=2,ensure_ascii=False),encoding="utf-8")
    print(f"{len(ticks)} ticks; {sum(map(len,all_raw))} native samples; {len(segments)} spans; train band {band:.4f} N")


if __name__ == "__main__":
    main()
