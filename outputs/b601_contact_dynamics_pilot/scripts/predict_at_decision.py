"""Two-horizon timing sensitivity with the decision snapshot and original historical send clocks."""
from __future__ import annotations

import json

import predict_force as p
from predict_force import np, pd

HORIZONS = (20, 40)
GRID = np.r_[p.RIDGE_PENALTIES, 3., 10., 30., 100., 300., 1e3, 1e4]
WIDTHS = {"P1": 3, "P2": 27, "P3": 30, "P2_mask": 28}


def stiffness_at_decision(ticks, raw, cal):
    """Same effective-slope proxy, explicitly constructed from snapshots known by the decision."""
    t = ticks.decision_anchor_ns.to_numpy()
    rx = ticks.grip_rx_ns.to_numpy()
    q = (ticks.q_measured_deg*ticks.close_sign).to_numpy()
    u_given = (ticks.q_sent_deg*ticks.close_sign).to_numpy()
    ids = np.flatnonzero(np.r_[True, np.diff(ticks.grip_rx_seq) != 0])
    fresh_rx, q_fresh = rx[ids], q[ids]
    f, _ = raw.causal(fresh_rx)
    floor, minimum = cal["contact_proxy_N"], cal["excitation_deg"]
    values = np.zeros((len(t), 3))
    for i, (a, b) in enumerate(zip(fresh_rx.searchsorted(t-300*p.MS), t[ids].searchsorted(t, side="right"), strict=True)):
        if b-a < 6 or fresh_rx[b-1]-fresh_rx[a] < 150*p.MS or ticks.force_mean_N.iat[i] <= floor:
            continue
        x, y = q_fresh[a:b], f[a:b]
        if not np.isfinite(y).all() or y.min() <= floor:
            continue
        span, path = np.ptp(x), np.abs(np.diff(x)).sum()
        if span < minimum or abs(x[-1]-x[0]) < .65*path:
            continue
        dx, dy = x[:, None]-x, y[:, None]-y
        pairs = np.tril(np.abs(dx) >= max(minimum, .30*span), k=-1)
        if pairs.sum() >= 4:
            k = np.median(dy[pairs]/dx[pairs])
            values[i] = (1., k, k*(u_given[i]-q[i]))
    return values


def examples(ticks, natives, cal):
    matrices, tables = [], []
    for uid, ep in ticks.groupby("run_uid", sort=False):
        ep = ep.sort_values("decision_anchor_ns").reset_index(drop=True)
        raw = natives[uid]
        t = ep.decision_anchor_ns.to_numpy()
        completed = ep.grip_send_end_ns.to_numpy()
        rx = ep.grip_rx_ns.to_numpy()
        assert (ep.force_timestamp_ns <= t).all() and (ep.force_arrival_timestamp_ns <= t).all()
        assert (rx <= t).all() and (t <= completed).all()
        q = (ep.q_measured_deg*ep.close_sign).to_numpy()
        # Known candidate-action condition supplied to scorer; observations are fixed *before* its send.
        u = (ep.q_sent_deg*ep.close_sign).to_numpy()
        now = ep.force_mean_N.to_numpy()    # exact force sample used by Owner at decision
        grid = t[:, None] - p.HISTORY_MS * p.MS
        qi = t.searchsorted(grid, side="right")-1
        ui = completed.searchsorted(grid, side="right")-1
        fh, _ = raw.causal(grid)
        valid = (qi >= 0).all(1) & (ui >= 0).all(1) & np.isfinite(fh).all(1)
        valid &= (t-rx <= p.MAX_AGE) & (grid-rx[qi] <= p.MAX_AGE).all(1) & (grid-completed[ui] <= p.MAX_AGE).all(1)
        valid &= (t-ep.force_timestamp_ns.to_numpy() <= p.MAX_AGE) & np.isfinite(now)
        assert (completed[ui[valid]] <= grid[valid]).all()
        block = np.r_[0, np.cumsum(np.diff(ep.tick_id) != 1)]
        valid &= block[ui[:, -1]] == block
        cols = [now, q, u-q]
        lo = 0
        for hi in p.BIN_END_MS:
            keep = (p.HISTORY_MS > lo) & (p.HISTORY_MS <= hi)
            for a in (fh-now[:, None], q[qi]-q[:, None], u[ui]-u[:, None]):
                cols.append(a[:, keep].mean(axis=1))
            lo = hi
        local = stiffness_at_decision(ep, raw, cal)
        x = np.c_[np.column_stack(cols), local]
        table = ep[["run_uid","object_id","stage","decision_anchor_ns","grip_send_end_ns","tick_id",
                    "force_sequence","force_arrival_timestamp_ns","force_mean_N","frame_index"]].copy()
        table["force_input_N"] = now
        table["local_stiffness_valid"] = local[:, 0].astype(bool)
        for h in HORIZONS:
            y, i = raw.label(t+h*p.MS, cal["label_tolerance_ns"])
            valid &= np.isfinite(y) & (raw.measured[i] > t) & (raw.measured[i] <= t[-1])
            valid &= block[(t.searchsorted(raw.measured[i], side="right")-1).clip(0, len(t)-1)] == block
            table[f"future_{h}_N"] = y
            table[f"target_{h}_seq"] = raw.sequence[i]
            table[f"target_{h}_measured_ns"] = raw.measured[i]
        # Restrict to original primary origins, including their four-horizon recording-boundary rule.
        _, receipt, _ = p.assemble(ep, natives, cal)
        valid &= ep.tick_id.isin(receipt.tick_id).to_numpy()
        matrices.append(x[valid])
        tables.append(table[valid])
    return np.vstack(matrices), pd.concat(tables, ignore_index=True)


def deltas(rows):
    return rows[["future_20_N", "future_40_N"]].to_numpy() - rows.force_mean_N.to_numpy()[:, None]


def main():
    ticks = pd.read_parquet(p.OUT / "aligned_ticks.parquet")
    raw = pd.read_parquet(p.OUT / "native_force.parquet")
    natives = {uid:p.NativeForce(g) for uid,g in raw.groupby("run_uid")}
    train = ticks[ticks.split=="train"]
    dev = ticks[ticks.split=="dev"]
    assert set(dev.run_uid)==p.HELD and train.run_uid.nunique()==8
    cal = p.calibrate(train, natives)
    x_train, tr = examples(train, natives, cal)
    x_dev, dv = examples(dev, natives, cal)
    y = deltas(tr)
    losses = {m: [] for m in WIDTHS}
    for uid in train.run_uid.unique():
        inner_cal = p.calibrate(train[train.run_uid!=uid], natives)
        x, table = examples(train, natives, inner_cal)
        test = table.run_uid.to_numpy()==uid
        d = deltas(table)
        for m, k in WIDTHS.items():
            pool = p.ridge(x[~test,:k],d[~test],x[test,:k],GRID)
            losses[m].append(np.abs(pool-d[test,None,:]).mean(0))
    predictions = {"P0":np.zeros((len(dv),2))}
    chosen = {}
    for m,k in WIDTHS.items():
        best = np.mean(losses[m],axis=0).argmin(0)
        chosen[m]=GRID[best].tolist()
        pool = p.ridge(x_train[:,:k],y,x_dev[:,:k],GRID)
        predictions[m]=pool[:,best,np.arange(2)]
    packed = []
    for j,h in enumerate(HORIZONS):
        sub = dv.copy()
        sub["horizon_ms"] = h
        sub["target_force_N"] = sub[f"future_{h}_N"]
        for m,z in predictions.items():
            sub[f"{m}_delta_N"]=z[:,j]
        packed.append(sub)
    df=pd.concat(packed,ignore_index=True)
    df["contact_group"]=np.where(df.stage=="no_contact","no_contact","contact")
    met=p.score_groups(df,cal).assign(origin="decision_given_current_action")
    receipt=pd.read_parquet(p.OUT/"force_prediction_samples_wide_ridge.parquet").merge(
        df[["run_uid","tick_id","horizon_ms"]],on=["run_uid","tick_id","horizon_ms"],how="inner",validate="1:1")
    assert len(receipt)==len(df)
    paired=p.score_groups(receipt,cal).assign(origin="receipt_on_same_ticks")
    summary=pd.concat([met,paired],ignore_index=True)
    summary.to_csv(p.OUT/"force_prediction_metrics_decision_timing.csv",index=False)
    df.to_parquet(p.OUT/"force_prediction_samples_decision_timing.parquet",index=False)
    config={"train_paired_n":len(tr),"dev_paired_n":len(dv),"lambda_by_horizon_20_40":chosen,
            "receipt_minus_decision_ms_median":float(np.median((dv.grip_send_end_ns-dv.decision_anchor_ns)/p.MS)),
            "horizons_ms":HORIZONS,"calibration":cal}
    (p.OUT/"prediction_config_decision_timing.json").write_text(json.dumps(config,indent=2)+"\n",encoding="utf-8")
    print(config["train_paired_n"],config["dev_paired_n"],chosen)
    print(met[met.grouping.isin(["overall","contact_group","object_contact_group","object_id"])].pivot(
        index=["grouping","group","n","horizon_ms"],columns="model",values="mae_N").to_string(float_format="%.6f"))


if __name__=="__main__":
    main()
