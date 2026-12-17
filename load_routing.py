"""
load_routing.py -- load-based UPF re-routing on top of the Diffusion-GAN predictions.

Routing logic = YOUR load balancer (section "LOAD BALANCER" below):
  * capacity(UPF_k) = k * base_capacity          (UPF_1 smallest ... UPF_4 largest)
  * a bigger UPF can take over a smaller UPF's flows (UPF_4 serves 4,3,2,1; UPF_1 only 1)
  * a flow stays on its predicted ("home") UPF while utilisation <= threshold, otherwise it
    moves to the least-loaded bigger UPF that stays <= threshold, else stays home if <= 100%,
    else the least-loaded allowed UPF (overflow)
  * malicious / control-protocol predictions are never routed to a UPF
The only change to your code is an optional `allowed` argument (default None = your rule exactly).

Packet accounting (uses TotPkts): how many packets intended for each UPF were routed to another one,
and packet loss -- (a) OVERLOAD loss: packets above a UPF's capacity in a window are tail-dropped,
(b) CLASSIFIER loss: packets of legitimate flows predicted malicious never reach a UPF.

Three variants are compared on identical traffic:
  1. no balancing                       every flow stays on its predicted UPF
  2. balancing, your rule               offload to ANY bigger UPF
  3. balancing + 3GPP delay limits      offload only to bigger UPFs that still meet the slice's
                                        packet delay budget (TS 23.501 Table 5.7.4-1), e.g.
                                        URLLC (5QI 82, 10 ms) may only move UPF_1 -> UPF_2 (edge)

Standalone (uses models you already trained, no retraining):
    python load_routing.py --prefix minibatch_gan_s1 --nrows 100000 --seed 1 --window 250
"""
import argparse
import json
import pickle
import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

# ===================== LOAD BALANCER (your code + optional `allowed`) =====================
_UPF_RE = re.compile(r"UPF[_\s-]?(\d+)", re.IGNORECASE)


def upf_index(label):
    """'UPF_3' or 'UPF_3_regional_embb' -> 3 ; anything else -> None."""
    m = _UPF_RE.match(str(label).strip())
    return int(m.group(1)) if m else None


@dataclass
class LoadBalancer:
    n_upf: int = 4
    window: int = 1000            # UPF-bound flows per load window
    base_capacity: float = None   # capacity of UPF_1 per window; UPF_k = k * this
    threshold: float = 0.80       # utilisation above which a UPF offloads
    headroom: float = 3.0         # total capacity = headroom * window (if base_capacity is None)
    allowed: np.ndarray = None    # optional (n_upf x n_upf) bool: allowed[h, u] = flows homed on
                                  # UPF h+1 may be offloaded to UPF u+1.  None = any bigger UPF.
    load: np.ndarray = field(init=False)
    cap: np.ndarray = field(init=False)

    def __post_init__(self):
        k = np.arange(1, self.n_upf + 1, dtype=float)
        if self.base_capacity is None:
            self.base_capacity = self.headroom * self.window / k.sum()
        self.cap = k * self.base_capacity
        self.load = np.zeros(self.n_upf)

    def reset_window(self):
        self.load[:] = 0.0

    def route(self, home_idx, cost=1.0):
        """home_idx: 1-based predicted UPF. Returns 1-based assigned UPF."""
        h = home_idx - 1
        proj = (self.load + cost) / self.cap
        up = np.arange(h + 1, self.n_upf)
        if self.allowed is not None:
            up = up[self.allowed[h, up]]
        if proj[h] <= self.threshold:
            chosen = h
        else:
            ok = up[proj[up] <= self.threshold] if up.size else up
            if ok.size:
                chosen = ok[np.argmin(proj[ok])]
            elif proj[h] <= 1.0:
                chosen = h
            else:
                cand = np.arange(h, self.n_upf) if self.allowed is None else np.concatenate(([h], up))
                chosen = cand[np.argmin(proj[cand])]
        self.load[chosen] += cost
        return chosen + 1


def balance(df, decision_col="upf_decision", cost_col=None, time_col=None,
            n_upf=None, window=1000, base_capacity=None, threshold=0.80,
            headroom=3.0, cost_transform="log", allowed=None):
    """
    Adds: upf_assigned, rerouted, upf_load_util.
    Non-UPF rows (malicious, control) keep their label and are skipped.
    """
    out = df.copy()
    if time_col and time_col in out.columns:
        out = out.sort_values(time_col, kind="stable")

    homes = out[decision_col].map(upf_index)
    if n_upf is None:
        n_upf = int(homes.dropna().max()) if homes.notna().any() else 1

    names = {}                                  # 3 -> "UPF_3_regional_embb"
    for lab, h in zip(out[decision_col].to_numpy(), homes.to_numpy()):
        if not pd.isna(h):
            names.setdefault(int(h), lab)

    lb = LoadBalancer(n_upf=n_upf, window=window, base_capacity=base_capacity,
                      threshold=threshold, headroom=headroom, allowed=allowed)
    if cost_col and cost_col in out.columns:
        costs = out[cost_col].astype(float).clip(lower=0).fillna(0).to_numpy()
        # byte/packet counts are heavy-tailed: tame them so a single huge flow
        # cannot blow past a UPF's capacity on its own
        if cost_transform == "log":
            costs = np.log1p(costs)
        elif cost_transform == "clip":
            costs = np.minimum(costs, np.percentile(costs, 99))
        if costs.mean() > 0:
            costs = costs / costs.mean()          # mean cost = 1
    else:
        costs = np.ones(len(out))

    decisions = out[decision_col].to_numpy()
    assigned, util = [], []
    n_upf_flows = 0                             # only UPF-bound flows count
    for lab, h, c in zip(decisions, homes.to_numpy(), costs):
        if pd.isna(h):                          # malicious / control: skip
            assigned.append(lab)
            util.append(np.nan)
            continue
        if n_upf_flows % window == 0:
            lb.reset_window()
        n_upf_flows += 1
        a = lb.route(int(h), c)
        assigned.append(names.get(a, f"UPF_{a}"))
        util.append(lb.load[a - 1] / lb.cap[a - 1])

    out["upf_assigned"] = assigned
    out["rerouted"] = out["upf_assigned"] != out[decision_col]
    out["upf_load_util"] = np.round(util, 4)
    return out


def summary(df, decision_col="upf_decision"):
    upf_rows = df[df[decision_col].map(upf_index).notna()]
    t = pd.DataFrame({
        "predicted": upf_rows[decision_col].value_counts(),
        "assigned": upf_rows["upf_assigned"].value_counts(),
    }).fillna(0).astype(int).sort_index()
    print("\n=== Load balancing summary (UPF-bound flows only) ===")
    print(t)
    print(f"Re-routed flows: {int(upf_rows['rerouted'].sum())} "
          f"({100 * upf_rows['rerouted'].mean():.2f}% of UPF-bound flows)")
    if len(upf_rows):
        print(upf_rows.groupby("upf_assigned")["upf_load_util"].max()
              .rename("peak_util_in_window"))
        over = int((upf_rows["upf_load_util"] > 1.0).sum())
        print(f"Flows assigned beyond 100% utilisation: {over}")
    return t
# =========================== end of LOAD BALANCER ===========================================


# ------------------------------------------------------------- standards + evaluation
# 3GPP TS 23.501 Table 5.7.4-1 packet delay budget (PDB) of each UPF's slice:
#   UPF_1 URLLC 5QI 82 = 10 ms | UPF_2 voice 5QI 1 = 100 ms | UPF_3 eMBB 5QI 8 = 300 ms
#   UPF_4 best-effort 5QI 9 = 300 ms.
# CN delay = ASSUMED RAN->UPF delay: edge / edge / regional / core (TS 23.501 notes use 1-20 ms).
SLICE_PDB_MS = {1: 10.0, 2: 100.0, 3: 300.0, 4: 300.0}
CN_DELAY_MS = {1: 2.0, 2: 2.0, 3: 10.0, 4: 20.0}
DELAY_SHARE = 0.5      # a UPF meets a slice's budget if its CN delay <= 50% of the PDB
N_UPF = 4
CN_DELAY_ARR = np.array([0.0] + [CN_DELAY_MS[i] for i in range(1, N_UPF + 1)])
PDB_ARR = np.array([1.0] + [SLICE_PDB_MS[i] for i in range(1, N_UPF + 1)])


def standards_allowed(n=N_UPF):
    """allowed[h,u]: UPF u+1 is bigger than home h+1 AND meets the home slice's delay budget."""
    m = np.zeros((n, n), dtype=bool)
    for h in range(n):
        for u in range(h + 1, n):
            m[h, u] = CN_DELAY_MS[u + 1] <= DELAY_SHARE * SLICE_PDB_MS[h + 1]
    return m


def add_routing_args(ap):
    ap.add_argument("--window", type=int, default=1000, help="UPF-bound flows per load window")
    ap.add_argument("--demand_col", default="TotPkts",
                    help="column used as a flow's load (TotPkts, TotBytes, ...); 'none' = every flow costs 1")
    ap.add_argument("--cost_transform", default="none", choices=["none", "log", "clip"],
                    help="'none' (default) keeps real units so loss can be measured; log/clip tame heavy tails "
                         "but then overload loss is not reported")
    ap.add_argument("--threshold", type=float, default=0.80, help="utilisation above which a UPF offloads")
    ap.add_argument("--headroom", type=float, default=3.0,
                    help="total capacity of all UPFs = headroom x window (mean flow cost = 1)")
    ap.add_argument("--base_capacity", type=float, default=None,
                    help="capacity of UPF_1 per window (UPF_k = k x this); overrides --headroom")
    ap.add_argument("--offload_policy", default="standards", choices=["standards", "unrestricted"],
                    help="which variant gets the detailed printout: 'standards' = offload only to UPFs that meet "
                         "the slice delay budget; 'unrestricted' = your original rule. Both are always compared.")


def _trim_to_full_windows(df, window):
    """Keep only complete windows (a partial last window would skew the window statistics)."""
    isu = df["upf_decision"].map(upf_index).notna().to_numpy()
    cum = np.cumsum(isu)
    n_full = int(cum[-1] // window) * window
    if n_full == 0:
        raise SystemExit(f"Only {int(cum[-1])} UPF-bound flows -- fewer than one window ({window}). Lower --window.")
    last = int(np.searchsorted(cum, n_full))
    return df.iloc[: last + 1], n_full // window


def _stats(df, window, threshold):
    homes = df["upf_decision"].map(upf_index)
    m = homes.notna().to_numpy()
    h = homes[m].astype(int).to_numpy()
    a = df["upf_assigned"][m].map(upf_index).astype(int).to_numpy()
    util = df["upf_load_util"][m].to_numpy(float)
    wid = np.arange(len(h)) // window
    delay_bad = CN_DELAY_ARR[a] > DELAY_SHARE * PDB_ARR[h]
    peak = [float(util[a == u].max()) if (a == u).any() else 0.0 for u in range(1, N_UPF + 1)]
    return {
        "rerouted_flows_%": 100 * float((a != h).mean()),
        f"flows_over_{int(threshold * 100)}%_util_%": 100 * float((util > threshold).mean()),
        "flows_over_100%_util_%": 100 * float((util > 1.0).mean()),
        "overloaded_windows_%": 100 * float(pd.Series(util > 1.0).groupby(wid).any().mean()),
        "slice_delay_violations_%": 100 * float(delay_bad.mean()),
    }, peak


def _packet_stats(v, window, cap_raw):
    """Packet accounting for one variant.
    * M[h,a] = packets predicted for UPF h+1 that were carried by UPF a+1.
    * overload loss (only if cap_raw is given): in every window each UPF carries at most cap_raw[u];
      the excess is tail-dropped, shared proportionally by the flows on that UPF in that window."""
    homes = v["upf_decision"].map(upf_index)
    m = homes.notna().to_numpy()
    h = homes[m].astype(int).to_numpy() - 1
    a = v["upf_assigned"][m].map(upf_index).astype(int).to_numpy() - 1
    pk = v["_pkts"].to_numpy(float)[m]
    dem = v["_demand"].to_numpy(float)[m]
    w = np.arange(len(h)) // window
    nw = int(w.max()) + 1
    M = np.zeros((N_UPF, N_UPF)); np.add.at(M, (h, a), pk)
    out = {"M": M, "offered_pk": float(pk.sum())}
    if cap_raw is not None:
        off = np.zeros((N_UPF, nw)); np.add.at(off, (a, w), dem)
        drop = np.maximum(off - cap_raw[:, None], 0.0)
        frac = np.divide(drop, off, out=np.zeros_like(off), where=off > 0)
        row_frac = frac[a, w]
        lost = pk * row_frac                                   # packets lost per flow
        true_user = v["true_label"].map(upf_index).notna().to_numpy()[m]
        out.update(
            dropped_pk=float(lost.sum()),
            overload_loss_pct=100 * float(lost.sum() / max(pk.sum(), 1e-12)),
            windows_with_loss_pct=100 * float((drop.sum(axis=0) > 0).mean()),
            dropped_per_upf=np.bincount(a, weights=lost, minlength=N_UPF),
            legit_overload_lost_pk=float(lost[true_user].sum()),
            unavoidable_pct=100 * float(np.maximum(off.sum(axis=0) - cap_raw.sum(), 0).sum() / max(off.sum(), 1e-12)),
        )
    return out


def _print_offload(name, ps):
    M = ps["M"]
    inten = M.sum(axis=1); kept = np.diag(M); moved = inten - kept; recv = M.sum(axis=0) - kept
    t = pd.DataFrame({
        "intended_pkts": inten, "kept_pkts": kept, "moved_out_pkts": moved,
        "moved_out_%": np.where(inten > 0, 100 * moved / np.maximum(inten, 1e-12), 0.0),
        "received_from_others_pkts": recv}, index=[f"UPF_{i}" for i in range(1, N_UPF + 1)])
    tot = pd.DataFrame({"intended_pkts": [inten.sum()], "kept_pkts": [kept.sum()], "moved_out_pkts": [moved.sum()],
                        "moved_out_%": [100 * moved.sum() / max(inten.sum(), 1e-12)],
                        "received_from_others_pkts": [recv.sum()]}, index=["ALL"])
    print(f"\n  PACKETS originally intended for each UPF and routed to others -- {name}")
    print(pd.concat([t, tot]).round(1).to_string())
    mat = pd.DataFrame(M, index=[f"from UPF_{i}" for i in range(1, N_UPF + 1)],
                       columns=[f"to UPF_{i}" for i in range(1, N_UPF + 1)])
    print("  packet matrix (rows = predicted/intended UPF, cols = UPF that carried them):")
    print(mat.round(0).astype(int).to_string())


def route_and_report(test_df, true_labels, pred_labels, args, out_json=None):
    if "TotPkts" not in test_df.columns:
        raise SystemExit("test_df has no TotPkts column -- needed for packet accounting.")
    df = pd.DataFrame({"upf_decision": list(pred_labels), "true_label": list(true_labels)})
    df["_pkts"] = pd.to_numeric(test_df["TotPkts"], errors="coerce").fillna(0).clip(lower=0).to_numpy(float)
    is_up = df["upf_decision"].map(upf_index).notna().to_numpy()
    if not is_up.any():
        raise SystemExit("No flow was predicted as a UPF class -- nothing to route.")

    cost_col, unit = None, "flows"
    if str(args.demand_col).lower() != "none":
        dem = pd.to_numeric(test_df[args.demand_col], errors="coerce").fillna(0).clip(lower=0).to_numpy(float)
        m_up = float(dem[is_up].mean()) or 1.0
        df["_demand"] = dem
        # the balancer scales costs to mean 1 over ALL rows; give the (never routed) non-UPF rows the
        # routed mean so that "mean cost = 1" means "mean over the routed flows"
        df["_cost"] = np.where(is_up, dem, m_up)
        cost_col, unit = "_cost", args.demand_col
    else:
        df["_demand"] = 1.0
        m_up = 1.0
    loss_ok = cost_col is not None and args.cost_transform == "none"

    kw = dict(cost_col=cost_col, n_upf=N_UPF, window=args.window, base_capacity=args.base_capacity,
              headroom=args.headroom, cost_transform=args.cost_transform)
    lb = LoadBalancer(n_upf=N_UPF, window=args.window, base_capacity=args.base_capacity,
                      threshold=args.threshold, headroom=args.headroom)
    cap_raw = lb.cap * m_up if loss_ok else None       # capacity in the units of --demand_col
    allowed_std = standards_allowed()

    runs = {
        "no balancing": balance(df, threshold=float("inf"), **kw),
        "balancing (your rule)": balance(df, threshold=args.threshold, **kw),
        "balancing + 3GPP delay limits": balance(df, threshold=args.threshold, allowed=allowed_std, **kw),
    }
    n_windows = _trim_to_full_windows(runs["no balancing"], args.window)[1]
    runs = {k: _trim_to_full_windows(v, args.window)[0] for k, v in runs.items()}
    n_used = n_windows * args.window

    print("\n" + "=" * 80)
    print("  LOAD-BASED ROUTING  (linear capacity: UPF_k = k x base; bigger UPFs take over smaller)")
    print("=" * 80)
    print(f"  {n_used} UPF-bound flows in {n_windows} full windows of {args.window} "
          f"| load = {args.demand_col} ({args.cost_transform}) | threshold {args.threshold}")
    if n_windows < 10:
        print(f"  NOTE: only {n_windows} windows -- percentages are coarse; use a smaller --window for stable results.")
    print("  capacity per window (cost units): " +
          "  ".join(f"UPF_{i + 1}={lb.cap[i]:.0f} ({i + 1}x)" for i in range(N_UPF)))
    if loss_ok:
        print(f"  capacity per window in {unit}:   " +
              "  ".join(f"UPF_{i + 1}={cap_raw[i]:,.0f}" for i in range(N_UPF)) +
              f"   (total = {args.headroom:g} x mean routed load per window)")
    else:
        print("  (overload loss is NOT measured: it needs --cost_transform none and a real --demand_col such as TotPkts)")
    print("  your rule: UPF_4 serves 4,3,2,1 | UPF_3 serves 3,2,1 | UPF_2 serves 2,1 | UPF_1 serves 1")
    print("  3GPP delay limits (offload only if CN delay <= 50% of the slice PDB):")
    slice_names = ["URLLC 5QI 82", "voice 5QI 1", "eMBB 5QI 8", "best-effort 5QI 9"]
    for h in range(N_UPF):
        tgt = [f"UPF_{u + 1}" for u in range(N_UPF) if allowed_std[h, u]]
        print(f"    UPF_{h + 1} ({slice_names[h]}, PDB {SLICE_PDB_MS[h + 1]:.0f} ms) may offload to: {tgt if tgt else 'nobody'}")

    detail_key = "balancing + 3GPP delay limits" if args.offload_policy == "standards" else "balancing (your rule)"
    print(f"\n  >>> detailed view: {detail_key}")
    summary(runs[detail_key])

    stats, peaks, pstats = {}, {}, {}
    for k, v in runs.items():
        stats[k], peaks[k] = _stats(v, args.window, args.threshold)
        pstats[k] = _packet_stats(v, args.window, cap_raw)
    pd.set_option("display.width", 220); pd.set_option("display.max_columns", 20)
    print("\n  Comparison on identical traffic:")
    print(pd.DataFrame(stats).T.round(2).to_string())
    print("\n  Peak utilisation reached by each UPF (1.0 = full capacity):")
    print(pd.DataFrame(peaks, index=[f"UPF_{i}" for i in range(1, N_UPF + 1)]).T.round(3).to_string())

    # ------------------------------------------------------------------ packets rerouted
    for k in ("balancing (your rule)", "balancing + 3GPP delay limits"):
        _print_offload(k, pstats[k])

    # ------------------------------------------------------------------ packet loss
    any_v = runs["no balancing"]
    pk_all = any_v["_pkts"].to_numpy(float)
    t_user = any_v["true_label"].map(upf_index).notna().to_numpy()
    p_user = any_v["upf_decision"].map(upf_index).notna().to_numpy()
    t_mal = any_v["true_label"].to_numpy() == "NOT_APPLICABLE_MALICIOUS"
    legit_pk = float(pk_all[t_user].sum())
    blocked_pk = float(pk_all[t_user & ~p_user].sum())
    mal_pk = float(pk_all[t_mal].sum())
    mal_in_pk = float(pk_all[t_mal & p_user].sum())
    loss_rows = {}
    print("\n  " + "-" * 76)
    print("  PACKET LOSS")
    print("  " + "-" * 76)
    print(f"  (a) CLASSIFIER loss -- legitimate packets predicted malicious/control, never routed to a UPF:")
    print(f"      {blocked_pk:,.0f} of {legit_pk:,.0f} legitimate packets = {100 * blocked_pk / max(legit_pk, 1e-12):.2f}%"
          f"   (same for every routing variant)")
    print(f"      malicious packets admitted to a UPF: {mal_in_pk:,.0f} of {mal_pk:,.0f} = "
          f"{100 * mal_in_pk / max(mal_pk, 1e-12):.2f}%  (they also consume UPF capacity)")
    if loss_ok:
        floor = pstats["no balancing"]["unavoidable_pct"]
        for k in runs:
            ps = pstats[k]
            deliv = legit_pk - blocked_pk - ps["legit_overload_lost_pk"]
            loss_rows[k] = {
                "offered_pkts": ps["offered_pk"], "dropped_pkts": ps["dropped_pk"],
                "overload_loss_%": ps["overload_loss_pct"], "windows_with_loss_%": ps["windows_with_loss_pct"],
                "legit_pkts_dropped_by_overload": ps["legit_overload_lost_pk"],
                "legit_pkts_delivered_end_to_end_%": 100 * deliv / max(legit_pk, 1e-12)}
        print(f"\n  (b) OVERLOAD loss -- packets above a UPF's capacity per window (tail drop):")
        print(pd.DataFrame(loss_rows).T.round(3).to_string())
        print(f"      minimum possible overload loss with perfect balancing (total demand above total capacity): {floor:.3f}%")
        print("      packets dropped per UPF:")
        print(pd.DataFrame({k: pstats[k]["dropped_per_upf"] for k in runs},
                           index=[f"UPF_{i}" for i in range(1, N_UPF + 1)]).T.round(0).astype(int).to_string())
        print("      'legit_pkts_delivered_end_to_end_%' = legitimate packets that were neither blocked by the classifier"
              " nor dropped by overload.")
    else:
        print("\n  (b) OVERLOAD loss: not measured (see note above).")

    impact = {
        "legit_user_flows_blocked_or_diverted_%": 100 * float((t_user & ~p_user).sum() / max(t_user.sum(), 1)),
        "malicious_flows_admitted_to_a_UPF_%": 100 * float((t_mal & p_user).sum() / max(t_mal.sum(), 1)),
        "legit_flows_sent_to_wrong_slice_%": 100 * float(
            (t_user & p_user & (any_v["true_label"].to_numpy() != any_v["upf_decision"].to_numpy())).sum() / max(t_user.sum(), 1)),
    }
    print("\n  Effect of classifier errors on routing (flow counts, relative to true class):")
    for k, v in impact.items():
        print(f"    {k:<44s}{v:6.2f}")

    if out_json:
        def clean(o):
            if isinstance(o, dict):
                return {str(k): clean(v) for k, v in o.items()}
            if isinstance(o, (np.ndarray, list, tuple)):
                return [clean(x) for x in o]
            if isinstance(o, (np.floating, np.integer)):
                return o.item()
            return o
        with open(out_json, "w") as f:
            json.dump(clean({
                "config": {"window": args.window, "full_windows": n_windows, "threshold": args.threshold,
                           "demand_col": args.demand_col, "cost_transform": args.cost_transform,
                           "capacity_per_window_cost_units": lb.cap,
                           "capacity_per_window_raw": cap_raw if cap_raw is not None else None,
                           "cn_delay_ms": CN_DELAY_MS, "slice_pdb_ms": SLICE_PDB_MS, "delay_share": DELAY_SHARE},
                "variants": stats, "peak_util": peaks,
                "packet_matrix": {k: pstats[k]["M"] for k in runs},
                "classifier_loss": {"legit_pkts": legit_pk, "blocked_pkts": blocked_pk,
                                    "malicious_pkts_admitted": mal_in_pk, "malicious_pkts": mal_pk},
                "overload_loss": loss_rows, "classifier_error_impact": impact}), f, indent=2)
        print(f"\n  Saved routing results to {out_json}")
    return {"variants": stats, "loss": loss_rows, "impact": impact}


# -------------------------------- standalone: route using already-trained, saved models
def main():
    from sklearn.model_selection import train_test_split
    ap = argparse.ArgumentParser(description="Load-based routing from saved models (no retraining)")
    ap.add_argument("--prefix", required=True, help="--out_prefix used at training, e.g. minibatch_gan_s1")
    ap.add_argument("--csv", default="data/upf_5gnidd.csv")
    ap.add_argument("--nrows", type=int, default=None, help="same value as used at training")
    ap.add_argument("--seed", type=int, default=42, help="same value as used at training")
    add_routing_args(ap)
    a = ap.parse_args()

    from diffusion_gan import DiffusionGANClassifier
    from features import build_combined_features
    from preprocessing import TARGET_COL, load_dataframe

    df = load_dataframe(a.csv)
    if a.nrows:
        df = df.sample(n=min(a.nrows, len(df)), random_state=a.seed).reset_index(drop=True)
    _, test_df = train_test_split(df, test_size=0.2, stratify=df[TARGET_COL], random_state=a.seed)

    with open(f"{a.prefix}_model1.pkl", "rb") as f:
        m1 = pickle.load(f)
    with open(f"{a.prefix}_app_preprocessor.pkl", "rb") as f:
        app_pre = pickle.load(f)
    clf = DiffusionGANClassifier.load(f"{a.prefix}_model2.pt")
    X_te, y_te, _ = build_combined_features(test_df, m1["preprocessor"], m1["kmeans"], app_pre)
    preds = clf.predict(X_te)
    names = app_pre.class_names
    route_and_report(test_df, [names[i] for i in y_te], [names[i] for i in preds], a,
                     out_json=f"{a.prefix}_routing.json")


if __name__ == "__main__":
    main()