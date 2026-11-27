"""ibm_gap_locate_v1 (docs/ibm_gap_locate_v1/PROTOCOL.md): where does the remaining utility gap between a detector trained on
real rows and one trained on the adopted stack RA sit? No hypothesis about the cause: the gap is re-measured while the
detector is denied one feature group at a time, the rows of one side are swapped for real ones, and the two detectors'
reliance on each group and their disagreements on the real dev table are read out.
Diagnosis only: no model change, no training of generators, no sampling, CPU. The sealed test split and the confirmation-year
tables are never read. Detector = the registered `stable` detector; feature views `reg` (registered) and `e1` (registered in
ibm_counterparty_v1).
    cd /home/ssd-990/soobeenkim/DataGeneration && OMP_NUM_THREADS=4 ./run python scripts/run_ibm_gap_locate.py --jobs 6
    python scripts/run_ibm_gap_locate.py --smoke      # random toy frames, no data read, nothing written
"""
import hashlib, json, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from benchmarks import fraud_utility as fu  # noqa: E402
import run_ibm_counterparty as cp  # noqa: E402

SF = ROOT / "artifacts"; IBM = SF / "ibm_tabformer_v1"; RUNS = SF / "ibm_normal_impl_v1/runs"; OUT = ROOT / "docs/ibm_gap_locate_v1"
C = "entity_id"; SEED, N_DEV, REPS, TOP = 20261129, 240, 2, 0.01
GENS = [(fs, gs) for fs, seeds in {20261108: [*range(20261100, 20261104), *range(20261200, 20261208)],
                                   20261109: [*range(20261110, 20261114), *range(20261300, 20261308)]}.items() for gs in seeds]  # the 24 independent dev generations of RA
L1_SHARE, L1_RATIO, L2_SHARE, SIDE = .40, .05, .25, .60
G = {}  # filled in the parent before the pool is forked: TEST, TRAIN, IDS, VIEWS, GROUPS, SMOKE


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def groups(reg):
    g = dict(amount=["log_amount", "amount_vs_med20", "mean_log_amount_5", "log_amount_lag1", "log_amount_lag2", "log_amount_lag3"],
             gap=["log_gap", "gap_vs_med20"], cust_merchant=["seen_merchant", "seen_merchants_5"], position=["log_position"],
             category=[c for c in reg if c.startswith("cat_")] + ["same_category_5"], channel=[c for c in reg if c.startswith("chan_")])
    assert sorted(sum(g.values(), [])) == sorted(reg), "the registered columns must be split exactly once"
    m = dict(m_volume=["mo_log_cnt", "mo_log_cust", "mo_log_recent7", "mo_recent_share"], m_amount=["mo_amount_dev"], m_channel=["mo_chan_share"],
             m_category=["mo_cat_share"], m_fraud=list(cp.E1))
    assert sorted(sum(m.values(), [])) == sorted(cp.E0 + cp.E1)
    return dict(reg=g, e1={**g, **m})


def one_draw(i):
    """All fits of one paired draw: a real train subset of N_DEV customers and one RA generation."""
    t0 = time.time(); test = G["TEST"]; yt = test.y.to_numpy(); rng = np.random.default_rng(SEED + 500 + i)
    pick = np.random.default_rng(SEED + 100 + i).choice(G["IDS"], size=G["N"], replace=False)
    real, _ = cp.build(G["TRAIN"][G["TRAIN"][C].isin(pick)])
    if G["SMOKE"]:
        syn, _ = cp.build(cp.toy(50 + i, G["N"]))
    else:
        fs, gs = GENS[i]; syn, _ = cp.build(pd.read_parquet(RUNS / f"RA_{fs}" / f"generated_validation_{gs}.parquet"))
    fits, rel, scores = [], [], {}

    def fit(train, cols):
        clf = fu.fit(train, cols, detector="stable"); p = clf.predict_proba(test[cols].to_numpy())[:, 1]
        return clf, p, float(average_precision_score(yt, p)), float((p >= np.quantile(p, 1 - TOP))[yt == 1].mean())

    for view, cols in G["VIEWS"].items():
        tabs = dict(RR=real, SS=syn, SfRn=pd.concat([syn[syn.y == 1], real[real.y == 0]], ignore_index=True),
                    RfSn=pd.concat([real[real.y == 1], syn[syn.y == 0]], ignore_index=True))
        for kind, tr in tabs.items():
            clf, p, a, r = fit(tr, cols); fits.append(dict(draw=i, view=view, kind=kind, group="all", auprc=a, recall_top1=r, train_fraud=int(tr.y.sum())))
            if kind in ("RR", "SS"):
                scores[(view, kind)] = p.astype(np.float32); X = test[cols].to_numpy()
                for gname, gcols in G["GROUPS"][view].items():  # reliance: how much the detector loses when the group is scrambled on the real dev table
                    idx = [cols.index(c) for c in gcols]; d = []
                    for _ in range(REPS):
                        Xp = X.copy(); Xp[:, idx] = X[rng.permutation(len(X))][:, idx]; d.append(a - average_precision_score(yt, clf.predict_proba(Xp)[:, 1]))
                    rel.append(dict(draw=i, view=view, kind=kind, group=gname, auprc_drop=float(np.mean(d))))
        for gname, gcols in G["GROUPS"][view].items():  # the gap when the detector cannot see the group
            wo = [c for c in cols if c not in gcols]
            for kind in ("RR", "SS"):
                _, _, a, r = fit(tabs[kind], wo); fits.append(dict(draw=i, view=view, kind=kind, group=gname, auprc=a, recall_top1=r, train_fraud=int(tabs[kind].y.sum())))
    print("draw", i, {f"{v}:{k}": round(next(f["auprc"] for f in fits if f["view"] == v and f["kind"] == k and f["group"] == "all"), 3) for v in G["VIEWS"] for k in ("RR", "SS")},
          round(time.time() - t0), "s", flush=True)
    return fits, rel, scores


def contrast(d):
    d = np.asarray(d, float); return dict(n=int(len(d)), mean=float(d.mean()), se=float(d.std(ddof=1) / np.sqrt(len(d))) if len(d) > 1 else float("nan"), positive=int((d > 0).sum()))


def describe(test, cols, a, b, name_a, name_b, lines):
    """Aggregate description of two row sets of the real dev table: standardized mean differences and a depth-3 tree."""
    from sklearn.tree import DecisionTreeClassifier, export_text
    lines.append(f"{name_a}: {int(a.sum())} rows, {name_b}: {int(b.sum())} rows")
    if a.sum() < 10 or b.sum() < 10:
        lines.append("  too few rows to describe"); return
    X = test[cols].to_numpy(dtype=float); sd = np.nanstd(X[a | b], axis=0); sd[sd == 0] = 1
    d = (np.nanmean(X[a], axis=0) - np.nanmean(X[b], axis=0)) / sd; o = np.argsort(-np.abs(np.nan_to_num(d)))[:10]
    for j in o:
        lines.append(f"  {cols[j]:22s} {name_a} {np.nanmean(X[a][:, j]):9.3f}  {name_b} {np.nanmean(X[b][:, j]):9.3f}  d = {d[j]:+.2f}")
    m = a | b; tree = DecisionTreeClassifier(max_depth=3, min_samples_leaf=max(5, int(.02 * m.sum())), class_weight="balanced", random_state=SEED)
    tree.fit(np.nan_to_num(X[m], nan=-1.0), a[m].astype(int)); lines.append(f"  tree (1 = {name_a}; missing values shown as -1):")
    lines.extend("    " + s for s in export_text(tree, feature_names=cols, decimals=2).splitlines())


def main():
    smoke = "--smoke" in sys.argv; t0 = time.time(); jobs = int(sys.argv[sys.argv.index("--jobs") + 1]) if "--jobs" in sys.argv else 1
    if smoke:
        train_raw, dev_raw, n, draws = cp.toy(1, 120), cp.toy(2, 40), 40, 2
    else:
        OUT.mkdir(parents=True, exist_ok=True); src = dict(train=IBM / "prepared/train.parquet", dev=IBM / "prepared/validation.parquet")
        train_raw = pd.read_parquet(src["train"]); dev_raw = pd.read_parquet(src["dev"]); n, draws = N_DEV, len(GENS)
        assert draws == 24 and not set(train_raw[C]) & set(dev_raw[C]) and train_raw[C].nunique() == 1000 and dev_raw[C].nunique() == N_DEV
        assert all((RUNS / f"RA_{fs}" / f"generated_validation_{gs}.parquet").exists() for fs, gs in GENS), "a registered generation is missing"
    fu.configure(dev_raw); reg = fu.select_columns(list(fu.ROW) + fu.HISTORY, "all"); test, _ = cp.build(dev_raw)
    G.update(TEST=test, TRAIN=train_raw, IDS=np.sort(train_raw[C].unique()), N=n, SMOKE=smoke, VIEWS=dict(reg=reg, e1=reg + cp.E0 + cp.E1), GROUPS=groups(reg))
    if jobs > 1:
        with ProcessPoolExecutor(max_workers=jobs) as ex:  # forked after G is filled
            res = list(ex.map(one_draw, range(draws)))
    else:
        res = [one_draw(i) for i in range(draws)]
    fits = pd.DataFrame([r for f, _, _ in res for r in f]); rel = pd.DataFrame([r for _, rl, _ in res for r in rl]); yt = test.y.to_numpy()
    summary = dict(draws=draws); lines = []
    for view in G["VIEWS"]:
        f = fits[fits.view == view]; w = f[f.group == "all"].pivot(index="draw", columns="kind", values="auprc"); gap = w.RR - w.SS
        v = dict(RR=contrast(w.RR), SS=contrast(w.SS), gap=contrast(gap), ratio=float(w.SS.mean() / w.RR.mean()),
                 recovered_by_real_normal=float((w.SfRn - w.SS).mean() / gap.mean()), recovered_by_real_fraud=float((w.RfSn - w.SS).mean() / gap.mean()),
                 SfRn=contrast(w.SfRn), RfSn=contrast(w.RfSn), groups={})
        for gname in G["GROUPS"][view]:
            x = f[f.group == gname].pivot(index="draw", columns="kind", values="auprc"); gwo = x.RR - x.SS; r = rel[(rel.view == view) & (rel.group == gname)].pivot(index="draw", columns="kind", values="auprc_drop")
            v["groups"][gname] = dict(RR_without=float(x.RR.mean()), SS_without=float(x.SS.mean()), gap_without=contrast(gwo), gap_change=contrast(gap - gwo),
                                      share_of_gap=float((gap - gwo).mean() / gap.mean()), ratio_without=float(x.SS.mean() / x.RR.mean()),
                                      ratio_change=float(x.SS.mean() / x.RR.mean() - w.SS.mean() / w.RR.mean()),
                                      reliance_real=float(r.RR.mean()), reliance_RA=float(r.SS.mean()), reliance_diff=contrast(r.RR - r.SS))
        summary[view] = v
        # disagreement of the two detectors on the real dev table (scores averaged over the draws)
        sR = np.mean([s[(view, "RR")] for _, _, s in res], axis=0); sS = np.mean([s[(view, "SS")] for _, _, s in res], axis=0)
        aR = sR >= np.quantile(sR, 1 - TOP); aS = sS >= np.quantile(sS, 1 - TOP); fr = yt == 1; nm = ~fr; cols = G["VIEWS"]["e1"]
        v["disagreement"] = dict(fraud_rows=int(fr.sum()), caught_by_both=int((fr & aR & aS).sum()), real_only=int((fr & aR & ~aS).sum()), RA_only=int((fr & aS & ~aR).sum()),
                                 missed_by_both=int((fr & ~aR & ~aS).sum()), false_alarms_real=int((nm & aR).sum()), false_alarms_RA=int((nm & aS).sum()),
                                 false_alarms_RA_only=int((nm & aS & ~aR).sum()), false_alarms_real_only=int((nm & aR & ~aS).sum()),
                                 auprc_mean_score_real=float(average_precision_score(yt, sR)), auprc_mean_score_RA=float(average_precision_score(yt, sS)))
        lines.append(f"===== view {view}: fraud rows the real-trained detector alerts on and the RA-trained one does not, against those both alert on")
        describe(test, cols, fr & aR & ~aS, fr & aR & aS, "real_only", "both", lines)
        lines.append(f"===== view {view}: normal rows only the RA-trained detector alerts on, against normal rows only the real-trained one alerts on")
        describe(test, cols, nm & aS & ~aR, nm & aR & ~aS, "RA_only_alarm", "real_only_alarm", lines)
        print(view, "RR", round(v["RR"]["mean"], 4), "SS", round(v["SS"]["mean"], 4), "gap", round(v["gap"]["mean"], 4), "+-", round(v["gap"]["se"], 4),
              "normal", round(v["recovered_by_real_normal"], 3), "fraud", round(v["recovered_by_real_fraud"], 3), flush=True)
        print(pd.DataFrame({k: {c: (x[c] if not isinstance(x[c], dict) else x[c]["mean"]) for c in ("RR_without", "SS_without", "gap_without", "share_of_gap", "ratio_change", "reliance_real", "reliance_RA")}
                            for k, x in v["groups"].items()}).T.round(4).to_string(), flush=True)
    # pre-registered judgments (primary view: reg)
    def hit(view, gname, share):
        x = summary[view]["groups"][gname]; return bool(x["share_of_gap"] >= share and x["gap_change"]["mean"] > 2 * x["gap_change"]["se"] and x["ratio_change"] >= L1_RATIO)
    cand = [g for g in G["GROUPS"]["reg"] if g != "position" and hit("reg", g, L1_SHARE)]
    l2 = {g: bool(summary["e1"]["groups"][g]["share_of_gap"] >= L2_SHARE) for g in cand}
    side = {v: ("normal rows" if summary[v]["recovered_by_real_normal"] >= SIDE else "fraud rows" if summary[v]["recovered_by_real_fraud"] >= SIDE else "neither side alone") for v in G["VIEWS"]}
    summary["judgment"] = dict(L1_concentrated_groups=cand, L1=bool(cand), L2_same_place_in_e1=l2, position_share_reg=summary["reg"]["groups"]["position"]["share_of_gap"],
                               side=side, overall="concentrated" if cand else "diffuse")
    print(json.dumps(summary["judgment"], indent=1)); print("\n".join(lines))
    if smoke:
        print("smoke ok", round(time.time() - t0, 1), "s"); return
    fits.to_csv(OUT / "FITS.csv", index=False); rel.to_csv(OUT / "RELIANCE.csv", index=False); (OUT / "DISAGREEMENT.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    json.dump(summary, open(OUT / "SUMMARY.json", "w"), indent=1, ensure_ascii=False)
    json.dump(dict(sources={k: str(v) for k, v in src.items()}, source_sha256={k: sha(v) for k, v in src.items()}, protocol_sha256=sha(OUT / "PROTOCOL.md"), script_sha256=sha(__file__),
                   counterparty_script_sha256=sha(ROOT / "scripts/run_ibm_counterparty.py"), fraud_utility_sha256=sha(ROOT / "benchmarks/fraud_utility.py"), seed=SEED, draws=draws,
                   generations=[f"RA_{fs}/generated_validation_{gs}.parquet" for fs, gs in GENS], jobs=jobs, test_read=False, seconds=round(time.time() - t0),
                   created_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())), open(OUT / "RUN.json", "w"), indent=1)


if __name__ == "__main__":
    main()
