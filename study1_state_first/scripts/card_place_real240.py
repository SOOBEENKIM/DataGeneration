"""card_place_v1, PROTOCOL.md section 25: the real reference at the size of a generated table.

    python -I study1_state_first/scripts/card_place_real240.py check             # one draw with a seed outside the registered list; prints row counts and seconds only (no detection value is printed or written)
    python -I study1_state_first/scripts/card_place_real240.py run [--jobs 4]    # the 20 registered draws of 240 train customers + the whole train table (check against the stored values)

A draw = 240 of the 1,000 train customers without replacement, with all of their real 2013 transactions. Each draw is scored the way a generated table is:
card_place_eval.feats_v2 -> the detector (`stable`, registered; `logistic`, section 22) -> the development customers. No generator is trained, nothing is generated.
The development table is read as in the registered evaluation (card_place_eval._init). No test file is read.
reports/UTILITY_real240.csv and reports/REAL240.json hold numbers only.
"""
import argparse, json, sys, time, warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import card_place_eval as ce  # noqa: E402

REPORTS = ce.REPORTS; N_CUST = 240; DRAWS = 20; SEED = 20261220; CHECK_SEED = 20269901; DETS = ["stable", "logistic"]; SETS = ["v2", "old"]
K = [f"{d}_{s}_{m}" for d in DETS for s in SETS for m in ("auprc", "caught_card_present", "caught_online")]
_TRAIN = None


def draws(seed, n):
    ids = np.sort(pd.read_parquet(ce.TRAIN, columns=["entity_id"]).entity_id.unique()); assert len(ids) == 1000; rng = np.random.default_rng(seed)
    return [np.sort(rng.choice(ids, N_CUST, replace=False)) for _ in range(n)]


def _init(threads):
    global _TRAIN
    ce._init(threads); _TRAIN = pd.read_parquet(ce.TRAIN)


def _score(job):
    import benchmarks.fraud_utility as fu
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.metrics import average_precision_score
    name, ids = job; t0 = time.time(); sub = _TRAIN if ids is None else _TRAIN[_TRAIN.entity_id.isin(ids)].reset_index(drop=True)
    fr = pd.to_numeric(sub.event_is_fraud, errors="coerce").eq(1); on_tr = sub.use_chip.astype(str).eq(ce.ONLINE)
    out = dict(draw=name, train_customers=int(sub.entity_id.nunique()), train_events=int(len(sub)), train_fraud=int(fr.sum()), train_fraud_card_present=int((fr & ~on_tr).sum()), train_fraud_online=int((fr & on_tr).sum()), train_fraud_customers=int(sub.entity_id[fr].nunique()))
    tr = ce.feats_v2(sub); assert int(tr.y.sum()) == out["train_fraud"]; t = ce._TEST; y = t.y.to_numpy(); yb = y.astype(bool); online = t[f"chan_{ce.ONLINE}"].to_numpy() == 1; k = int(round(.01 * len(t)))
    for det in DETS:
        for s in SETS:
            cols = ce._SETS[s]; X = t[cols].to_numpy()
            if det == "stable":      # as card_place_eval._score
                clf = fu.fit(tr, cols, detector="stable"); p = clf.predict_proba(X)[:, 1]
            else:      # as card_place_boot._score (section 22): missing values -> 0
                with warnings.catch_warnings(record=True) as w:
                    warnings.simplefilter("always"); clf = fu.fit(tr, cols, detector=det); p = clf.predict_proba(np.nan_to_num(X.astype(float), nan=0.0))[:, 1]
                out[f"{det}_{s}_convergence_warning"] = int(any(issubclass(x.category, ConvergenceWarning) for x in w))
            al = np.zeros(len(t), bool); al[np.argsort(-p, kind="stable")[:k]] = True
            out[f"{det}_{s}_auprc"] = float(average_precision_score(y, p)); out[f"{det}_{s}_caught_card_present"] = float(al[yb & ~online].mean()); out[f"{det}_{s}_caught_online"] = float(al[yb & online].mean())
    out["seconds"] = round(time.time() - t0, 1); return out


def cmd_check(a):
    _init(a.threads); r = _score(("check", draws(CHECK_SEED, 1)[0]))
    print(json.dumps({k: r[k] for k in ("train_customers", "train_events", "train_fraud", "train_fraud_card_present", "train_fraud_online", "train_fraud_customers", "seconds")}), "values_finite", bool(np.isfinite([r[k] for k in K]).all()))


def cmd_run(a):
    from concurrent.futures import ProcessPoolExecutor
    jobs = [(i, d) for i, d in enumerate(draws(SEED, DRAWS))] + [("all", None)]
    with ProcessPoolExecutor(max_workers=a.jobs, initializer=_init, initargs=(a.threads,)) as pool:
        rows = list(pool.map(_score, jobs))
    t = pd.DataFrame(rows); t.to_csv(REPORTS / "UTILITY_real240.csv", index=False); d = t[t.draw.astype(str).ne("all")]; full = t[t.draw.astype(str).eq("all")].iloc[0]
    stored = json.loads((REPORTS / "UTILITY_REAL.json").read_text()); lg = pd.read_csv(REPORTS / "UTILITY_det_logistic.csv"); lg = lg[lg.arm.eq("real_train")].iloc[0]; diff = {}
    for s in SETS:
        for m in ("auprc", "caught_card_present", "caught_online"):
            diff[f"stable_{s}_{m}"] = abs(float(full[f"stable_{s}_{m}"]) - float(stored[f"{s}_{m}"])); diff[f"logistic_{s}_{m}"] = abs(float(full[f"logistic_{s}_{m}"]) - float(lg[f"{s}_{m}"]))
    side = ["train_events", "train_fraud", "train_fraud_card_present", "train_fraud_online", "train_fraud_customers"]
    summ = lambda c: dict(mean=float(d[c].mean()), std=float(d[c].std(ddof=1)), min=float(d[c].min()), max=float(d[c].max()), per_draw=[float(x) for x in d[c]])
    rep = dict(section="PROTOCOL 25", customers_per_draw=N_CUST, draws=int(len(d)), seed=SEED, detectors=DETS,
               whole_train_table=dict(values={k: float(full[k]) for k in K}, max_abs_difference_from_the_stored_values=float(max(diff.values())), same_as_the_stored_values=bool(max(diff.values()) < 1e-9), differences=diff),
               draws_side={c: summ(c) for c in side}, draws_values={c: summ(c) for c in K}, logistic_convergence_warnings={s: int(d[f"logistic_{s}_convergence_warning"].sum()) for s in SETS}, seconds_per_draw_median=float(d.seconds.median()))
    (REPORTS / "REAL240.json").write_text(json.dumps(rep, indent=1), encoding="utf-8"); print(json.dumps(rep["whole_train_table"], indent=1))
    for c in side + K:
        v = summ(c); print(c, round(v["mean"], 4), "+-", round(v["std"], 4), "[", round(v["min"], 4), round(v["max"], 4), "]")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("command", choices=["check", "run"]); ap.add_argument("--jobs", type=int, default=4); ap.add_argument("--threads", type=int, default=3); a = ap.parse_args()
    {"check": cmd_check, "run": cmd_run}[a.command](a)
