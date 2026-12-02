"""onset_calendar_v1 runner (study1_state_first/onset_calendar_v1/PROTOCOL.md). Runs on this PC (GPU environment artifacts/envs/argn_gpu).

    python -I study1_state_first/scripts/onset_calendar_run.py prepare              # CPU: fits the onset offsets by record decile on the train table (+ held-out likelihood)
    python -I ... generate --fit 20261108 [--seeds ...] [--smoke]                  # GPU: the adopted stack (T of fraud_branch_v1) with the onset factor in the label module
    python -I ... check [--smoke]                                                   # CPU: where in the record fraud rows fall, generated tables against the train table (no detector)
    python -I ... decode --fit 20261108 ; evaluate --fit 20261108 ; summary
Arm O / OA = adopted stack + onset factor. Comparison arm T / TA = the adopted stack, generated on this PC in fraud_branch_v1 (same fits, seeds, device).
Outputs: artifacts/study1/onset_calendar_v1 (git-ignored); small reports in study1_state_first/onset_calendar_v1/reports.
Reads train customers for the factor; the development table only in `evaluate` (the registered development evaluation); never a test file.
"""
import argparse
import json
import logging
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import fraud_branch_run as fr  # noqa: E402
from fraud_branch_run import NATIVE, TABLE, digest, write, seeds_of  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

OUT = ROOT / "artifacts/study1/onset_calendar_v1"; REPORTS = ROOT / "study1_state_first/onset_calendar_v1/reports"; LABEL_TABLE = OUT / "label_table.json"
ARMS = ("O",); DECODED = {"OA": "O"}; FITS = (20261108, 20261109); L2S = (.03, .1, .3, 1.0)
ADOPTED = ROOT / "artifacts/study1/fraud_branch_v1/runs"; RUNS = OUT / "runs"


def table_path(arm, fs, gs):
    return (ADOPTED if arm in ("T", "TA") else RUNS) / f"{arm}_{fs}" / f"generated_validation_{gs}.parquet"


def _rows(d):
    """Per row: label, previous label, row number, decile of the position in the record (the engine's SDEC: floor(10 * index / length), at most 9)."""
    d = d.sort_values(["entity_id", "event_index"], kind="stable").reset_index(drop=True); y = pd.to_numeric(d.event_is_fraud, errors="coerce").fillna(0).astype(int).eq(1).astype(int); g = d.entity_id
    n = d.groupby("entity_id").cumcount(); L = d.groupby("entity_id").entity_id.transform("size"); prev = y.groupby(g).shift()
    return pd.DataFrame(dict(entity_id=g, y=y, prev=prev, n=n, length=L, decile=np.minimum(9, (10 * n / L).astype(int)), position=n))


def _onset_rows(r, table):
    """Rows whose previous label is 0: the label, the table's probability of a start, whether a fraud came earlier, the decile."""
    from benchmarks.argn_generation_module import MAX_AGE
    d = r; g = d.entity_id; boundary = g.ne(g.shift()) | d.y.ne(d.y.shift()); age = d.groupby(boundary.cumsum()).cumcount() + 1; prev_age = age.groupby(g).shift(); ever = (d.y.groupby(g).cumsum() - d.y).gt(0).astype(int)
    m = d.prev.eq(0).to_numpy(); T = np.asarray(table["table"]); e = ever[m].to_numpy(); p = np.clip(T[1, prev_age[m].clip(upper=MAX_AGE).astype(int).to_numpy(), e], 1e-9, 1 - 1e-9)
    return dict(y=d.y[m].to_numpy().astype(float), logit=np.log(p) - np.log1p(-p), ever=e, decile=d.decile[m].to_numpy())


def _fit_offsets(o, l2, which=(0, 1)):
    """One offset per (ever, decile) on the logit of the table's probability, by penalised maximum likelihood (Newton). `which`: the values of `ever` that get offsets."""
    b = np.zeros((2, 10))
    for e in which:
        for dc in range(10):
            m = (o["ever"] == e) & (o["decile"] == dc); y = o["y"][m]; z = o["logit"][m]; x = 0.0
            for _ in range(200):
                q = 1 / (1 + np.exp(-(z + x))); g = (y - q).sum() - l2 * x; h = (q * (1 - q)).sum() + l2; step = g / h; x += float(np.clip(step, -2, 2))
                if abs(step) < 1e-10:
                    break
            b[e, dc] = x
    return b


def _loglik(o, b=None):
    z = o["logit"] + (b[o["ever"], o["decile"]] if b is not None else 0.0); ll = o["y"] * -np.log1p(np.exp(-z)) + (1 - o["y"]) * -np.log1p(np.exp(z))
    return dict(per_row=float(ll.mean()), per_start=float(ll.sum() / max(1.0, o["y"].sum())), first_starts_only_per_start=float(ll[o["ever"] == 0].sum() / max(1.0, o["y"][o["ever"] == 0].sum())))


def cmd_prepare(a):
    from benchmarks.argn_generation_module import fit_table
    t0 = time.time(); train = pd.read_parquet(NATIVE / "prepared/train.parquet"); r = _rows(train); even = train[train.entity_id % 2 == 0]; te = fit_table(even)
    oe = _onset_rows(_rows(even), te); oo = _onset_rows(_rows(train[train.entity_id % 2 == 1]), te); held = {"table": _loglik(oo)}
    for l2 in L2S:
        held[f"offsets for first starts only, l2={l2}"] = _loglik(oo, _fit_offsets(oe, l2, which=(0,))); held[f"offsets for first and later starts, l2={l2}"] = _loglik(oo, _fit_offsets(oe, l2))
    best = max((k for k in held if k != "table"), key=lambda k: held[k]["per_row"]); l2 = float(best.split("=")[1]); which = (0,) if "only" in best else (0, 1)
    table = json.loads(TABLE.read_text()); assert "onset_by_decile" not in table; o = _onset_rows(r, table); b = _fit_offsets(o, l2, which); table["onset_by_decile"] = b.tolist(); OUT.mkdir(parents=True, exist_ok=True); write(LABEL_TABLE, table)
    y = r.y.eq(1); first = r[y].groupby("entity_id").position.min(); cnt = lambda e: [int(((o["ever"] == e) & (o["decile"] == dc)).sum()) for dc in range(10)]; st = lambda e: [int(o["y"][(o["ever"] == e) & (o["decile"] == dc)].sum()) for dc in range(10)]
    rep = dict(rows_with_previous_label_0=int(len(o["y"])), starts=int(o["y"].sum()), first_starts_by_decile=st(0), later_starts_by_decile=st(1), rows_by_decile_no_fraud_before=cnt(0), rows_by_decile_fraud_before=cnt(1),
               held_out=dict(fit_customers="even", scored_customers="odd", mean_log_likelihood=held, chosen=best), chosen_l2=l2, offsets_for=["first starts"] if which == (0,) else ["first starts", "later starts"],
               offset_by_decile=dict(no_fraud_before=b[0].tolist(), fraud_before=b[1].tolist()), in_sample_all_train=dict(table=_loglik(o), with_offsets=_loglik(o, b)),
               real_train=dict(fraud_rows=int(y.sum()), fraud_rows_by_decile=(r[y].groupby("decile").size().reindex(range(10), fill_value=0) / y.sum()).tolist(), fraud_rows_before_position_400=float((r.position[y] < 400).mean()),
                               customers_with_fraud=int(len(first)), customers_whose_first_fraud_is_before_position_400=float((first < 400).mean())),
               adopted_label_table_sha256=digest(TABLE), label_table_sha256=digest(LABEL_TABLE), seconds=round(time.time() - t0, 1), development_or_test_rows_read=0)
    write(REPORTS / "PREPARE.json", rep); print(json.dumps({k: rep[k] for k in ("first_starts_by_decile", "later_starts_by_decile", "held_out", "offset_by_decile", "in_sample_all_train")}, indent=1))


def cmd_generate(a):
    device = "cuda" if torch.cuda.is_available() else "cpu"; fs = a.fit; fr.TABLE = LABEL_TABLE       # fraud_branch_run.generate_one reads the label table from this path
    for gs in (a.seeds or seeds_of(fs)):
        dest = table_path("O", fs, gs)
        if dest.exists():
            continue
        f = fr.generate_one("T", fs, gs, dest, device); assert f["modules"]["base"]["onset_by_decile"] is True
        f["arm"] = "O"; f["label_table_sha256"] = digest(LABEL_TABLE); write(dest.parent / f"generation_validation_{gs}.json", f)
        print(f"GENERATED O {fs} {gs}: events={f['events']} frauds={f['frauds']} fraud online={f['fraud_online']:.3f} fraud first visit={f['first_visit_rate_fraud']:.3f} {f['seconds']}s", flush=True)


def _desc(d):
    r = _rows(d); y = r.y.eq(1); first = r[y].groupby("entity_id").position.min(); on = y & r.prev.eq(0)
    out = dict(events=int(len(r)), fraud_rows=int(y.sum()), customers_with_fraud=int(len(first)), fraud_runs=int(on.sum()), fraud_rows_before_position_400=float((r.position[y] < 400).mean()),
               customers_whose_first_fraud_is_before_position_400=float((first < 400).mean()))
    for i, v in enumerate((r[y].groupby("decile").size().reindex(range(10), fill_value=0) / max(1, y.sum())).tolist()):
        out[f"fraud_rows_in_decile_{i}"] = float(v)
    return out


def cmd_check(a):
    """Where in the record fraud rows fall. No detector, no development or test table."""
    real = _desc(pd.read_parquet(NATIVE / "prepared/train.parquet")); rows = []
    for arm in ("T", "O"):
        for fs in FITS:
            for gs in (a.seeds or seeds_of(fs)):
                p = table_path(arm, fs, gs)
                if p.exists():
                    rows.append(dict(arm=arm, fit_seed=fs, generation_seed=gs, **_desc(pd.read_parquet(p))))
    t = pd.DataFrame(rows); res = dict(real_train=real, arms={arm: dict(tables=int(len(g)), **g.drop(columns=["arm", "fit_seed", "generation_seed"]).mean().to_dict()) for arm, g in t.groupby("arm")})
    dec = [f"fraud_rows_in_decile_{i}" for i in range(10)]
    for arm in res["arms"]:
        res["arms"][arm]["tv_fraud_rows_by_decile_against_real"] = float(.5 * sum(abs(res["arms"][arm][c] - real[c]) for c in dec))
    write(REPORTS / ("CHECK_SMOKE.json" if a.smoke else "CHECK.json"), res); pd.set_option("display.width", 250); print(pd.DataFrame({"real_train": real, **res["arms"]}).round(3).to_string())


def _patch():
    fr.OUT = OUT; fr.REPORTS = REPORTS; fr.DECODED = dict(DECODED); fr.table_path = table_path


def cmd_decode(a):
    _patch(); fr.cmd_decode(a)


def cmd_evaluate(a):
    """The registered development evaluation (explore_state_run._score: fraud_utility.evaluate, detector `stable`, the 2013 development customers)."""
    _patch(); a.arms = a.arms or ["TA", *DECODED]; fr.cmd_evaluate(a)


def cmd_summary(a):
    from scipy import stats as ss
    t = pd.concat([pd.read_csv(p) for p in sorted(REPORTS.glob("UTILITY_*.csv"))], ignore_index=True); w = t.pivot_table(index=["fit_seed", "generation_seed"], columns="arm", values="history_auprc")
    old = pd.concat([pd.read_csv(p) for p in sorted((ROOT / "study1_state_first/fraud_branch_v1/reports").glob("UTILITY_*.csv"))], ignore_index=True); old = old[old.arm.eq("TA")].set_index(["fit_seed", "generation_seed"]).history_auprc

    def contrast(d):
        d = np.asarray(d.dropna(), float); n = len(d); m = float(d.mean()); se = float(d.std(ddof=1) / np.sqrt(n)); h = float(ss.t.ppf(.975, n - 1) * se)
        return dict(n=n, mean=m, se=se, ci95=[m - h, m + h], positive=int((d > 0).sum()))

    cols = [c for c in ("history_auprc", "row_auprc", "history_auroc", "history_episode_recall_top1", "history_early_detection_top1") if c in t]
    res = dict(arms={k: dict(mean=float(w[k].mean()), sd=float(w[k].std(ddof=1)), n=int(w[k].notna().sum())) for k in w.columns}, other_metrics=t.groupby("arm")[cols].mean().to_dict(), contrasts={})
    res["contrasts"]["OA-TA"] = dict(all=contrast(w["OA"] - w["TA"]), by_fit={str(fs): contrast((w["OA"] - w["TA"])[w.index.get_level_values(0) == fs]) for fs in sorted(set(w.index.get_level_values(0)))})
    res["TA_equals_the_numbers_of_fraud_branch_v1"] = float((w["TA"] - old.reindex(w.index)).abs().max())
    facts = [json.loads(p.read_text()) for p in sorted(RUNS.glob("*/generation_validation_*.json"))] + [json.loads(p.read_text()) for fs in FITS for p in sorted((ADOPTED / f"T_{fs}").glob("generation_validation_*.json"))]
    f = pd.DataFrame([{k: v for k, v in x.items() if not isinstance(v, dict)} for x in facts]); ev = f.pivot_table(index=["fit_seed", "generation_seed"], columns="arm", values="events")
    res["paired_lengths"] = bool((ev["O"] == ev["T"]).all())
    res["generation"] = {arm: {k: float(g[k].mean()) for k in ("events", "frauds", "fraud_online", "first_visit_rate_fraud", "first_visit_rate_normal", "merchants_per_customer_median") if k in g} for arm, g in f.groupby("arm")}
    c = res["contrasts"]["OA-TA"]["all"]
    if c["n"] == 24:
        res["verdict"] = "works" if (c["mean"] >= .02 and c["ci95"][0] > 0) else "no gain" if c["ci95"][1] < .02 else "not decided"
    write(REPORTS / "SUMMARY.json", res); print(json.dumps(res, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("command", choices=["prepare", "generate", "check", "decode", "evaluate", "summary"]); ap.add_argument("--fit", type=int, default=20261108)
    ap.add_argument("--arms", nargs="*"); ap.add_argument("--seeds", nargs="*", type=int); ap.add_argument("--jobs", type=int, default=4); ap.add_argument("--threads", type=int, default=3); ap.add_argument("--smoke", action="store_true"); a = ap.parse_args()
    if a.smoke:
        assert a.command in ("generate", "check"); RUNS = OUT / "smoke"
    logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(levelname)s %(message)s")
    {"prepare": cmd_prepare, "generate": cmd_generate, "check": cmd_check, "decode": cmd_decode, "evaluate": cmd_evaluate, "summary": cmd_summary}[a.command](a)
