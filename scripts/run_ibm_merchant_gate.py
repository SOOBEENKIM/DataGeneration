"""ibm_merchant_gate_v1 (docs/ibm_merchant_gate_v1/PROTOCOL.md): the merchant module's new-merchant probability by position at 26 bins
instead of 6 (normal rows only; the fraud rows' table is the registered one).
    ./run python scripts/run_ibm_merchant_gate.py fit        # the fine table from train + pre-check G0 on dev (no generation)
    ./run python scripts/run_ibm_merchant_gate.py summary    # paired contrasts SA - RA after the evaluations
Generation / decoding / measurement go through scripts/run_ibm_normal_impl.py --set g1 (arm S = R + the fine table, SA = S + amount stage).
No training; never reads a test file.
"""
import argparse, json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import numpy as np
import pandas as pd

ART = ROOT / "artifacts"; PREP = ART / "ibm_tabformer_v1/prepared"; MM_PARAMS = ART / "ibm_merchant_memory_v1/merchant_memory.json"
OUT = ART / "ibm_merchant_gate_v1"; DOCS = ROOT / "docs/ibm_merchant_gate_v1"; FINE_PARAMS = OUT / "merchant_memory_fine.json"
FINE_EDGES = [1, 2, 3, 4, 5, 7, 10, 14, 20, 28, 40, 57, 80, 100, 141, 200, 283, 400, 500, 707, 1000, 1414, 2000, 2828, 4000]
BANDS = [0, 5, 20, 50, 100, 200, 400, 800, 10 ** 9]; BAND_NAMES = ["0-4", "5-19", "20-49", "50-99", "100-199", "200-399", "400-799", "800+"]; SMOOTH = 0.5


def walk(frame):
    d = frame.sort_values(["entity_id", "event_index"], kind="stable").reset_index(drop=True)
    lab = pd.to_numeric(d.event_is_fraud, errors="coerce").fillna(0).astype(int).eq(1).astype(int)
    return pd.DataFrame(dict(label=lab, pos=d.groupby("entity_id", sort=False).cumcount(), novel=(~d.duplicated(["entity_id", "receiver_or_mark"])).astype(int)))


def cmd_fit(_):
    mm = json.loads(MM_PARAMS.read_text()); coarse_edges = np.asarray(mm["position_edges"]); coarse = np.asarray(mm["gate"]); fine_edges = np.asarray(FINE_EDGES); assert set(coarse_edges) <= set(fine_edges) and "gate_position_edges" not in mm
    w = walk(pd.read_parquet(PREP / "train.parquet")); n = w[w.label.eq(0)]; fb = np.searchsorted(fine_edges, n.pos.to_numpy(), side="right"); nb = len(fine_edges) + 1
    rows = np.bincount(fb, minlength=nb); novel = np.bincount(fb, weights=n.novel.to_numpy(), minlength=nb); lower = np.r_[0, fine_edges]      # lower position of each fine bin
    to_coarse = np.searchsorted(coarse_edges, lower, side="right"); gate = np.zeros((2, nb)); gate[0] = (novel + SMOOTH) / (rows + 2 * SMOOTH); gate[1] = coarse[1][to_coarse]    # fraud rows: the registered table, unchanged
    assert np.allclose(gate[0][0], coarse[0][0]) or rows[0] > 0
    fine = dict(mm); fine["gate"] = gate.tolist(); fine["gate_position_edges"] = [int(x) for x in fine_edges]; fine["gate_fine_counts"] = [dict(bin=int(b), from_position=int(lower[b]), rows=int(rows[b]), novel=int(novel[b]), p_novel=float(gate[0][b])) for b in range(nb)]
    OUT.mkdir(parents=True, exist_ok=True); FINE_PARAMS.write_text(json.dumps(fine)); DOCS.mkdir(parents=True, exist_ok=True)
    # pre-check G0: expected new-merchant rate of normal rows at dev customers' positions, by band, under each table vs the real dev rate
    dv = walk(pd.read_parquet(PREP / "validation.parquet")); dn = dv[dv.label.eq(0)].copy(); dn["band"] = pd.cut(dn.pos, BANDS, right=False, labels=BAND_NAMES)
    dn["fine"] = gate[0][np.searchsorted(fine_edges, dn.pos.to_numpy(), side="right")]; dn["coarse"] = coarse[0][np.searchsorted(coarse_edges, dn.pos.to_numpy(), side="right")]; dn.loc[dn.pos.eq(0), ["fine", "coarse"]] = 1.0
    g = dn.groupby("band", observed=False); tab = pd.DataFrame(dict(dev_real=g.novel.mean(), expected_fine=g.fine.mean(), expected_coarse=g.coarse.mean(), rows=g.size()))
    t5 = pd.read_csv(ROOT / "docs/ibm_time_diag_v1/T5_PROFILE.csv"); t5 = t5[t5.stat.eq("novel_merchant")].set_index("band"); tab["sub_min"] = t5.sub_min.reindex(tab.index); tab["sub_max"] = t5.sub_max.reindex(tab.index); width = tab.sub_max - tab.sub_min
    for k in ("fine", "coarse"):
        tab[f"{k}_dist_in_ranges"] = (np.maximum(tab.sub_min - tab[f"expected_{k}"], tab[f"expected_{k}"] - tab.sub_max).clip(lower=0) / width).round(2)
    ok = bool((tab.loc[["20-49", "50-99", "100-199"], "fine_dist_in_ranges"] == 0).all())
    (DOCS / "FIT.json").write_text(json.dumps(dict(fine_edges=FINE_EDGES, coarse_edges=coarse_edges.tolist(), coarse_gate_normal=coarse[0].tolist(), fine_gate_normal=gate[0].tolist(), fine_counts=fine["gate_fine_counts"], fraud_gate_unchanged=bool(np.allclose(gate[1], coarse[1][to_coarse])),
                                                 precheck=tab.reset_index().to_dict("records"), G0_pass=ok, test_read=False), indent=1, default=float) + "\n")
    pd.set_option("display.width", 220); print(pd.DataFrame(fine["gate_fine_counts"]).round(4).to_string(index=False)); print(tab.round(4).to_string()); print("G0", "PASS" if ok else "FAIL")


def cmd_summary(_):
    from scipy import stats as ss

    def contrast(d):
        d = np.asarray(d, float); n = len(d); m = float(d.mean()); se = float(d.std(ddof=1) / np.sqrt(n)); h = float(ss.t.ppf(.975, n - 1) * se); return dict(n=n, mean=m, se=se, ci95=[m - h, m + h], positive=int((d > 0).sum()))

    res = {}
    for det in ("stable", "logistic"):
        u = pd.read_csv(DOCS / f"utility_detector_{det}" / "UTILITY_ALL.csv"); g = u[u.kind.eq("generation")].copy(); assert "error" not in g or g.error.isna().all()
        g["fit_seed"] = g.fit_seed.astype(int); g["generation_seed"] = g.generation_seed.astype(int); w = g.pivot(index=["fit_seed", "generation_seed"], columns="model_name", values="history_auprc"); assert w.shape == (24, 2) and w.notna().all().all(), w.shape
        prev = pd.read_csv(ROOT / "docs/ibm_normal_impl_v1/a1" / f"utility_detector_{det}" / "UTILITY_ALL.csv"); prev = prev[prev.kind.eq("generation") & prev.model_name.eq("RA")]
        pw = prev.assign(fit_seed=prev.fit_seed.astype(int), generation_seed=prev.generation_seed.astype(int)).set_index(["fit_seed", "generation_seed"]).history_auprc; d = w.SA - w.RA
        res[det] = dict(arms={k: dict(mean=float(w[k].mean()), sd=float(w[k].std(ddof=1))) for k in ("RA", "SA")}, SA_minus_RA=contrast(d), by_fit={str(fs): contrast(d[w.index.get_level_values(0) == fs]) for fs in sorted(set(w.index.get_level_values(0)))},
                        RA_max_abs_change_vs_stored=float((w.RA - pw.reindex(w.index)).abs().max()), row_auprc={k: float(v) for k, v in g.groupby("model_name").row_auprc.mean().items()},
                        per_generation={f"{fs}_{gs}": {k: float(v) for k, v in r.items()} for (fs, gs), r in w.iterrows()})
        c = res[det]["SA_minus_RA"]; print(det, {k: (round(v["mean"], 4), round(v["sd"], 4)) for k, v in res[det]["arms"].items()}, f"SA-RA {c['mean']:+.4f} se {c['se']:.4f} ci [{c['ci95'][0]:+.4f}, {c['ci95'][1]:+.4f}] pos {c['positive']}/24", "RA change", res[det]["RA_max_abs_change_vs_stored"])
    c = res["stable"]["SA_minus_RA"]; res["G3"] = "개선" if (c["mean"] >= .02 and c["ci95"][0] > 0) else "부분" if c["mean"] > 0 else "개선 없음"
    # G2: what dropping the position feature gains, per seed, RA (ibm_time_diag_v1 T4) vs SA (this experiment's T4)
    def gain(p):
        f = pd.read_csv(p); f = f[f.kind.eq("SS")].pivot(index="draw", columns="features", values="history_auprc"); return (f.no_position - f["all"]).sort_index()
    ga, gs = gain(ROOT / "docs/ibm_time_diag_v1/T4_FITS.csv"), gain(DOCS / "T4_FITS.csv"); res["G2"] = dict(gain_RA=contrast(ga), gain_SA=contrast(gs), reduction=contrast(ga - gs))
    x = res["G2"]; res["G2"]["verdict"] = "해소" if (x["gain_SA"]["mean"] <= .5 * x["gain_RA"]["mean"] and x["gain_SA"]["ci95"][0] <= 0 <= x["gain_SA"]["ci95"][1]) else "일부" if x["reduction"]["ci95"][0] > 0 else "해소 안 됨"
    print("G2", {k: (round(v["mean"], 4), round(v["se"], 4)) for k, v in x.items() if isinstance(v, dict)}, x["verdict"]); print("G3", res["G3"]); (DOCS / "SUMMARY.json").write_text(json.dumps(res, indent=1, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("command", choices=["fit", "summary"]); a = ap.parse_args(); {"fit": cmd_fit, "summary": cmd_summary}[a.command](a)
