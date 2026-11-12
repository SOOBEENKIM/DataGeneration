"""ibm_rtf_reseed_v1 (docs/ibm_rtf_reseed_v1/PROTOCOL.md): the comparator RTF + transition table re-measured on 2013 dev with the same 24
independent generation seeds as the adopted composition RA. Baseline re-measurement: no model change, no training.
    ./run python scripts/run_ibm_rtf_reseed.py summary      # after the generations and the evaluations (run_ibm_rtf_reseed_all.sh)
Reads train / dev and existing dev generations only; never a test file.
"""
import argparse, json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import numpy as np
import pandas as pd
from scipy import stats as ss

ART = ROOT / "artifacts"; DOCS = ROOT / "docs/ibm_rtf_reseed_v1"; TD = ROOT / "docs/ibm_time_diag_v1"; LABEL = "event_is_fraud"
SEEDS = {20261108: [*range(20261100, 20261104), *range(20261200, 20261208)], 20261109: [*range(20261110, 20261114), *range(20261300, 20261308)]}
GENS = [(fs, gs) for fs, seeds in SEEDS.items() for gs in seeds]
PATHS = dict(RA=lambda fs, gs: ART / f"ibm_normal_impl_v1/runs/RA_{fs}/generated_validation_{gs}.parquet", rtf_table=lambda fs, gs: ART / f"ibm_realtabformer_v1/runs/rtf_table_{fs}/generated_validation_{gs}.parquet")
OLD = dict(mean=.448, sd=.090, n=4, note="4 generations, the two fits shared the generation seeds 20261011 / 20261012")
FRAME = dict(ours_generations_per_year=10, comparator_generations_per_year=6, years=4)      # ibm_eval_frame_v2: 5 fits x 2 and 3 fits x 2


def one(x):
    x = np.asarray(x, float); n = len(x); m = float(x.mean()); sd = float(x.std(ddof=1)); se = sd / np.sqrt(n); h = float(ss.t.ppf(.975, n - 1) * se); return dict(n=n, mean=m, sd=sd, se=float(se), ci95=[m - h, m + h])


def paired(d):
    r = one(d); r["positive"] = int((np.asarray(d) > 0).sum()); return r


def welch(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float); va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b); se = float(np.sqrt(va + vb)); df = float((va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1)))
    m = float(a.mean() - b.mean()); h = float(ss.t.ppf(.975, df) * se); return dict(mean=m, se=se, df=df, ci95=[m - h, m + h])


def verdict(c):
    return "앞섬" if c["ci95"][0] > 0 else "뒤짐" if c["ci95"][1] < 0 else "구별 안 됨"


def cmd_summary(_):
    res = dict(test_read=False, new_training=0, generations_per_arm=24, old_comparator_value=OLD); idx = pd.MultiIndex.from_tuples(GENS, names=["fit_seed", "generation_seed"])
    # label process of each generation (the comparator receives the real window lengths; RA generates its own lengths)
    dev = pd.read_parquet(ART / "ibm_tabformer_v1/prepared/validation.parquet"); lab = pd.to_numeric(dev[LABEL], errors="coerce").fillna(0).eq(1); cnt = {}
    res["real_dev"] = dict(events=int(len(dev)), frauds=int(lab.sum()), fraud_customers=int(dev[lab].entity_id.nunique()))
    for m, path in PATHS.items():
        rows = []
        for fs, gs in GENS:
            d = pd.read_parquet(path(fs, gs), columns=["entity_id", LABEL]); f = pd.to_numeric(d[LABEL], errors="coerce").fillna(0).eq(1); rows.append(dict(events=len(d), frauds=int(f.sum()), fraud_customers=int(d[f].entity_id.nunique())))
        cnt[m] = pd.DataFrame(rows, index=idx)
    res["labels"] = {m: {c: one(v[c]) for c in v.columns} for m, v in cnt.items()}
    res["labels"]["same_seed_correlation_of_frauds_RA_vs_rtf"] = float(np.corrcoef(cnt["RA"].frauds, cnt["rtf_table"].frauds)[0, 1])
    # M1 / M2 and the auxiliary logistic detector
    U = {}
    for det in ("stable", "logistic"):
        u = pd.read_csv(DOCS / f"utility_detector_{det}" / "UTILITY_ALL.csv"); g = u[u.kind.eq("generation")].copy(); assert "error" not in g or g.error.isna().all()
        g["fit_seed"] = g.fit_seed.astype(int); g["generation_seed"] = g.generation_seed.astype(int); w = g.pivot(index=["fit_seed", "generation_seed"], columns="model_name", values="history_auprc").reindex(idx)
        assert w.shape == (24, 2) and w.notna().all().all(), w.shape; U[det] = w; ceil = u[u.kind.eq("real_subset")].history_auprc
        prev = pd.read_csv(ROOT / "docs/ibm_normal_impl_v1/a1" / f"utility_detector_{det}" / "UTILITY_ALL.csv"); prev = prev[prev.kind.eq("generation") & prev.model_name.eq("RA")]
        pw = prev.assign(fit_seed=prev.fit_seed.astype(int), generation_seed=prev.generation_seed.astype(int)).set_index(["fit_seed", "generation_seed"]).history_auprc.reindex(idx)
        c = welch(w.RA, w.rtf_table); fits = w.index.get_level_values(0)
        res[det] = dict(ceiling=one(ceil), arms={k: one(w[k]) for k in ("RA", "rtf_table")}, by_fit={str(fs): {k: one(w[k][fits == fs]) for k in ("RA", "rtf_table")} for fs in SEEDS},
                        RA_minus_rtf_welch=c, verdict=verdict(c), RA_minus_rtf_same_seed=paired(w.RA - w.rtf_table), same_seed_correlation=float(np.corrcoef(w.RA, w.rtf_table)[0, 1]),
                        share_of_ceiling={k: float(w[k].mean() / ceil.mean()) for k in ("RA", "rtf_table")}, RA_max_abs_change_vs_stored=float((w.RA - pw).abs().max()),
                        utility_vs_frauds_correlation={k: float(np.corrcoef(w[k], cnt[k].frauds)[0, 1]) for k in ("RA", "rtf_table")},
                        per_generation={f"{fs}_{gs}": {k: float(v) for k, v in r.items()} for (fs, gs), r in w.iterrows()})
        print(det, {k: (round(v["mean"], 4), round(v["sd"], 4)) for k, v in res[det]["arms"].items()}, f"RA-RTF {c['mean']:+.4f} se {c['se']:.4f} ci [{c['ci95'][0]:+.4f}, {c['ci95'][1]:+.4f}]", res[det]["verdict"], "r", round(res[det]["same_seed_correlation"], 3))
    r = res["stable"]["arms"]["rtf_table"]; res["M1"] = dict(new=r, old=OLD, old_inside_new_ci95=bool(r["ci95"][0] <= OLD["mean"] <= r["ci95"][1])); res["M2"] = res["stable"]["verdict"]
    # M3 (auxiliary, chosen after seeing results that favour RA): detectors without the position feature / with position capped at 200
    def t6(p):
        f = pd.read_csv(p); return f[f.source.eq("synth")].pivot(index="draw", columns="variant", values="history_auprc").sort_index(), f[f.source.eq("real")].pivot(index="draw", columns="variant", values="history_auprc").sort_index()
    (ra6, real6), (rt6, real6b) = t6(TD / "T6_FITS.csv"), t6(DOCS / "T6_FITS.csv"); assert np.allclose(real6["all"], real6b["all"]); res["M3_position_detectors"] = {}
    for v in ("all", "no_position", "hi200", "hi800", "lo200"):
        c = welch(ra6[v], rt6[v]); res["M3_position_detectors"][v] = dict(real=float(real6[v].mean()), RA=float(ra6[v].mean()), rtf_table=float(rt6[v].mean()), RA_minus_rtf_welch=c, verdict=verdict(c), rtf_gain_over_all=paired(rt6[v] - rt6["all"]) if v != "all" else None)
    res["check_T6_all_equals_runner"] = float(np.abs(rt6["all"].to_numpy() - U["stable"].rtf_table.to_numpy()).max())
    # M4: the row swap for the comparator (and RA from ibm_time_diag_v1 T4, same draws)
    def t4(p):
        f = pd.read_csv(p); return f.pivot(index="draw", columns=["features", "kind"], values="history_auprc").sort_index()
    res["M4_row_swap"] = {}
    for name, w in (("RA", t4(TD / "T4_FITS.csv")), ("rtf_table", t4(DOCS / "T4_FITS.csv"))):
        x = w["all"]; gap = x.RR - x.SS; rn, rf = float((x.SfRn - x.SS).mean() / gap.mean()), float((x.RfSn - x.SS).mean() / gap.mean())
        res["M4_row_swap"][name] = dict(means={k: float(x[k].mean()) for k in ("RR", "SS", "SfRn", "RfSn")}, gap=paired(gap), SfRn_minus_SS=paired(x.SfRn - x.SS), RfSn_minus_SS=paired(x.RfSn - x.SS), RR_minus_SfRn=paired(x.RR - x.SfRn), RR_minus_RfSn=paired(x.RR - x.RfSn),
                                        recovered_by_real_normal=rn, recovered_by_real_fraud=rf, main_cause_by_registered_rule="normal rows" if rn >= .6 else "fraud rows" if rf >= .6 else "neither side alone (both / interaction)",
                                        gain_from_dropping_position={k: paired(w["no_position"][k] - w["all"][k]) for k in ("RR", "SS", "SfRn", "RfSn")})
    # M6: how much each feature group is worth to a detector trained on real / RA / comparator rows (drop when the group is removed)
    f = pd.concat([pd.read_csv(TD / "FITS.csv").query("test == 'T1' and source in ('real', 'RA')"), pd.read_csv(DOCS / "T1_FITS.csv")]); w = f.pivot(index="draw", columns=["source", "features"], values="history_auprc").sort_index(); res["M6_feature_groups"] = {}
    for grp in [c for c in w["real"].columns if c != "all"]:
        d = {s: w[(s, grp)] - w[(s, "all")] for s in ("real", "RA", "RTF")}
        res["M6_feature_groups"][grp] = dict(**{s: paired(d[s]) for s in d}, RA_share_of_real=float(d["RA"].mean() / d["real"].mean()), rtf_share_of_real=float(d["RTF"].mean() / d["real"].mean()), rtf_minus_RA=welch(d["RTF"], d["RA"]))
    # planning number for ibm_eval_frame_v2 (not a change to it): generation-to-generation spread only
    sa, sb = res["stable"]["arms"]["RA"]["sd"], res["stable"]["arms"]["rtf_table"]["sd"]; se_year = float(np.sqrt(sa ** 2 / FRAME["ours_generations_per_year"] + sb ** 2 / FRAME["comparator_generations_per_year"])); se4 = se_year / np.sqrt(FRAME["years"])
    res["frame_planning"] = dict(**FRAME, se_one_year=se_year, se_four_year_mean=float(se4), difference_with_ci_lower_bound_at_zero=float(1.96 * se4), difference_for_80_percent_power=float(2.8 * se4),
                                 assumptions="dev spreads carry over to the confirmation years; test-customer resampling and fit-to-fit spread are not included (the real interval is wider)")
    (DOCS / "SUMMARY.json").write_text(json.dumps(res, indent=1, ensure_ascii=False) + chr(10), encoding="utf-8")
    print("labels", {m: {c: (round(v["mean"], 1), round(v["sd"], 1)) for c, v in x.items()} for m, x in res["labels"].items() if isinstance(x, dict)}, "real", res["real_dev"])
    print("M1", {k: round(v, 4) if isinstance(v, float) else v for k, v in res["M1"]["new"].items()}, "old inside", res["M1"]["old_inside_new_ci95"], "| M2", res["M2"])
    print("M3", {v: (round(x["RA"], 4), round(x["rtf_table"], 4), round(x["RA_minus_rtf_welch"]["mean"], 4), round(x["RA_minus_rtf_welch"]["se"], 4), x["verdict"]) for v, x in res["M3_position_detectors"].items()}, "check", res["check_T6_all_equals_runner"])
    print("M4", {m: ({k: round(v, 4) for k, v in x["means"].items()}, round(x["recovered_by_real_normal"], 3), round(x["recovered_by_real_fraud"], 3), x["main_cause_by_registered_rule"]) for m, x in res["M4_row_swap"].items()})
    print("M6", {g: (round(x["real"]["mean"], 4), round(x["RA"]["mean"], 4), round(x["RTF"]["mean"], 4)) for g, x in res["M6_feature_groups"].items()}); print("frame", {k: round(v, 4) for k, v in res["frame_planning"].items() if isinstance(v, float)})


def cmd_fitvar(_):
    """Post hoc (added after the registered summary was read): fit-to-fit component of the dev utility. Reads SUMMARY.json only.
    One-way random effects, 2 fits x 12 generations per arm. With 2 fits the between-fit variance has ONE degree of freedom."""
    s = json.loads((DOCS / "SUMMARY.json").read_text(encoding="utf-8")); res = dict(post_hoc=True, note="between-fit variance estimated from 2 fits (1 degree of freedom): order of magnitude only")
    alt = {"registered frame: ours 5 fits x 2, comparator 3 fits x 2": (5, 2, 3, 2), "comparator 3 fits x 4": (5, 2, 3, 4), "comparator 6 fits x 2": (5, 2, 6, 2), "comparator 10 fits x 2": (5, 2, 10, 2)}
    for det in ("stable", "logistic"):
        pg = s[det]["per_generation"]; r = {}
        for m in ("RA", "rtf_table"):
            g = {fs: np.array([pg[f"{fs}_{gs}"][m] for gs in seeds]) for fs, seeds in SEEDS.items()}; k = 12; means = np.array([v.mean() for v in g.values()])
            msb = float(k * means.var(ddof=1)); msw = float(np.mean([v.var(ddof=1) for v in g.values()])); F = msb / msw
            r[m] = dict(fit_means={str(fs): float(v.mean()) for fs, v in g.items()}, fit_difference=welch(*g.values()), ms_between=msb, ms_within=msw, F=F, p_F=float(ss.f.sf(F, 1, 2 * (k - 1))),
                        var_between_fit=float(max(0., (msb - msw) / k)), sd_between_fit=float(np.sqrt(max(0., (msb - msw) / k))), sd_within_fit=float(np.sqrt(msw)),
                        se_of_arm_mean_with_fit_as_unit=float(means.std(ddof=1) / np.sqrt(2)))
        ra = np.array([v["RA"] for v in pg.values()])
        r["RA_minus_each_comparator_fit"] = {str(fs): welch(ra, np.array([pg[f"{fs}_{gs}"]["rtf_table"] for gs in seeds])) for fs, seeds in SEEDS.items()}
        r["frame_planning_with_fit_component"] = {}
        for name, (fa, ga, fb, gb) in alt.items():
            va = r["RA"]["var_between_fit"] / fa + r["RA"]["ms_within"] / (fa * ga); vb = r["rtf_table"]["var_between_fit"] / fb + r["rtf_table"]["ms_within"] / (fb * gb); se4 = float(np.sqrt(va + vb) / np.sqrt(FRAME["years"]))
            r["frame_planning_with_fit_component"][name] = dict(se_one_year=float(np.sqrt(va + vb)), se_four_year_mean=se4, difference_with_ci_lower_bound_at_zero=1.96 * se4, difference_for_80_percent_power=2.8 * se4)
        res[det] = r
        print(det, {m: ({k2: round(v, 4) for k2, v in r[m]["fit_means"].items()}, "F", round(r[m]["F"], 2), "p", round(r[m]["p_F"], 5), "sd_b", round(r[m]["sd_between_fit"], 4), "sd_w", round(r[m]["sd_within_fit"], 4)) for m in ("RA", "rtf_table")})
        print("  RA - each comparator fit", {fs: (round(v["mean"], 4), [round(z, 4) for z in v["ci95"]]) for fs, v in r["RA_minus_each_comparator_fit"].items()})
        print("  frame", {n: (round(v["se_four_year_mean"], 4), round(v["difference_with_ci_lower_bound_at_zero"], 4), round(v["difference_for_80_percent_power"], 4)) for n, v in r["frame_planning_with_fit_component"].items()})
    (DOCS / "FIT_COMPONENTS.json").write_text(json.dumps(res, indent=1, ensure_ascii=False) + chr(10), encoding="utf-8")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("command", choices=["summary", "fitvar"]); a = ap.parse_args(); {"summary": cmd_summary, "fitvar": cmd_fitvar}[a.command](a)
