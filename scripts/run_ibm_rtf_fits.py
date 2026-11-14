"""ibm_rtf_fits_v1 (docs/ibm_rtf_fits_v1/PROTOCOL.md): six more fits of the comparator RTF + transition table (3 dev generations each) next to
the two existing fits (12 dev generations each). Baseline training only: no model change.
    ./run python scripts/run_ibm_rtf_fits.py summary      # after the fits, the generations and the utility runs (run_ibm_rtf_fits_all.sh)
Reads utility tables and small reports only; never a test file.
"""
import argparse, json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import numpy as np
import pandas as pd
from scipy import stats as ss
from run_ibm_rtf_reseed import one, welch, verdict, SEEDS as OLD  # noqa: E402

DOCS = ROOT / "docs/ibm_rtf_fits_v1"; PREV = ROOT / "docs/ibm_rtf_reseed_v1"
NEW = {20261500 + i: [20261100 + 10 * i + j for j in range(3)] for i in range(2, 8)}
FRAME = dict(ours_fits=5, generations_per_fit=2, years=4)      # ibm_eval_frame_v2
TARGET_SE = .025; MAX_FITS = 10                                 # registered proposal rule (F4)
COST = dict(gpu_hours_per_fit=1.6 + 2 * .45, disk_gb_per_fit=17)


def anova(groups):
    """One-way random effects, method of moments (n0 for unbalanced groups). groups: {fit: values}."""
    v = [np.asarray(x, float) for x in groups.values()]; k = len(v); n = np.array([len(x) for x in v]); N = int(n.sum())
    means = np.array([x.mean() for x in v]); grand = float(np.concatenate(v).mean())
    msb = float((n * (means - grand) ** 2).sum() / (k - 1)); msw = float(sum(((x - x.mean()) ** 2).sum() for x in v) / (N - k)); n0 = float((N - (n ** 2).sum() / N) / (k - 1))
    F = msb / msw; vb = max(0.0, (msb - msw) / n0)
    out = dict(fits=k, generations=n.tolist(), n0=n0, ms_between=msb, ms_within=msw, F=F, df=[k - 1, N - k], p_F=float(ss.f.sf(F, k - 1, N - k)), var_between_fit=vb,
               sd_between_fit=float(np.sqrt(vb)), sd_within_fit=float(np.sqrt(msw)), fit_means={str(f): float(m) for f, m in zip(groups, means)},
               fit_mean_range=[float(means.min()), float(means.max())], sd_of_fit_means=float(means.std(ddof=1)))
    if len(set(n.tolist())) == 1:  # balanced: exact interval for var_between / var_within, scaled by ms_within (approximate for the SD itself)
        lo = (F / ss.f.ppf(.975, k - 1, N - k) - 1) / n0; hi = (F / ss.f.ppf(.025, k - 1, N - k) - 1) / n0
        out["sd_between_fit_ci95_approx"] = [float(np.sqrt(max(0.0, lo) * msw)), float(np.sqrt(max(0.0, hi) * msw))]
    return out


def cmd_summary(_):
    res = dict(test_read=False, new_fits_registered=6, generations_per_new_fit=3, fit_seeds_new=list(NEW), generation_seeds_new=NEW)
    # training records of every comparator fit
    fits = {}
    for fs in [*OLD, *NEW]:
        p = DOCS / "fits" / f"FIT_{fs}.json"
        if p.exists():
            d = json.loads(p.read_text()); t = json.loads((DOCS / "fits" / f"TIMING_{fs}.json").read_text())
            fits[fs] = dict(epoch_cap=d["epoch_cap"], epochs_completed=d["epochs_completed"], stopped_early=d["stopped_early"], seconds=d["seconds"], best_eval_loss=d["best_eval_loss"],
                            final_train_loss=d["final_train_loss"], timing_epoch_seconds=t["epoch_seconds"], recovered_after_save_crash=bool(d.get("recovered_after_save_crash")))
    res["fits"] = {str(k): v for k, v in fits.items()}; done = [fs for fs in NEW if fs in fits]; res["new_fits_completed"] = len(done); res["new_fits_missing"] = [fs for fs in NEW if fs not in fits]
    seeds = {**OLD, **{fs: NEW[fs] for fs in done}}
    # label process of the comparator generations (generation reports)
    lab = []
    for fs, gss in seeds.items():
        for gs in gss:
            d = json.loads(((PREV if fs in OLD else DOCS) / "generations" / f"rtf_table_{fs}_{gs}.json").read_text())
            lab.append(dict(fit_seed=fs, generation_seed=gs, frauds=d["frauds"], fraud_customers=d["fraud_customers"], seconds=d["seconds"]))
    lab = pd.DataFrame(lab).set_index(["fit_seed", "generation_seed"])
    res["labels_by_fit"] = {str(fs): dict(frauds=float(g.frauds.mean()), fraud_customers=float(g.fraud_customers.mean()), generations=int(len(g))) for fs, g in lab.groupby(level=0)}
    for det in ("stable", "logistic"):
        u = pd.read_csv(DOCS / f"utility_detector_{det}" / "UTILITY_ALL.csv"); g = u[u.kind.eq("generation")].copy(); assert "error" not in g or g.error.isna().all()
        g["fit_seed"] = g.fit_seed.astype(int); g["generation_seed"] = g.generation_seed.astype(int); s = g.set_index(["model_name", "fit_seed", "generation_seed"]).history_auprc
        ceil = u[u.kind.eq("real_subset")].history_auprc
        ra = {fs: np.array([s["RA", fs, gs] for gs in gss]) for fs, gss in OLD.items()}; rt = {fs: np.array([s["rtf_table", fs, gs] for gs in gss]) for fs, gss in seeds.items()}
        # the 24 + 24 earlier generations re-measured in this run must equal the stored values
        p = pd.read_csv(PREV / f"utility_detector_{det}" / "UTILITY_ALL.csv"); p = p[p.kind.eq("generation")]; p = p.assign(fit_seed=p.fit_seed.astype(int), generation_seed=p.generation_seed.astype(int)).set_index(["model_name", "fit_seed", "generation_seed"]).history_auprc
        chk = float(max(abs(s[k] - p[k]) for k in p.index))
        r = dict(ceiling=one(ceil), earlier_generations_max_abs_change_vs_stored=chk, per_generation={f"{fs}_{gs}": float(s["rtf_table", fs, gs]) for fs, gss in seeds.items() for gs in gss})
        new = {fs: rt[fs] for fs in done}
        if len(new) >= 2:
            a = anova(new); a["verdict"] = "fit 간 변동 확인" if a["p_F"] < .05 else "확인 안 됨"; r["F1_new_fits_only"] = a
        allf = anova(rt); r["F2_all_fits"] = allf; r["RA_two_fits"] = anova(ra)
        fm = np.array(list(allf["fit_means"].values())); rag = np.concatenate(list(ra.values())); c = welch(rag, fm)
        r["F3_fit_level"] = dict(comparator_fit_means=one(fm), RA_generations=one(rag), RA_minus_comparator=c, verdict=verdict(c), share_of_ceiling=dict(RA=float(rag.mean() / ceil.mean()), comparator=float(fm.mean() / ceil.mean())),
                                 note="RA has two fits: its uncertainty is the generation-level standard error (a lower bound)")
        rw = r["RA_two_fits"]; va = rw["var_between_fit"] / FRAME["ours_fits"] + rw["ms_within"] / (FRAME["ours_fits"] * FRAME["generations_per_fit"]); plan = {}
        for F in range(3, MAX_FITS + 1):
            vb = allf["var_between_fit"] / F + allf["ms_within"] / (F * FRAME["generations_per_fit"]); se4 = float(np.sqrt(va + vb) / np.sqrt(FRAME["years"]))
            plan[str(F)] = dict(se_four_year_mean=se4, difference_with_ci_lower_bound_at_zero=1.96 * se4, difference_for_80_percent_power=2.80 * se4,
                                comparator_gpu_hours_four_years=float(F * FRAME["years"] * COST["gpu_hours_per_fit"]), comparator_disk_gb_four_years=F * FRAME["years"] * COST["disk_gb_per_fit"])
        ok = [int(F) for F, v in plan.items() if v["se_four_year_mean"] <= TARGET_SE]; pick = min(ok) if ok else MAX_FITS
        r["F4_frame"] = dict(target_se=TARGET_SE, table=plan, proposed_comparator_fits_per_year=pick, target_met=bool(ok), se_at_proposal=plan[str(pick)]["se_four_year_mean"],
                             note="lower bound: no test-customer resampling; our between-fit variance is the two-fit estimate")
        fl = lab.assign(u=[s["rtf_table", fs, gs] for fs, gs in lab.index]); loss = pd.Series({fs: fits[fs]["best_eval_loss"] for fs in seeds if fs in fits})
        r["F5"] = dict(utility_vs_frauds_correlation_generations=float(np.corrcoef(fl.u, fl.frauds)[0, 1]), fit_mean_vs_best_eval_loss_spearman=float(ss.spearmanr(loss.to_numpy(), [allf["fit_means"][str(fs)] for fs in loss.index])[0]) if len(loss) >= 3 else None,
                       fit_mean_vs_mean_frauds_spearman=float(ss.spearmanr([res["labels_by_fit"][str(fs)]["frauds"] for fs in seeds], [allf["fit_means"][str(fs)] for fs in seeds])[0]))
        res[det] = r
        print(det, "fit means", {k: round(v, 4) for k, v in allf["fit_means"].items()}, "check", chk)
        if "F1_new_fits_only" in r:
            a = r["F1_new_fits_only"]; print("  F1 new fits", "F", round(a["F"], 2), a["df"], "p", round(a["p_F"], 4), a["verdict"], "sd_b", round(a["sd_between_fit"], 4), a.get("sd_between_fit_ci95_approx"), "sd_w", round(a["sd_within_fit"], 4))
        print("  F2 all fits", "sd_b", round(allf["sd_between_fit"], 4), "sd_w", round(allf["sd_within_fit"], 4), "range", [round(x, 4) for x in allf["fit_mean_range"]], "F", round(allf["F"], 2), "p", round(allf["p_F"], 6))
        f3 = r["F3_fit_level"]; print("  F3", round(f3["RA_generations"]["mean"], 4), "-", round(f3["comparator_fit_means"]["mean"], 4), "=", round(c["mean"], 4), "se", round(c["se"], 4), [round(x, 4) for x in c["ci95"]], f3["verdict"])
        print("  F4", {F: round(v["se_four_year_mean"], 4) for F, v in plan.items()}, "proposal", pick, "target met", bool(ok))
        print("  F5", r["F5"])
    res["F1"] = res["stable"].get("F1_new_fits_only", {}).get("verdict"); res["F3"] = res["stable"]["F3_fit_level"]["verdict"]; res["F4"] = res["stable"]["F4_frame"]["proposed_comparator_fits_per_year"]
    (DOCS / "SUMMARY.json").write_text(json.dumps(res, indent=1, ensure_ascii=False, default=lambda x: x.item() if isinstance(x, np.generic) else str(x)) + chr(10), encoding="utf-8")
    print("fits", {k: (round(v["epochs_completed"], 2), round(v["best_eval_loss"], 4), round(v["seconds"] or 0)) for k, v in fits.items()}, "| F1", res["F1"], "| F3", res["F3"], "| F4", res["F4"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("command", choices=["summary"]); a = ap.parse_args(); {"summary": cmd_summary}[a.command](a)
