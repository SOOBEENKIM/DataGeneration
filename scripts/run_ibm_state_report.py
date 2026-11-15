"""ibm_eval_frame_v2 amendment 2, implementation check on 2013 dev (section 2-6): the state-conditional report (2-3) and detector D3
(the registered detector without the position feature), computed on the existing dev generations of `ibm_rtf_fits_v1`.
    ./run python scripts/run_fraud_utility.py --dataset ibm_rtf_fits --detector stable --states
    ./run python scripts/run_fraud_utility.py --dataset ibm_rtf_fits --detector stable --features no_position
    python scripts/run_ibm_state_report.py
Reads utility tables only; never a test file. Nothing here is used for a judgment.
"""
import json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import numpy as np
import pandas as pd
from run_ibm_rtf_reseed import one, welch, verdict, GENS  # noqa: E402

SRC = ROOT / "docs/ibm_rtf_fits_v1"; OUT = ROOT / "docs/ibm_eval_frame_v2/impl_check_2013dev"
STATE = ["onset_recall_top1", "continuation_recall_top1", "auprc_pos_le200", "auprc_pos_200_800", "auprc_pos_gt800"]
COUNT = ["onset_rows", "continuation_rows", "rows_pos_le200", "rows_pos_200_800", "rows_pos_gt800", "fraud_pos_le200", "fraud_pos_200_800", "fraud_pos_gt800"]


def load(folder):
    u = pd.read_csv(SRC / folder / "UTILITY_ALL.csv"); assert "error" not in u or u.error.isna().all(), folder
    g = u[u.kind.eq("generation")].copy(); g["fit_seed"] = g.fit_seed.astype(int); g["generation_seed"] = g.generation_seed.astype(int)
    return u, g.set_index(["model_name", "fit_seed", "generation_seed"]).sort_index()


def arms(g, real, col):
    """RA: generation level (two fits, a lower bound on its uncertainty). Comparator: the mean of its fit means (fits weighted equally)."""
    ra = g.loc["RA", col].to_numpy(); fm = g.loc["rtf_table", col].groupby(level=0).mean().to_numpy(); c = welch(ra, fm); ceil = float(real[col].mean())
    return dict(real_ceiling=one(real[col]), RA=one(ra), comparator_fit_means=one(fm), RA_minus_comparator=c, verdict=verdict(c),
                share_of_ceiling=dict(RA=float(ra.mean() / ceil), comparator=float(fm.mean() / ceil)), comparator_fit_mean_range=[float(fm.min()), float(fm.max())])


def main():
    OUT.mkdir(parents=True, exist_ok=True); res = dict(test_read=False, used_for_judgment=False, source="docs/ibm_rtf_fits_v1 (2013 dev; RA 24 generations of 2 fits, rtf_table 42 generations of 8 fits)")
    u0, g0 = load("utility_detector_stable"); us, gs = load("utility_detector_stable_states"); ud, gd = load("utility_detector_stable_features_no_position")
    real_s = us[us.kind.eq("real_subset")]; real_d = ud[ud.kind.eq("real_subset")]; real0 = u0[u0.kind.eq("real_subset")]
    # checks
    chk = dict(states_run_history_auprc_max_abs_change_vs_stored=float((gs.history_auprc - g0.history_auprc.reindex(gs.index)).abs().max()), generations=int(len(gs)),
               states_run_ceiling_max_abs_change_vs_stored=float(np.abs(real_s.history_auprc.to_numpy() - real0.history_auprc.to_numpy()).max()))
    cnt = {c: sorted(int(x) for x in us[f"history_{c}"].dropna().unique()) for c in COUNT}; chk["test_side_counts"] = cnt   # properties of the dev table: one value each
    assert all(len(v) == 1 for v in cnt.values()), cnt
    chk["fraud_rows_onset_plus_continuation"] = cnt["onset_rows"][0] + cnt["continuation_rows"][0]; chk["fraud_rows_in_bands"] = sum(cnt[f"fraud_pos_{b}"][0] for b in ("le200", "200_800", "gt800"))
    chk["rows_in_bands"] = sum(cnt[f"rows_pos_{b}"][0] for b in ("le200", "200_800", "gt800")); assert chk["fraud_rows_onset_plus_continuation"] == chk["fraud_rows_in_bands"]
    # D3 against the earlier diagnostic runs (same detector settings and seed, the position column dropped): 24 + 24 generations in the registered order
    old = {}
    for arm, p in (("RA", ROOT / "docs/ibm_time_diag_v1/T6_FITS.csv"), ("rtf_table", ROOT / "docs/ibm_rtf_reseed_v1/T6_FITS.csv")):
        f = pd.read_csv(p); f = f[f.source.eq("synth") & f.variant.eq("no_position")].set_index("draw").history_auprc.sort_index(); new = np.array([gd.history_auprc[arm, fs, gsd] for fs, gsd in GENS])
        old[arm] = dict(stored_mean=float(f.mean()), runner_mean=float(new.mean()), max_abs_difference=float(np.abs(new - f.to_numpy()).max()))
    chk["D3_vs_earlier_diagnostic"] = old; res["checks"] = chk
    res["state_report_registered_detector"] = {c: arms(gs, real_s, f"history_{c}") for c in STATE}
    res["state_report_registered_detector"]["all_rows_history_auprc"] = arms(gs, real_s, "history_auprc")
    res["D3_no_position"] = arms(gd, real_d, "history_auprc"); res["D1_registered"] = arms(g0, real0, "history_auprc")
    res["undefined"] = [c for c in STATE if np.isnan(res["state_report_registered_detector"][c]["real_ceiling"]["mean"])]   # a band without fraud rows in the evaluation table has no AUPRC
    clean = lambda x: {k: clean(v) for k, v in x.items()} if isinstance(x, dict) else [clean(v) for v in x] if isinstance(x, list) else None if isinstance(x, float) and np.isnan(x) else x
    (OUT / "SUMMARY.json").write_text(json.dumps(clean(res), indent=1, ensure_ascii=False) + chr(10), encoding="utf-8")
    print("checks", json.dumps(chk, ensure_ascii=False))
    for k, v in {**res["state_report_registered_detector"], "D3_no_position": res["D3_no_position"]}.items():
        c = v["RA_minus_comparator"]; print(f"{k:28s} real {v['real_ceiling']['mean']:.4f}  RA {v['RA']['mean']:.4f}  comparator {v['comparator_fit_means']['mean']:.4f}  diff {c['mean']:+.4f} [{c['ci95'][0]:+.4f}, {c['ci95'][1]:+.4f}] {v['verdict']}"
                                                f"  share {v['share_of_ceiling']['RA']:.2f} / {v['share_of_ceiling']['comparator']:.2f}")


if __name__ == "__main__":
    main()
