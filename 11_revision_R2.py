"""Step 11 - Analyses for BMC Nephrology revision R2 (Dec 2026).

Editor comments R2:
  1a/1b  Validation of all published 2-year KFREs, integrated in one table (Table 2 R2):
         4-variable North American (NA), non-North American (nonNA), pooled CKD-PC
         6-variable NA, nonNA and pooled, and TH-KFRE-VJ (updating without refit, apparent).
         Each with eGFR from CKD-EPI 2009 (main) and CKD-EPI 2021 (secondary).
  1c     6-variable KFRE (diabetes, hypertension). The 8-variable KFRE is not evaluated:
         serum albumin in the 7-day window of the index visit was missing for 81% of patients.
  2a/2b  Data checks: index eGFR, follow-up, ascertainment of events beyond 2 years.
  7      Threshold analysis at 5%, 10%, 20% and 40% for every equation, decision curves.

Published equations (2-year), all from Tangri et al. JAMA 2016, eAppendix 2:  risk = 1 - S0 ^ exp(LP)
  4v original   LP = -0.2201(age/10-7.036) +0.2467(male-0.5642) -0.5567(eGFR/5-7.222) +0.4510(lnACR-5.137)
                S0 original (North American) 0.9750, regional calibrated non-North American 0.9832
  4v pooled     LP = -0.2245(age/10-7.036) +0.3212(male-0.5642) -0.4553(eGFR/5-7.222) +0.4469(lnACR-5.137)
                S0 0.9676
  6v original   LP = -0.2218(age/10-7.036) +0.2553(male-0.5642) -0.5541(eGFR/5-7.222) +0.4562(lnACR-5.137)
                     -0.1475(DM-0.5106) +0.1426(HT-0.8501)
                S0 original (North American) 0.9750, regional calibrated non-North American 0.9830
  6v pooled     LP = -0.2401(age/10-7.036) +0.3209(male-0.5642) -0.4650(eGFR/5-7.222) +0.4384(lnACR-5.137)
                     +0.3018(DM-0.5106) +0.1710(HT-0.8501)
                S0 0.9707

Data: needs the R2.1 extract, which adds diabetes (DM) and hypertension (HT) columns:
    export THKFRE_DATA=/path/to/validation_dataset_ThaiKFRE_R2.1.xlsx
Run 01_clean_data.py first (same cohort as R1). Bootstrap results are cached in
outputs/derived/boot11_<DATA_TAG>/ so that a long run can be resumed:
    DATA_TAG=R2.1 python 11_revision_R2.py            # full run, 1000 resamples
    DATA_TAG=R2.1 TIME_BUDGET=150 python 11_revision_R2.py   # stop after ~150 s; run again to resume
    python 11_revision_R2.py --quick                  # 100 resamples, smoke test only
Outputs: outputs/tables/11_*.csv, outputs/logs/11_revision_R2_log.txt
"""
import sys
import numpy as np
import pandas as pd

from thkfre.config import (RAW_DATA, DERIVED_DIR, TABLE_DIR, LOG_DIR, HORIZON_DAYS, RANDOM_SEED,
                           THKFRE_SLOPE, THKFRE_S0_2Y)
from thkfre.kfre import risk_from_lp
from thkfre import metrics as M

H = HORIZON_DAYS
QUICK = "--quick" in sys.argv
NB = 100 if QUICK else 1000
log_lines = []


def log(msg=""):
    print(msg, flush=True)
    log_lines.append(str(msg))


def logit(p):
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return np.log(p / (1 - p))


def citl(t, s, risk):
    w = M.ipcw_weights(t, s, H)
    y = ((s == 1) & (t <= H)).astype(float)
    off = logit(risk)
    k = w > 0
    w, y, off = w[k], y[k], off[k]
    a = 0.0
    for _ in range(100):
        mu = 1 / (1 + np.exp(-(a + off)))
        step = np.sum(w * (y - mu)) / np.sum(w * mu * (1 - mu))
        a += step
        if abs(step) < 1e-10:
            break
    return float(a)


def egfr_ckdepi2021(cr, age, female):
    k = np.where(female, 0.7, 0.9)
    a = np.where(female, -0.241, -0.302)
    return 142 * np.minimum(cr / k, 1) ** a * np.maximum(cr / k, 1) ** -1.200 * 0.9938 ** age * np.where(female, 1.012, 1)


# ------------------------------------------------------------------ equations
def lp4(d, b=(-0.2201, 0.2467, -0.5567, 0.4510)):
    return (b[0] * (d.age / 10 - 7.036) + b[1] * (d.male - 0.5642)
            + b[2] * (d.egfr / 5 - 7.222) + b[3] * (np.log(d.uacr_mg_g) - 5.137)).to_numpy(float)


def lp6(d, b=(-0.2218, 0.2553, -0.5541, 0.4562, -0.1475, 0.1426)):
    return (b[0] * (d.age / 10 - 7.036) + b[1] * (d.male - 0.5642) + b[2] * (d.egfr / 5 - 7.222)
            + b[3] * (np.log(d.uacr_mg_g) - 5.137) + b[4] * (d.dm - 0.5106)
            + b[5] * (d.ht - 0.8501)).to_numpy(float)


POOLED_4V = (-0.2245, 0.3212, -0.4553, 0.4469)
POOLED_6V = (-0.2401, 0.3209, -0.4650, 0.4384, 0.3018, 0.1710)


def predictions(d):
    """2-year risks of every equation evaluated (Tangri 2016 eAppendix 2)."""
    l4 = lp4(d)
    return {
        "4v KFRE North American": risk_from_lp(l4, 0.9750),
        "4v KFRE non-North American": risk_from_lp(l4, 0.9832),
        "4v pooled CKD-PC": risk_from_lp(lp4(d, POOLED_4V), 0.9676),
        "6v KFRE North American": risk_from_lp(lp6(d), 0.9750),
        "6v KFRE non-North American": risk_from_lp(lp6(d), 0.9830),
        "6v pooled CKD-PC": risk_from_lp(lp6(d, POOLED_6V), 0.9707),
        "TH-KFRE-VJ (apparent)": risk_from_lp(THKFRE_SLOPE * l4, THKFRE_S0_2Y),
    }


BASELINE_FREE = ["Harrell_C", "AUC_2y", "cal_slope"]


def measures(t, s, p, full=True):
    r = {"Harrell_C": M.harrell_c(t, s, p, H), "AUC_2y": M.auc_at_horizon(t, s, p, H),
         "cal_slope": M.calibration_slope(t, s, p)[0]}
    if full:
        r.update({"mean_pred": float(np.mean(p)), "O_E": M.observed_expected(t, s, p, H),
                  "CITL": citl(t, s, p), "ICI": M.flexible_calibration(t, s, p, H)[2]["ICI"],
                  "Brier": M.brier_at_horizon(t, s, p, H), "scaled_Brier": M.scaled_brier(t, s, p, H)})
    return r


def ci(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return tuple(np.percentile(x, [2.5, 97.5])) if len(x) else (np.nan, np.nan)


import os, pickle, time
from multiprocessing import Pool
BOOT_DIR = DERIVED_DIR / ("boot11_" + os.environ.get("DATA_TAG", "R2"))
T_START = time.time()
TIME_BUDGET = float(os.environ.get("TIME_BUDGET", "1e9"))


class OutOfTime(Exception):
    pass


def _boot_one(args):
    t, s, p, ref, full, i = args
    m = measures(t[i], s[i], p[i], full)
    m["dC"] = M.harrell_c(t[i], s[i], p[i], H) - M.harrell_c(t[i], s[i], ref[i], H)
    return m


def boot_cached(key, t, s, p, ref, full, idxs, batch=100):
    """Bootstrap measures, cached in batches so that a run can be resumed."""
    BOOT_DIR.mkdir(parents=True, exist_ok=True)
    f = BOOT_DIR / f"{key}.pkl"
    res = pickle.loads(f.read_bytes()) if f.exists() else []
    with Pool(4) as pool:
        while len(res) < len(idxs):
            if time.time() - T_START > TIME_BUDGET:
                raise OutOfTime(key)
            chunk = idxs[len(res):len(res) + batch]
            res += pool.map(_boot_one, [(t, s, p, ref, full, i) for i in chunk])
            f.write_bytes(pickle.dumps(res))
    return res


def evaluate_block(d, t, s, preds, idxs, label):
    rows = []
    ref = preds["4v KFRE non-North American"]
    for name, p in preds.items():
        full = "LP only" not in name
        est = measures(t, s, p, full)
        key = f"{'q' if QUICK else 'f'}_{label}_{name}".replace(" ", "_").replace("/", "").replace("(", "").replace(")", "")
        bt_list = boot_cached(key, t, s, p, ref, full, idxs)
        bt = {k: [b[k] for b in bt_list] for k in est}
        dC = [b["dC"] for b in bt_list]
        rec = {"egfr_equation": label, "model": name, **est}
        for k in bt:
            rec[k + "_lo"], rec[k + "_hi"] = ci(bt[k])
        rec["dC_vs_4v"] = est["Harrell_C"] - M.harrell_c(t, s, ref, H)
        rec["dC_lo"], rec["dC_hi"] = ci(dC)
        rows.append(rec)
        txt = (f"  {name:38s} C {est['Harrell_C']:.3f} ({rec['Harrell_C_lo']:.3f}-{rec['Harrell_C_hi']:.3f}) "
               f"dC {rec['dC_vs_4v']:+.3f} ({rec['dC_lo']:+.3f} to {rec['dC_hi']:+.3f}) "
               f"AUC {est['AUC_2y']:.3f} ({rec['AUC_2y_lo']:.3f}-{rec['AUC_2y_hi']:.3f}) slope {est['cal_slope']:.2f} ({rec['cal_slope_lo']:.2f}-{rec['cal_slope_hi']:.2f})")
        if full:
            txt += (f" | mean {est['mean_pred']:.3f} O/E {est['O_E']:.2f} ({rec['O_E_lo']:.2f}-{rec['O_E_hi']:.2f}) "
                    f"CITL {est['CITL']:+.2f} ({rec['CITL_lo']:+.2f} to {rec['CITL_hi']:+.2f}) ICI {est['ICI']:.3f} ({rec['ICI_lo']:.3f}-{rec['ICI_hi']:.3f}) "
                    f"Brier {est['Brier']:.4f} ({rec['Brier_lo']:.4f}-{rec['Brier_hi']:.4f}) sBrier {est['scaled_Brier']:.3f}")
        log(txt)
    return rows


def thresholds_block(t, s, preds, idxs, label):
    rows = []
    keys = ["pct_flagged", "sensitivity", "specificity", "PPV", "NPV", "NNR"]
    for name, p in preds.items():
        if "LP only" in name:
            continue
        for c in (0.05, 0.10, 0.20, 0.40):
            pt = M.threshold_metrics(t, s, p, c, H)
            bt = pd.DataFrame([M.threshold_metrics(t[i], s[i], p[i], c, H) for i in idxs])
            rec = {"egfr_equation": label, "model": name, "threshold": c,
                   **{k: pt[k] for k in ["n_flagged", "events_captured"] + keys},
                   "net_benefit": M.net_benefit(t, s, p, c, H)}
            for k in keys:
                rec[k + "_lo"], rec[k + "_hi"] = ci(bt[k])
            rows.append(rec)
            log(f"  {name:38s} {c:>4.0%}: flagged {pt['n_flagged']} ({pt['pct_flagged']:.1%}), "
                f"sens {pt['sensitivity']:.2f} ({rec['sensitivity_lo']:.2f}-{rec['sensitivity_hi']:.2f}), "
                f"spec {pt['specificity']:.2f}, PPV {pt['PPV']:.2f}, NPV {pt['NPV']:.3f}, NNR {pt['NNR']:.1f}, "
                f"NB {rec['net_benefit']:.4f}")
    return rows


# ------------------------------------------------------------------ main
def main():
    df = pd.read_csv(DERIVED_DIR / "analysis_cohort.csv")
    raw = pd.read_excel(RAW_DATA)
    raw["study_id"] = np.arange(1, len(raw) + 1)
    extra = raw[["study_id", "DM", "HT", "Date of event", "vstdate", "Event : No0,HD1,PD2,KT3", "Dead"]]
    d = df.merge(extra, on="study_id", how="left", validate="one_to_one")
    assert len(d) == len(df) == 1057
    d = d.rename(columns={"DM": "dm", "HT": "ht"})
    t, s = d.time_days.to_numpy(float), d.status.to_numpy(int)
    n = len(d)

    # ---------------- A. data checks (editor 2a, 2b)
    log("A. DATA CHECKS")
    log(f"  index eGFR (CKD-EPI 2009): min {d.egfr.min():.1f}, max {d.egfr.max():.1f}; >= 60: {(d.egfr >= 60).sum()}")
    e21 = egfr_ckdepi2021(d.creatinine.to_numpy(float), d.age.to_numpy(float), (d.male == 0).to_numpy())
    e21 = np.where(np.isnan(e21), d.egfr, e21)
    log(f"  index eGFR (CKD-EPI 2021): median {np.median(e21):.1f}; >= 60: {(e21 >= 60).sum()} "
        f"(range {np.nanmin(e21):.1f}-{np.nanmax(e21):.1f}); < 30: {(e21 < 30).sum()}")
    days = (d["Date of event"] - d["vstdate"]).dt.days
    krt = d["Event : No0,HD1,PD2,KT3"] > 0
    log(f"  kidney replacement therapy recorded at any time: {krt.sum()}; within 2 y: {(s == 1).sum()}; "
        f"after day 730: {(krt & (s != 1)).sum()} (days {int(days[krt & (s != 1)].min())}-{int(days[krt & (s != 1)].max())})")
    log(f"  deaths recorded after day 730: {((d.Dead == 1) & (s != 2)).sum()}")
    log(f"  censored before day 730: {((s == 0) & (t < H)).sum()} (days {sorted(t[(s == 0) & (t < H)].astype(int).tolist())})")
    end_window = pd.to_datetime(d.vstdate) + pd.Timedelta(days=H)
    extra_obs = (pd.Timestamp("2025-03-31") - end_window).dt.days
    log(f"  records reviewed to 31 Mar 2025: time after each patient's 2-year point, median "
        f"{extra_obs.median():.0f} days (range {extra_obs.min()}-{extra_obs.max()})")

    # ---------------- B. new characteristics
    log("\nB. DIABETES AND HYPERTENSION (Table 1 additions)")
    for c in ["dm", "ht"]:
        log(f"  {c}: {int(d[c].sum())} ({d[c].mean():.1%}); by status {d.groupby('status')[c].mean().round(3).to_dict()}")
    t1 = []
    for c in ["dm", "ht"]:
        for g, lab in [(None, "All"), (1, "Kidney failure"), (2, "Death before KF"), (0, "Neither")]:
            m = np.ones(n, bool) if g is None else (s == g)
            t1.append({"variable": c, "group": lab, "n": int(m.sum()), "count": int(d[c][m].sum()),
                       "pct": float(d[c][m].mean())})
    pd.DataFrame(t1).to_csv(TABLE_DIR / "11_table1_additions.csv", index=False)

    # ---------------- C. validation of all equations
    rng = np.random.default_rng(RANDOM_SEED)
    idxs = [rng.integers(0, n, n) for _ in range(NB)]
    log(f"\nC. VALIDATION OF PUBLISHED EQUATIONS, 2 years ({NB} bootstrap resamples; equations held fixed)")
    rows = []
    log(" eGFR CKD-EPI 2009 (main analysis)")
    rows += evaluate_block(d, t, s, predictions(d), idxs, "CKD-EPI 2009")
    d21 = d.copy()
    d21["egfr"] = e21
    log(" eGFR CKD-EPI 2021 (secondary analysis)")
    rows += evaluate_block(d21, t, s, predictions(d21), idxs, "CKD-EPI 2021")
    pd.DataFrame(rows).to_csv(TABLE_DIR / "11_validation_all_equations.csv", index=False)

    # ---------------- D. thresholds and decision curves
    log("\nD. THRESHOLDS 5%, 10%, 20%, 40% (CKD-EPI 2009)")
    tr = thresholds_block(t, s, predictions(d), idxs, "CKD-EPI 2009")
    log(" CKD-EPI 2021")
    tr += thresholds_block(t, s, predictions(d21), idxs, "CKD-EPI 2021")
    pd.DataFrame(tr).to_csv(TABLE_DIR / "11_thresholds.csv", index=False)
    grid = np.round(np.arange(0.01, 0.501, 0.01), 2)
    dca = pd.DataFrame({"threshold": grid,
                        "treat_all": [M.net_benefit_treat_all(t, s, pt, H) for pt in grid]})
    for name, p in predictions(d).items():
        if "LP only" not in name:
            dca[name] = [M.net_benefit(t, s, p, pt, H) for pt in grid]
    dca.to_csv(TABLE_DIR / "11_decision_curves.csv", index=False)
    # reclassification at 5%
    p_nna = predictions(d)["4v KFRE non-North American"]
    p_th = predictions(d)["TH-KFRE-VJ (apparent)"]
    for c_th in (0.05, 0.06):
        both = (p_nna >= 0.10) & (p_th >= c_th)
        only_n = (p_nna >= 0.10) & (p_th < c_th)
        only_t = (p_nna < 0.10) & (p_th >= c_th)
        log(f"  nonNA >=10% vs TH-KFRE-VJ >={c_th:.0%}: both {both.sum()}, nonNA only {only_n.sum()} "
            f"({(s[only_n] == 1).sum()} KF), TH only {only_t.sum()} ({(s[only_t] == 1).sum()} KF)")

    (LOG_DIR / ("11_revision_R2_log" + ("_quick" if QUICK else "") + ".txt")).write_text("\n".join(log_lines), encoding="utf-8")


if __name__ == "__main__":
    try:
        main()
    except OutOfTime as e:
        print(f"OUT OF TIME at {e}; run again to resume", flush=True)
        sys.exit(3)
