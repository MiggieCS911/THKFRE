"""Step 10 - Analyses requested by the reviewers, BMC Nephrology revision R1 (Dec 2026).

1. 95% CIs for the 2-year Aalen-Johansen cumulative incidence of kidney failure and of
   death before kidney failure (Reviewer 2).
2. Bootstrap 95% CIs for the measures in Table 2 that lacked them: ICI of all equations,
   and Brier / scaled Brier of TH-KFRE (apparent). Equations are held fixed in each
   resample, as for the other CIs in Table 2 (Reviewer 1, point 10).
3. Sensitivity analysis with alternative eGFR equations (Reviewer 1, point 4):
   CKD-EPI 2021 race-free creatinine equation (Inker et al. NEJM 2021) and the Thai eGFR
   equation (Praditpornsilpa et al. NDT 2011: 375.5 x Scr^-0.848 x age^-0.364 x 0.712 if
   female). The cohort is unchanged; only the eGFR entered into the equations changes.
4. Comparison with eGFR/albuminuria referral criteria (Reviewer 1, point 13):
   Thai CKD guideline 2022 static criteria (eGFR < 30 or UACR > 300 mg/g), eGFR < 30 alone,
   and eGFR < 15 (CKD G5) as a comparator for preparation for KRT. eGFR-decline criteria
   cannot be applied (single baseline value).

Outputs: outputs/tables/10_*.csv, outputs/logs/10_revision_R2_log.txt
"""
import numpy as np
import pandas as pd

from thkfre.config import (DERIVED_DIR, TABLE_DIR, LOG_DIR, HORIZON_DAYS, RANDOM_SEED, N_BOOTSTRAP,
                           KFRE_S0_2Y_NORTH_AMERICA as S0_NA, KFRE_S0_2Y_NON_NORTH_AMERICA as S0_NNA,
                           THKFRE_SLOPE, THKFRE_S0_2Y)
from thkfre.kfre import linear_predictor, risk_from_lp
from thkfre import metrics as M

H = HORIZON_DAYS
log_lines = []


def log(msg=""):
    print(msg)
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


def ci(x):
    lo, hi = np.percentile(np.asarray(x, float), [2.5, 97.5])
    return lo, hi


def egfr_ckdepi2021(cr, age, female):
    k = np.where(female, 0.7, 0.9)
    a = np.where(female, -0.241, -0.302)
    return 142 * np.minimum(cr / k, 1) ** a * np.maximum(cr / k, 1) ** -1.200 * 0.9938 ** age * np.where(female, 1.012, 1)


def egfr_thai(cr, age, female):
    return 375.5 * cr ** -0.848 * age ** -0.364 * np.where(female, 0.712, 1)


def risks(df):
    lp = linear_predictor(df)
    return {"KFRE North American": risk_from_lp(lp, S0_NA),
            "KFRE non-North American": risk_from_lp(lp, S0_NNA),
            "TH-KFRE": risk_from_lp(THKFRE_SLOPE * lp, THKFRE_S0_2Y)}


def main():
    df = pd.read_csv(DERIVED_DIR / "analysis_cohort.csv")
    t, s = df.time_days.to_numpy(float), df.status.to_numpy(int)
    n = len(df)
    rng = np.random.default_rng(RANDOM_SEED)
    idxs = [rng.integers(0, n, n) for _ in range(N_BOOTSTRAP)]

    # ---------------- 1. cumulative incidence
    rows = []
    for code, name in [(1, "kidney failure"), (2, "death before kidney failure")]:
        est = M.aalen_johansen(t, s, H, code)
        lo, hi = ci([M.aalen_johansen(t[i], s[i], H, code) for i in idxs])
        rows.append({"outcome": name, "cif_2y": est, "lo": lo, "hi": hi})
        log(f"2-year cumulative incidence of {name}: {est:.1%} ({lo:.1%} to {hi:.1%})")
    pd.DataFrame(rows).to_csv(TABLE_DIR / "10_cumulative_incidence.csv", index=False)

    # ---------------- 2. missing CIs in Table 2
    preds = risks(df)
    rows = []
    for name, p in preds.items():
        rec = {"model": name,
               "ICI": M.flexible_calibration(t, s, p, H)[2]["ICI"],
               "Brier": M.brier_at_horizon(t, s, p, H),
               "scaled_Brier": M.scaled_brier(t, s, p, H)}
        bt = {"ICI": [], "Brier": [], "scaled_Brier": []}
        for i in idxs:
            bt["ICI"].append(M.flexible_calibration(t[i], s[i], p[i], H)[2]["ICI"])
            bt["Brier"].append(M.brier_at_horizon(t[i], s[i], p[i], H))
            bt["scaled_Brier"].append(M.scaled_brier(t[i], s[i], p[i], H))
        for k in bt:
            rec[k + "_lo"], rec[k + "_hi"] = ci(bt[k])
        rows.append(rec)
        log(f"{name:26s} ICI {rec['ICI']:.3f} ({rec['ICI_lo']:.3f}-{rec['ICI_hi']:.3f}); "
            f"Brier {rec['Brier']:.4f} ({rec['Brier_lo']:.4f}-{rec['Brier_hi']:.4f}); "
            f"scaled {rec['scaled_Brier']:.3f} ({rec['scaled_Brier_lo']:.3f}-{rec['scaled_Brier_hi']:.3f})")
    pd.DataFrame(rows).to_csv(TABLE_DIR / "10_table2_additional_ci.csv", index=False)

    # ---------------- 3. alternative eGFR equations
    cr = pd.to_numeric(df.creatinine, errors="coerce").to_numpy()
    female = (df.male == 0).to_numpy()
    age = df.age.to_numpy(float)
    miss = np.isnan(cr)
    log(f"\nCreatinine missing for {miss.sum()} patient(s): recorded eGFR kept for them")
    rows = []
    for eq_name, fun in [("CKD-EPI 2009 (main analysis)", None),
                         ("CKD-EPI 2021", egfr_ckdepi2021), ("Thai eGFR", egfr_thai)]:
        d = df.copy()
        if fun is not None:
            e = fun(cr, age, female)
            d["egfr"] = np.where(miss, df.egfr, e)
            d["egfr5"] = d["egfr"] / 5
        log(f"{eq_name}: median eGFR {d.egfr.median():.1f}; eGFR >= 60: {(d.egfr >= 60).sum()}; "
            f"eGFR < 30: {(d.egfr < 30).sum()}")
        for name, p in risks(d).items():
            rec = {"egfr_equation": eq_name, "model": name,
                   "median_egfr": d.egfr.median(),
                   "Harrell_C": M.harrell_c(t, s, p, H), "O_E": M.observed_expected(t, s, p, H),
                   "CITL": citl(t, s, p), "cal_slope": M.calibration_slope(t, s, p)[0],
                   "pct_flagged_10": float(np.mean(p >= 0.10)),
                   "sens_10": M.threshold_metrics(t, s, p, 0.10, H)["sensitivity"]}
            bt = {k: [] for k in ["Harrell_C", "O_E", "CITL", "cal_slope"]}
            for i in idxs:
                bt["Harrell_C"].append(M.harrell_c(t[i], s[i], p[i], H))
                bt["O_E"].append(M.observed_expected(t[i], s[i], p[i], H))
                bt["CITL"].append(citl(t[i], s[i], p[i]))
                bt["cal_slope"].append(M.calibration_slope(t[i], s[i], p[i])[0])
            for k in bt:
                rec[k + "_lo"], rec[k + "_hi"] = ci(bt[k])
            rows.append(rec)
            log(f"   {name:26s} C {rec['Harrell_C']:.3f}  O/E {rec['O_E']:.2f} ({rec['O_E_lo']:.2f}-{rec['O_E_hi']:.2f})  "
                f"CITL {rec['CITL']:+.2f}  slope {rec['cal_slope']:.2f} ({rec['cal_slope_lo']:.2f}-{rec['cal_slope_hi']:.2f})  "
                f"flagged@10% {rec['pct_flagged_10']:.1%} sens {rec['sens_10']:.2f}")
    pd.DataFrame(rows).to_csv(TABLE_DIR / "10_egfr_equations.csv", index=False)

    # ---------------- 4. guideline criteria
    rules = {"Thai guideline 2022 (eGFR <30 or UACR >300 mg/g)": ((df.egfr < 30) | (df.uacr_mg_g > 300)).to_numpy(float),
             "eGFR <30 mL/min/1.73 m2": (df.egfr < 30).to_numpy(float),
             "eGFR <15 mL/min/1.73 m2": (df.egfr < 15).to_numpy(float)}
    keys = ["pct_flagged", "sensitivity", "specificity", "PPV", "NPV", "NNR"]
    rows = []
    for name, r in rules.items():
        point = M.threshold_metrics(t, s, r, 0.5, H)
        bt = pd.DataFrame([M.threshold_metrics(t[i], s[i], r[i], 0.5, H) for i in idxs])
        rec = {"rule": name, **{k: point[k] for k in ["n_flagged", "events_captured"] + keys}}
        for k in keys:
            rec[k + "_lo"], rec[k + "_hi"] = ci(bt[k])
        for pt in (0.05, 0.10, 0.20, 0.40):
            rec[f"NB_{int(pt * 100)}"] = M.net_benefit(t, s, r, pt, H)
        rows.append(rec)
        log(f"{name}: flagged {point['n_flagged']} ({point['pct_flagged']:.1%}), sens {point['sensitivity']:.2f} "
            f"({rec['sensitivity_lo']:.2f}-{rec['sensitivity_hi']:.2f}), spec {point['specificity']:.2f}, "
            f"PPV {point['PPV']:.2f} ({rec['PPV_lo']:.2f}-{rec['PPV_hi']:.2f}), NNR {point['NNR']:.1f}; "
            f"NB@10% {rec['NB_10']:.4f}, NB@40% {rec['NB_40']:.4f}")
    pd.DataFrame(rows).to_csv(TABLE_DIR / "10_guideline_criteria.csv", index=False)
    grid = np.round(np.arange(0.01, 0.501, 0.01), 2)
    dca = pd.DataFrame({"threshold": grid})
    for name, r in rules.items():
        dca[name] = [M.net_benefit(t, s, r, pt, H) for pt in grid]
    dca.to_csv(TABLE_DIR / "10_decision_curve_rules.csv", index=False)
    for name in ["KFRE-nonNA", "TH-KFRE v1.0"]:
        pass
    (LOG_DIR / "10_revision_R2_log.txt").write_text("\n".join(log_lines), encoding="utf-8")


if __name__ == "__main__":
    main()
