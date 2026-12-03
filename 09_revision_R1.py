"""Step 9 - Additional analyses requested in BMC Nephrology revision R1 (Nov 2026).

1. Calibration-in-the-large (CITL) as defined by Riley et al. BMJ 2024;384:e074820:
   intercept `a` of  logit(p) = a + 1*logit(predicted risk)  (predicted risk as offset).
   Outcome = kidney failure within 2 years. Deaths before kidney failure are non-events with
   known status; the 3 patients censored before 2 years get weight 0 and the others
   inverse-probability-of-censoring weights (same weights as the Brier score and AUC).
   a = 0 ideal; a < 0 over-prediction; a > 0 under-prediction.
2. The CKD-PC "pooled" 4-variable KFRE (Tangri et al. JAMA 2016;315:164-74, Table 2;
   coefficients to 4 decimals as reported by Wang et al. BMC Nephrol 2019;20:451):
   LP = -0.2245*(age/10-7.036) + 0.3212*(male-0.5642) - 0.4553*(eGFR/5-7.222)
        + 0.4469*(ln UACR-5.137)
   Discrimination and the calibration slope do not depend on the baseline survival, so they
   are reported here. The pooled 2-year baseline survival is given only in the JAMA
   supplement (eAppendix 2); set POOLED_S0_2Y below to add O/E and CITL.

Outputs: outputs/tables/09_citl.csv, outputs/tables/09_pooled_kfre.csv,
         outputs/logs/09_revision_R1_log.txt
"""
import numpy as np
import pandas as pd

from thkfre.config import DERIVED_DIR, TABLE_DIR, LOG_DIR, HORIZON_DAYS, RANDOM_SEED, N_BOOTSTRAP
from thkfre.kfre import linear_predictor, risk_from_lp
from thkfre import metrics as M

H = HORIZON_DAYS
POOLED_BETA = {"age10": -0.2245, "male": 0.3212, "egfr5": -0.4553, "ln_uacr": 0.4469}
POOLED_S0_2Y = None          # fill in from Tangri 2016 eAppendix 2 if available

log_lines = []


def log(msg=""):
    print(msg)
    log_lines.append(str(msg))


def logit(p):
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return np.log(p / (1 - p))


def citl(time, status, risk, horizon=H):
    """Weighted logistic intercept with logit(risk) as offset (Newton-Raphson)."""
    w = M.ipcw_weights(time, status, horizon)
    y = ((status == 1) & (time <= horizon)).astype(float)
    off = logit(risk)
    keep = w > 0
    w, y, off = w[keep], y[keep], off[keep]
    a = 0.0
    for _ in range(100):
        mu = 1 / (1 + np.exp(-(a + off)))
        grad = np.sum(w * (y - mu))
        hess = np.sum(w * mu * (1 - mu))
        step = grad / hess
        a += step
        if abs(step) < 1e-10:
            break
    return float(a), float(np.sqrt(1 / hess))


def main():
    df = pd.read_csv(DERIVED_DIR / "analysis_cohort.csv")
    pr = pd.read_csv(DERIVED_DIR / "03_predictions.csv")
    assert (df.study_id.to_numpy() == pr.study_id.to_numpy()).all()
    t = df.time_days.to_numpy(float)
    s = df.status.to_numpy(int)
    n = len(df)
    preds = {
        "KFRE North American": pr["M0a KFRE-NA"].to_numpy(),
        "KFRE non-North American": pr["M0b KFRE-nonNA"].to_numpy(),
        "TH-KFRE (apparent)": pr["M2 Recal. baseline+slope"].to_numpy(),
    }
    lp_pooled = linear_predictor(df, beta=POOLED_BETA)
    if POOLED_S0_2Y is not None:
        preds["Pooled KFRE (CKD-PC)"] = risk_from_lp(lp_pooled, POOLED_S0_2Y)

    log(f"Cohort n = {n}; KF events = {(s == 1).sum()}; deaths = {(s == 2).sum()}")
    rng = np.random.default_rng(RANDOM_SEED)
    idxs = [rng.integers(0, n, n) for _ in range(N_BOOTSTRAP)]

    # ---------------- 1. CITL
    rows = []
    for name, p in preds.items():
        a, se = citl(t, s, p)
        oe = M.observed_expected(t, s, p, H)
        boot = np.array([citl(t[i], s[i], p[i])[0] for i in idxs])
        lo, hi = np.percentile(boot, [2.5, 97.5])
        rows.append({"model": name, "CITL": a, "CITL_lo": lo, "CITL_hi": hi,
                     "CITL_model_SE": se, "O_E": oe})
        log(f"{name:28s} CITL = {a:+.3f} ({lo:+.3f} to {hi:+.3f}); O/E = {oe:.3f}")
    # optimism-corrected CITL for TH-KFRE: refit M2 (baseline + slope) in each resample
    from thkfre.finegray import fit_finegray
    lp0 = linear_predictor(df)
    seeds = np.random.SeedSequence(RANDOM_SEED).generate_state(N_BOOTSTRAP)
    opt = []
    for seed in seeds:
        i = np.random.default_rng(seed).integers(0, n, n)
        fg = fit_finegray(lp0[i], t[i], s[i], names=["KFRE_LP"])
        b, s0 = float(fg.beta[0]), float(np.exp(-fg.cumhaz_at(H)))
        app = citl(t[i], s[i], risk_from_lp(b * lp0[i], s0))[0]
        test = citl(t, s, risk_from_lp(b * lp0, s0))[0]
        opt.append(app - test)
    th = [r for r in rows if r["model"].startswith("TH-KFRE")][0]
    th["CITL_optimism"] = float(np.mean(opt))
    th["CITL_corrected"] = th["CITL"] - th["CITL_optimism"]
    log(f"TH-KFRE CITL optimism = {th['CITL_optimism']:+.4f}; corrected = {th['CITL_corrected']:+.3f}")
    pd.DataFrame(rows).to_csv(TABLE_DIR / "09_citl.csv", index=False)

    # ---------------- 2. pooled KFRE: discrimination and slope (baseline-free)
    p_any = risk_from_lp(lp_pooled, 0.975)      # any S0: C, AUC and slope are unaffected
    lp_orig = linear_predictor(df)
    point = {"Harrell_C": M.harrell_c(t, s, p_any, H),
             "AUC_2y": M.auc_at_horizon(t, s, p_any, H),
             "cal_slope": M.calibration_slope(t, s, p_any)[0]}
    ref = {"Harrell_C": M.harrell_c(t, s, risk_from_lp(lp_orig, 0.9832), H)}
    boot = []
    for i in idxs:
        boot.append({"Harrell_C": M.harrell_c(t[i], s[i], p_any[i], H),
                     "AUC_2y": M.auc_at_horizon(t[i], s[i], p_any[i], H),
                     "cal_slope": M.calibration_slope(t[i], s[i], p_any[i])[0],
                     "dC": M.harrell_c(t[i], s[i], p_any[i], H)
                           - M.harrell_c(t[i], s[i], risk_from_lp(lp_orig[i], 0.9832), H)})
    boot = pd.DataFrame(boot)
    rec = {"model": "Pooled KFRE (CKD-PC), 4-variable"}
    for k, v in point.items():
        rec[k] = v
        rec[k + "_lo"], rec[k + "_hi"] = np.percentile(boot[k], [2.5, 97.5])
    rec["delta_C_vs_original"] = point["Harrell_C"] - ref["Harrell_C"]
    rec["delta_C_lo"], rec["delta_C_hi"] = np.percentile(boot["dC"], [2.5, 97.5])
    rec["spearman_LP_pooled_vs_original"] = pd.Series(lp_pooled).corr(pd.Series(lp_orig), method="spearman")
    pd.DataFrame([rec]).to_csv(TABLE_DIR / "09_pooled_kfre.csv", index=False)
    log("")
    log("Pooled 4-variable KFRE (baseline-free measures):")
    for k, v in rec.items():
        log(f"  {k}: {v}")
    (LOG_DIR / "09_revision_R1_log.txt").write_text("\n".join(log_lines), encoding="utf-8")


if __name__ == "__main__":
    main()
