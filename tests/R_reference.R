# Reference fit in R for tests/test_finegray.py.
# Reproduces the Cox and Fine-Gray coefficients that the Python
# implementation (thkfre/finegray.py) is checked against.
# Requires: R >= 4.3, packages 'survival' and 'readxl'.
# Usage:    Rscript tests/R_reference.R path/to/validation_dataset_ThaiKFRE.xlsx

library(survival)
library(readxl)

args <- commandArgs(trailingOnly = TRUE)
df <- as.data.frame(read_excel(args[1]))

# Predictors: age/10, male, eGFR/5, ln(UACR).
# Centring does not change the coefficients.
X <- data.frame(age10 = df$age / 10,
                male  = df$gender,
                egfr5 = df$egfr_new / 5,
                lnuacr = log(df$UACR_true))
X <- as.data.frame(scale(X, center = TRUE, scale = FALSE))

time <- df$time_to_kidneyfailure
# 0 = censored, 1 = kidney failure,
# 2 = death before kidney failure (competing event)
status <- ifelse(df$outcome == 1, 1, ifelse(df$Dead == 1, 2, 0))

# 1. Cox model, death treated as censoring
cox <- coxph(Surv(time, df$outcome == 1) ~ age10 + male + egfr5 + lnuacr, data = X)

# 2. Fine-Gray model: finegray() builds the censoring-weighted
#    data set, then coxph() is fitted with those weights
status <- factor(status, levels = 0:2, labels = c("censor", "kf", "death"))
dat <- cbind(X, time = time, status = status)
fg  <- finegray(Surv(time, status) ~ ., data = dat, etype = "kf")
fgm <- coxph(Surv(fgstart, fgstop, fgstatus) ~ age10 + male + egfr5 + lnuacr,
             weights = fgwt, data = fg)

options(digits = 15)
cat("Cox (death censored):\n");  print(coef(cox))
cat("Fine-Gray (death competing):\n"); print(coef(fgm))
cat("R version:", R.version.string, "\n")
cat("survival:", as.character(packageVersion("survival")), "\n")
