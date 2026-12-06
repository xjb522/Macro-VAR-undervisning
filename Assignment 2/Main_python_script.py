"""
Homework 2: Structural VARs, impulse responses and variance decomposition

Main_python_script.py runs Questions 1-8 using the Swedish VAR(3)
from Homework 1, with a constant and seven impulse dummies.
It reuses VAR_OLS, comp_M and VAR_stability from Afkevering_rettet.py.

Project layout:
    Assignment 2/
        VARSWE.xls
        Main_python_script.py
        Afkevering_rettet.py
        HW2_Bjornland_3_dummies.py

The course-provided s_master.py must also be available on the Python
import path (for example, in Assignment 2). It is a course dependency,
not a new implementation submitted for this assignment. Keep any other
dependencies imported by Afkevering_rettet.py available as well.

Python packages: numpy, pandas, matplotlib, scipy, statsmodels, xlrd
(for reading .xls files), and tabulate (used by s_master.py).

Run from the project root:
    python "Assignment 2/Main_python_script.py"

Optional sensitivity check for Question 5:
    python "Assignment 2/HW2_Bjornland_3_dummies.py"

The sensitivity script replaces the seven baseline dummies with
Bjornland's three Swedish impulse dummies and a linear trend.
It is separate from the baseline and does not change its results.
"""

# %% 0. Imports and settings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import chi2, f, jarque_bera
from statsmodels.stats.diagnostic import acorr_ljungbox, het_arch
from s_master import march, multnorm, jcitestexog, johcontest

from Aflevering_rettet import VAR_OLS, comp_M, VAR_stability

DATA_PATH = Path("Assignment 2/VARSWE.xls")
P_MAX = 6                # Maximum lag order for model selection
P = 3                    # VAR lag order investigated in questions 4-7
H_MAX = 4                # Autocorrelation test horizons
ARCH_LAGS = 2
JOHANSEN_MODEL = 3       # Course function's H1 ("ci") specification

VAR_COLS = [
    "Foreign interest rate",
    "GDP_log",
    "Annual inflation rate",
    "Domestic interest rate",
    "REER_log_diff",
]
DUMMY_COLS = [
    "Dummy.2",  # 1992Q3
    "Dummy",    # 1993Q1
    "Dummy.1",  # 1995Q4
    "Dummy.3",
    "Dummy.4",
    "Dummy.5",
    "Dummy.6",
]


# %% 1. Load, transform and align data (question 1)
if not DATA_PATH.exists():
    raise FileNotFoundError(
        f"Cannot find {DATA_PATH}. Change DATA_PATH to the location of VARSWE.xls."
    )

data = pd.read_excel(DATA_PATH, index_col=0)
data.index = pd.to_datetime(data.index)
data = data.apply(pd.to_numeric, errors="raise")

if (data[["GDP", "Real effective exchange rate"]] <= 0).any().any():
    raise ValueError("GDP and the real effective exchange rate must be positive for logs.")

data["GDP_log"] = np.log(data["GDP"])
data["REER_log_diff"] = np.log(data["Real effective exchange rate"]).diff()

# One date index shared by the endogenous data and ALL THREE dummies.
model_df = data[VAR_COLS + DUMMY_COLS].dropna()

print(model_df[VAR_COLS].columns.tolist())

y = model_df[VAR_COLS].to_numpy(dtype=float)        # (91, 5)
exog = model_df[DUMMY_COLS].to_numpy(dtype=float)   # (91, 3)
T, K = y.shape


# %% 1. Reduced form VAR estimation

B, U, Sigma, X, Y = VAR_OLS(y, P, exog)

# Extract coefficient matrices
A1 = B[:, 1:6]
A2 = B[:, 6:11]
A3 = B[:, 11:16]

# Companion matrix
F = comp_M(B, K, P)

# Stability
stable, eigenvalues, max_eigenvalue = VAR_stability(F)

print("Stable VAR:", stable)
print("Maximum eigenvalue:", max_eigenvalue)

print("\nResidual covariance matrix:")
print(Sigma)

# %% 2. Structural identification

def Identify_Cholesky(Sigma, ordering=None):

    K = Sigma.shape[0]

    if ordering is None:
        ordering = np.arange(K)

    # Reorder covariance matrix
    Sigma_ordered = Sigma[np.ix_(ordering, ordering)]

    # Cholesky decomposition
    S_ordered = np.linalg.cholesky(Sigma_ordered)

    # Return to original ordering
    inverse_order = np.argsort(ordering)

    S = S_ordered[np.ix_(inverse_order, inverse_order)]

    return S


# Model 1: Interest rate before exchange rate
S1 = Identify_Cholesky(
    Sigma,
    ordering=[0, 1, 2, 3, 4]
)

# Model 2: Exchange rate before interest rate
S2 = Identify_Cholesky(
    Sigma,
    ordering=[0, 1, 2, 4, 3]
)

print("Model 1:")
print(np.round(S1, 5))

print("\nModel 2:")
print(np.round(S2, 5))

# %% 3. Check structural identification

print("Model 1: S45 =", S1[3, 4])
print("Model 2: S54 =", S2[4, 3])

print("\nCovariance reconstruction:")

print(
    "Model 1:",
    np.allclose(Sigma, S1 @ S1.T)
)

print(
    "Model 2:",
    np.allclose(Sigma, S2 @ S2.T)
)

# Automatic validation
assert np.isclose(S1[3, 4], 0)
assert np.isclose(S2[4, 3], 0)

assert np.allclose(Sigma, S1 @ S1.T)
assert np.allclose(Sigma, S2 @ S2.T)

# %% 4. Reduced form impulse responses

def MA_representation(F, K, H):

    # Selection matrix
    J = np.hstack([
        np.eye(K),
        np.zeros((K, F.shape[0] - K))
    ])

    # Storage
    Phi = np.zeros((H + 1, K, K))

    # F to the power of zero
    F_power = np.eye(F.shape[0])

    for h in range(H + 1):

        Phi[h] = J @ F_power @ J.T

        F_power = F_power @ F

    return Phi

H = 40

Phi = MA_representation(F, K, H)

print("Dimensions of Phi:", Phi.shape)
print("\nPhi at horizon 0:")
print(Phi[0])

# %% 5. Structural impulse responses

def Structural_IRF(Phi, S):

    Theta = np.zeros_like(Phi)

    for h in range(Phi.shape[0]):

        Theta[h] = Phi[h] @ S

    return Theta


Theta1 = Structural_IRF(Phi, S1)
Theta2 = Structural_IRF(Phi, S2)

print("Structural IRF shape:", Theta1.shape)

# At impact, Theta_0 must be equal to S
assert np.allclose(Theta1[0], S1)
assert np.allclose(Theta2[0], S2)

# %% 6. Monetary policy impulse responses

MP = 3
ER = 4
IR = 3

# Normalize the monetary policy shock
IRF1 = Theta1[:, :, MP] / Theta1[0, IR, MP]
IRF2 = Theta2[:, :, MP] / Theta2[0, IR, MP]

# Domestic interest rate
Interest_IRF1 = IRF1[:, IR]
Interest_IRF2 = IRF2[:, IR]

# Real exchange rate in levels (%)
Exchange_IRF1 = 100 * np.cumsum(IRF1[:, ER])
Exchange_IRF2 = 100 * np.cumsum(IRF2[:, ER])

# %% 7. Plot structural impulse responses

horizons = np.arange(H + 1)

fig, axes = plt.subplots(1, 2, figsize=(13, 5))

# Domestic interest rate
axes[0].plot(
    horizons, Interest_IRF1,
    label="Cholesky (i-exc)"
)

axes[0].plot(
    horizons, Interest_IRF2,
    linestyle="--",
    label="Cholesky (exc-i)"
)

axes[0].axhline(0, color="black", linewidth=0.8)
axes[0].set_title("Domestic interest rate")
axes[0].set_xlabel("Quarters")
axes[0].set_ylabel("Percentage points")
axes[0].legend()
axes[0].grid(alpha=0.3)


# Real exchange rate
axes[1].plot(
    horizons, Exchange_IRF1,
    label="Cholesky (i-exc)"
)

axes[1].plot(
    horizons, Exchange_IRF2,
    linestyle="--",
    label="Cholesky (exc-i)"
)

axes[1].axhline(0, color="black", linewidth=0.8)
axes[1].set_title("Real exchange rate")
axes[1].set_xlabel("Quarters")
axes[1].set_ylabel("Percent")
axes[1].legend()
axes[1].grid(alpha=0.3)

plt.tight_layout()
plt.show()

# %% 8. Forecast error variance decomposition

def FEVD(Theta):

    H, K, _ = Theta.shape

    variance_decomp = np.zeros((H, K, K))

    for h in range(H):

        for i in range(K):

            # Total forecast error variance
            denominator = np.sum(
                Theta[:h + 1, i, :] ** 2
            )

            for j in range(K):

                # Contribution from shock j
                numerator = np.sum(
                    Theta[:h + 1, i, j] ** 2
                )

                variance_decomp[h, i, j] = (
                    numerator / denominator
                )

    return variance_decomp


FEVD1 = FEVD(Theta1)
FEVD2 = FEVD(Theta2)

print("FEVD shape:", FEVD1.shape)

# %% 9. FEVD for exchange rate in levels

Theta1_level = Theta1.copy()
Theta2_level = Theta2.copy()

# Cumulate exchange rate responses to ALL shocks
Theta1_level[:, ER, :] = np.cumsum(
    Theta1[:, ER, :],
    axis=0
)

Theta2_level[:, ER, :] = np.cumsum(
    Theta2[:, ER, :],
    axis=0
)

FEVD1_level = FEVD(Theta1_level)
FEVD2_level = FEVD(Theta2_level)

# %% 10. Check FEVD

print(
    "Model 1:",
    np.allclose(FEVD1_level.sum(axis=2), 1)
)

print(
    "Model 2:",
    np.allclose(FEVD2_level.sum(axis=2), 1)
)

# %% 11. FEVD comparison table

selected_horizons = [1, 4, 8, 20, 40]

rows = []

for h in selected_horizons:

    for name, result in [
        ("Model 1", FEVD1_level),
        ("Model 2", FEVD2_level)
    ]:

        rows.append({
            "Horizon": h,
            "Model": name,

            "MP shock -> Interest rate":
                100 * result[h - 1, IR, MP],

            "ER shock -> Interest rate":
                100 * result[h - 1, IR, ER],

            "MP shock -> Exchange rate":
                100 * result[h - 1, ER, MP],

            "ER shock -> Exchange rate":
                100 * result[h - 1, ER, ER]
        })

FEVD_table = pd.DataFrame(rows)

print(FEVD_table.round(3).to_string(index=False))

# %% 12. Plot FEVD

forecast_horizons = np.arange(1, H + 1)

fig, axes = plt.subplots(2, 2, figsize=(12, 8))

combinations = [
    (IR, MP, "MP shock on interest rate"),
    (IR, ER, "ER shock on interest rate"),
    (ER, MP, "MP shock on exchange rate"),
    (ER, ER, "ER shock on exchange rate")
]

for ax, (i, j, title) in zip(axes.flat, combinations):

    ax.plot(
        forecast_horizons,
        100 * FEVD1_level[:H, i, j],
        label="Model 1"
    )

    ax.plot(
        forecast_horizons,
        100 * FEVD2_level[:H, i, j],
        linestyle="--",
        label="Model 2"
    )

    ax.set_title(title)
    ax.set_xlabel("Forecast horizon (quarters)")
    ax.set_ylabel("Variance share (%)")
    ax.set_ylim(0, 100)
    ax.grid(alpha=0.3)
    ax.legend()

plt.tight_layout()
plt.show()

# %% HW2 Q3: Companion matrix from a rank-3 VECM

def vecm_companion(pi, gamma1, gamma2):
    """Convert a VECM with two lagged differences to a VAR(3) companion."""
    k = pi.shape[0]
    I = np.eye(k)
    Z = np.zeros((k, k))

    A1 = I + pi + gamma1
    A2 = gamma2 - gamma1
    A3 = -gamma2

    return np.block([
        [A1, A2, A3],
        [I,  Z,  Z ],
        [Z,  I,  Z ],
    ])


# Fit the same VECM specification as in HW1: rank 3, no dummies.
r = 3
k = y.shape[1]
dy = np.diff(y, axis=0)

Y0 = dy[2:]      # Δy_t
Y1 = y[2:-1]    # y_(t-1)
W = np.column_stack([
    np.ones(len(Y0)),
    dy[1:-1],    # Δy_(t-1)
    dy[:-2],     # Δy_(t-2)
])

# Remove the intercept and short-run regressors before estimating beta.
R0 = Y0 - W @ np.linalg.lstsq(W, Y0, rcond=None)[0]
R1 = Y1 - W @ np.linalg.lstsq(W, Y1, rcond=None)[0]

L0 = np.linalg.cholesky(R0.T @ R0)
L1 = np.linalg.cholesky(R1.T @ R1)
C = np.linalg.solve(L0, R0.T @ R1)
C = np.linalg.solve(L1, C.T).T
_, _, Vt = np.linalg.svd(C, full_matrices=False)
beta = np.linalg.solve(L1.T, Vt[:r].T)

# Regress Δy_t on the error-correction terms and short-run regressors.
X_vecm = np.column_stack([Y1 @ beta, W])
coef = np.linalg.lstsq(X_vecm, Y0, rcond=None)[0]
alpha = coef[:r].T
Pi = alpha @ beta.T
Gamma1 = coef[r + 1:r + 1 + k].T
Gamma2 = coef[r + 1 + k:r + 1 + 2*k].T

F_vecm = vecm_companion(Pi, Gamma1, Gamma2)
roots = np.linalg.eigvals(F_vecm)
roots = roots[np.argsort(-np.abs(roots))]
unit_roots = np.isclose(roots, 1, atol=1e-8, rtol=0)

print("Companion matrix shape:", F_vecm.shape)
print("Eigenvalues:", np.round(roots, 6))
print("Absolute values:", np.round(np.abs(roots), 6))
print("Number of unit roots:", unit_roots.sum())
print("Largest modulus among remaining roots:",
      np.max(np.abs(roots[~unit_roots])))

# %% HW2 Q4: Short- and long-run identification
from scipy.optimize import brentq

# Read the lag matrices from the fitted VAR, not from the VECM.
A_sum = sum(B[:, 1 + j*K : 1 + (j+1)*K] for j in range(P))
M = np.eye(K) - A_sum

# Long-run multiplier before rotating the last two shocks.
long_run_before = np.linalg.solve(M, S1)
g_mp = long_run_before[ER, MP]
g_er = long_run_before[ER, ER]

if np.hypot(g_mp, g_er) < 1e-12:
    raise ValueError("The long-run restriction does not identify a rotation.")

def neutrality_error(angle):
    return g_mp * np.cos(angle) + g_er * np.sin(angle)

# These endpoints are pi apart, so the function changes sign.
if np.isclose(g_er, 0.0, atol=1e-12, rtol=0):
    left, right = 0.0, np.pi
else:
    left, right = -np.pi / 2, np.pi / 2
angle = brentq(neutrality_error, left, right)

c, s = np.cos(angle), np.sin(angle)
Q = np.array([[c, -s],
              [s,  c]])

S_lr = S1.copy()
S_lr[:, [MP, ER]] = S1[:, [MP, ER]] @ Q

# Choose signs: a positive policy shock raises the interest rate;
# a positive exchange-rate shock raises log REER on impact.
if S_lr[IR, MP] < 0:
    S_lr[:, MP] *= -1
if S_lr[ER, ER] < 0:
    S_lr[:, ER] *= -1

Theta_long_run = np.linalg.solve(M, S_lr)

assert np.allclose(S_lr @ S_lr.T, Sigma)
assert np.allclose(S_lr[:3, [MP, ER]], 0.0)
assert np.isclose(Theta_long_run[ER, MP], 0.0, atol=1e-10)

print("Long-run effect of MP on log REER:", Theta_long_run[ER, MP])
print("Impact of MP on change in log REER:", S_lr[ER, MP])
print("Impact of ER shock on domestic rate:", S_lr[IR, ER])

# %% HW2 Q5: IRFs and FEVD under long-run identification

# Structural responses to one-standard-deviation shocks.
Theta_lr = Structural_IRF(Phi, S_lr)
assert np.allclose(Theta_lr[0], S_lr)

# The VAR contains Δlog(REER). Cumulate along the horizon axis
# to get the response of log(REER) to each of the five shocks.
Theta_lr_level = Theta_lr.copy()
Theta_lr_level[:, ER, :] = np.cumsum(Theta_lr[:, ER, :], axis=0)

# IRFs: rescale the MP shock to raise the Swedish rate by 1 pp on impact.
rate_impact = S_lr[IR, MP]
if rate_impact <= 1e-10:
    raise ValueError("The MP shock must raise the Swedish rate on impact.")

irf_mp_lr = Theta_lr_level[:, :, MP] / rate_impact
quarters = np.arange(len(irf_mp_lr))
assert np.isclose(irf_mp_lr[0, IR], 1.0)

# Bjørnland order: foreign rate, log GDP, inflation, Swedish rate, Δlog REER.
GDP = VAR_COLS.index("GDP_log")
INFL = VAR_COLS.index("Annual inflation rate")

# Rates are already in percentage points in the source data.
# Inflation is stored as a decimal; GDP and REER are in logs.
panels = [
    (IR,   1,   "Swedish interest rate",   "Percentage points"),
    (ER,   100, "Real exchange rate",     "Log points × 100"),
    (GDP,  100, "Real GDP",               "Log points × 100"),
    (INFL, 100, "Annual inflation",       "Percentage points"),
]

fig, axes = plt.subplots(2, 2, figsize=(11, 7))

for ax, (idx, scale, title, unit) in zip(axes.flat, panels):
    ax.plot(quarters, scale * irf_mp_lr[:, idx], color="tab:blue")
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set(title=title, xlabel="Quarters after shock", ylabel=unit)
    ax.grid(alpha=0.25)

fig.suptitle("Long-run identification: monetary policy shock (+1 pp on impact)")
fig.tight_layout()
plt.show()

# Key IRF results for the comparison with the paper.
reer_response = 100 * irf_mp_lr[:, ER]
peak_q = int(np.argmin(reer_response))
print(f"REER impact response: {reer_response[0]:.3f}% (approx.)")
print(f"Largest appreciation: {reer_response[peak_q]:.3f}% "
      f"(approx.) at quarter {peak_q}")

# FEVD: use unit-variance shocks, NOT the rescaled IRFs.
# Array index 0 corresponds to a one-quarter forecast horizon.
FEVD_lr = FEVD(Theta_lr_level)
assert np.allclose(FEVD_lr.sum(axis=2), 1.0)

rows_lr = []
for horizon in [1, 4, 8, 20, 40]:
    h = horizon - 1
    rows_lr.append({
        "Horizon": horizon,
        "MP -> rate (%)": 100 * FEVD_lr[h, IR, MP],
        "ER -> rate (%)": 100 * FEVD_lr[h, IR, ER],
        "MP -> REER (%)": 100 * FEVD_lr[h, ER, MP],
        "ER -> REER (%)": 100 * FEVD_lr[h, ER, ER],
    })

FEVD_table_lr = pd.DataFrame(rows_lr)
print("\nFEVD: long-run identification")
print(FEVD_table_lr.round(3).to_string(index=False))


# %% HW2 Q6: Recursive residual bootstrap and delta-method IRFs
from scipy.optimize import brentq

N_BOOT = 500  # Change to 500 after testing.
rng_q6 = np.random.default_rng(2026)
models_q6 = ("Cholesky i-exc", "Cholesky exc-i", "Long run")
names_q6 = ("Foreign rate", "Real GDP", "Annual inflation",
            "Swedish rate", "Real exchange rate")
scale_q6 = np.array([1., 100., 100., 1., 100.])
lag_slice_q6 = slice(1, 1 + P*K)


def impact_q6(b, sigma, model):
    if model == "Cholesky exc-i":
        S = Identify_Cholesky(sigma, [0, 1, 2, ER, MP])
        restriction = S[ER, MP]
    else:
        S = Identify_Cholesky(sigma).copy()
        if model == "Long run":
            A_sum = sum(b[:, 1+j*K:1+(j+1)*K] for j in range(P))
            M = np.eye(K) - A_sum
            g = np.linalg.solve(M, S)[ER, [MP, ER]]
            size = np.linalg.norm(g)
            if size < 1e-12:
                raise ValueError("The long-run rotation is not identified.")
            g = g / size

            def zero(angle):
                return g @ np.array([np.cos(angle), np.sin(angle)])

            # Bracket one of the roots of the long-run restriction.
            centre = np.arctan2(-g[0], g[1])
            angle = brentq(zero, centre - 0.1, centre + 0.1)
            c, s = np.cos(angle), np.sin(angle)
            S[:, [MP, ER]] = S[:, [MP, ER]] @ np.array([[c, -s], [s, c]])
            restriction = np.linalg.solve(M, S)[ER, MP]
        else:
            restriction = S[IR, ER]

    if S[IR, MP] < 0:
        S[:, MP] *= -1
    if S[ER, ER] < 0:
        S[:, ER] *= -1

    if (not np.isclose(restriction, 0.0, atol=1e-9)
            or not np.allclose(S[:3, [MP, ER]], 0.0)
            or not np.allclose(S @ S.T, sigma, atol=1e-10)
            or S[IR, MP] <= 1e-8 * np.sqrt(sigma[IR, IR])):
        raise ValueError(f"Invalid identification: {model}")
    return S


def irf_fevd_q6(phi, S):
    C = (phi @ S).copy()
    C[:, ER, :] = np.cumsum(C[:, ER, :], axis=0)

    # Rescale IRFs to a +1 pp impact on the Swedish rate.
    irf = C[:, :, MP] / S[IR, MP] * scale_q6

    # FEVD uses unscaled responses. Row 0 is forecast horizon 1.
    cumulative_sq = np.cumsum(C[:H] ** 2, axis=0)
    fevd = cumulative_sq / cumulative_sq.sum(axis=2, keepdims=True)
    return irf, fevd


# Point estimates for the three models.
phi_q6 = MA_representation(comp_M(B, K, P), K, H)
point_q6 = {
    m: irf_fevd_q6(phi_q6, impact_q6(B, Sigma, m))
    for m in models_q6
}

# Recursive residual bootstrap: sample whole K-dimensional residuals.
U_centered_q6 = U - U.mean(axis=1, keepdims=True)
n_q6 = U.shape[1]

boot_irf_q6 = {m: [] for m in models_q6}
boot_fevd_q6 = {m: [] for m in models_q6}
bad_ident_q6 = {m: 0 for m in models_q6}
unstable_q6 = bad_fit_q6 = 0

for _ in range(N_BOOT):
    # U has shape (K, n), so sample its columns.
    errors = U_centered_q6[:, rng_q6.integers(n_q6, size=n_q6)]
    y_star = y.copy()  # Keep the first P observed quarters.

    for t in range(P, len(y_star)):
        x_star = np.r_[1., y_star[t-np.arange(1, P+1)].ravel(), exog[t]]
        y_star[t] = B @ x_star + errors[:, t-P]

    try:
        B_star, _, Sigma_star, _, _ = VAR_OLS(y_star, P, exog)
        F_star = comp_M(B_star, K, P)
        radius = np.max(np.abs(np.linalg.eigvals(F_star)))
    except (ValueError, np.linalg.LinAlgError, FloatingPointError):
        bad_fit_q6 += 1
        continue

    if not np.isfinite(radius) or radius >= 1.0:
        unstable_q6 += 1
        continue

    phi_star = MA_representation(F_star, K, H)
    for m in models_q6:
        try:
            S_star = impact_q6(B_star, Sigma_star, m)
            irf_star, fevd_star = irf_fevd_q6(phi_star, S_star)
        except (ValueError, np.linalg.LinAlgError, FloatingPointError):
            bad_ident_q6[m] += 1
            continue
        boot_irf_q6[m].append(irf_star)
        boot_fevd_q6[m].append(fevd_star)

print(f"Bootstrap attempts: {N_BOOT}")
print(f"Discarded before identification: {unstable_q6} unstable, "
      f"{bad_fit_q6} failed fits")
for m in models_q6:
    print(f"{m}: {len(boot_irf_q6[m])} accepted, "
          f"{bad_ident_q6[m]} failed identifications")

# Delta method: parameters are the VAR lag coefficients plus vech(Sigma).
# Gaussian-iid plug-in covariance. X from VAR_OLS has regressors in rows.
i_low, j_low = np.tril_indices(K)
lag_params = B[:, lag_slice_q6].ravel()
n_a = len(lag_params)
params_q6 = np.r_[lag_params, Sigma[i_low, j_low]]

XX = X @ X.T
XX_inv = np.linalg.solve(XX, np.eye(XX.shape[0]))
V_A = np.kron(Sigma, XX_inv[lag_slice_q6, lag_slice_q6])
V_S = (
    Sigma[i_low[:, None], i_low] * Sigma[j_low[:, None], j_low]
    + Sigma[i_low[:, None], j_low] * Sigma[j_low[:, None], i_low]
) / n_q6


def moments_q6(params, model):
    b = B.copy()
    b[:, lag_slice_q6] = params[:n_a].reshape(K, P*K)
    sigma = np.zeros_like(Sigma)
    sigma[i_low, j_low] = params[n_a:]
    sigma[j_low, i_low] = params[n_a:]
    phi = MA_representation(comp_M(b, K, P), K, H)
    irf, fevd = irf_fevd_q6(phi, impact_q6(b, sigma, model))
    return np.r_[irf.ravel(), fevd.ravel()]


def delta_se_q6(model):
    # Central finite differences of the full response, including identification.
    columns = []
    for j, value in enumerate(params_q6):
        step = 1e-5 * max(abs(value), 0.001)
        plus, minus = params_q6.copy(), params_q6.copy()
        plus[j] += step
        minus[j] -= step
        columns.append((moments_q6(plus, model)
                        - moments_q6(minus, model)) / (2 * step))

    G = np.column_stack(columns)
    G_A, G_S = G[:, :n_a], G[:, n_a:]
    variance = (np.sum((G_A @ V_A) * G_A, axis=1)
                + np.sum((G_S @ V_S) * G_S, axis=1))
    se = np.sqrt(np.maximum(variance, 0.0))
    n_irf = (H + 1) * K
    return se[:n_irf].reshape(H+1, K), se[n_irf:].reshape(H, K, K)


# 90% pointwise IRF bands. Keep FEVD SEs and draws for Q7–8.
z90 = 1.6448536269514722
delta_fevd_se_q6 = {}
h_q6 = np.arange(H+1)

for m in models_q6:
    if len(boot_irf_q6[m]) < 2:
        raise ValueError(f"Too few valid draws for {m}.")
    boot_irf_q6[m] = np.stack(boot_irf_q6[m])
    boot_fevd_q6[m] = np.stack(boot_fevd_q6[m])

    point_irf, _ = point_q6[m]
    boot_lo, boot_hi = np.quantile(boot_irf_q6[m], [0.05, 0.95], axis=0)
    delta_irf_se = boot_irf_q6[m].std(axis=0, ddof=1)
    delta_fevd_se_q6[m] = boot_fevd_q6[m].std(axis=0, ddof=1)
    delta_lo = point_irf - z90 * delta_irf_se
    delta_hi = point_irf + z90 * delta_irf_se

    fig, axes = plt.subplots(2, 3, figsize=(14, 7), layout="constrained")
    for pos, i in enumerate([IR, ER, 1, 2, 0]):
        ax = axes.flat[pos]
        ax.axhline(0, color="grey", linewidth=0.8)
        ax.plot(h_q6, point_irf[:, i], color="black", label="Point estimate")
        ax.fill_between(h_q6, boot_lo[:, i], boot_hi[:, i],
                        alpha=0.25, label="Bootstrap 90%")
        ax.plot(h_q6, delta_lo[:, i], "--", color="tab:orange",
                label="Delta 90%")
        ax.plot(h_q6, delta_hi[:, i], "--", color="tab:orange")
        ax.set(title=names_q6[i], xlabel="Quarters after shock",
               ylabel="pp" if i in (0, 2, IR) else "Log points × 100")
    axes.flat[5].set_visible(False)
    axes.flat[0].legend(fontsize=8)
    fig.suptitle(f"{m}: monetary policy shock (+1 pp on impact)")
    plt.show()


m = "Long run"
point = point_q6[m][0][0, ER]
boot_ci = np.quantile(boot_irf_q6[m][:, 0, ER], [0.05, 0.95])
delta_se = boot_irf_q6[m][:, 0, ER].std(ddof=1)
delta_ci = point + np.array([-1, 1]) * z90 * delta_se

print("Point estimate:", point)
print("Bootstrap 90%:", boot_ci)
print("Delta 90%:", delta_ci)

m = "Long run"
draws = 100 * boot_fevd_q6[m][:, 0, ER, MP]

print("Point estimate (%):", 100 * point_q6[m][1][0, ER, MP])
print("Bootstrap SE (pp):", draws.std(ddof=1))
print("Efron 90% interval (%):", np.quantile(draws, [0.05, 0.95]))

# %% HW2 Q7: Efron percentile intervals for FEVD
rows_q7 = []
for m in models_q6:
    for horizon in [1, 4, 8, 20, 40]:
        h = horizon - 1
        for i, j, label in [
            (IR, MP, "MP -> rate"),
            (IR, ER, "ER -> rate"),
            (ER, MP, "MP -> REER"),
            (ER, ER, "ER -> REER"),
        ]:
            draws = 100 * boot_fevd_q6[m][:, h, i, j]
            lo, hi = np.quantile(draws, [0.05, 0.95])
            rows_q7.append({
                "Model": m,
                "Horizon": horizon,
                "Contribution": label,
                "Point (%)": 100 * point_q6[m][1][h, i, j],
                "Bootstrap SE (pp)": draws.std(ddof=1),
                "Lower 90% (%)": lo,
                "Upper 90% (%)": hi,
            })

q7_table = pd.DataFrame(rows_q7)
print(q7_table.round(3).to_string(index=False))

# %% HW2 Q8: Delta-method confidence intervals for the FEVD

pairs_q8 = {
    "MP -> rate": (IR, MP),
    "ER -> rate": (IR, ER),
    "MP -> REER": (ER, MP),
    "ER -> REER": (ER, ER),
}

q8_table = q7_table.rename(columns={
    "Lower 90% (%)": "Efron lower (%)",
    "Upper 90% (%)": "Efron upper (%)",
}).copy()

delta_se_pp = []
for _, row in q8_table.iterrows():
    i, j = pairs_q8[row["Contribution"]]
    h = int(row["Horizon"]) - 1
    # Convert the SE from fraction units to percentage points.
    delta_se_pp.append(100 * delta_fevd_se_q6[row["Model"]][h, i, j])

q8_table["Delta SE (pp)"] = delta_se_pp
q8_table["Delta lower (%)"] = (
    q8_table["Point (%)"] - z90 * q8_table["Delta SE (pp)"]
)
q8_table["Delta upper (%)"] = (
    q8_table["Point (%)"] + z90 * q8_table["Delta SE (pp)"]
)

# Keep the full table, but print the cross-effects for horizons 1, 4 and 8.
show_q8 = (
    q8_table["Horizon"].isin([1, 4, 8])
    & q8_table["Contribution"].isin(["MP -> REER", "ER -> rate"])
)
print(q8_table.loc[show_q8].round(3).to_string(index=False))