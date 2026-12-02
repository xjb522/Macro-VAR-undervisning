"""Homework 2: .

Own implementations: VAR OLS, information criteria, BG/ES tests,
companion matrix and stability. Course routines: march, multnorm,
jcitestexog (not submitted as own functions).

Requires VARSWE.xls and the course-provided s_master.py in the project.
"""

# %% 0. Imports and settings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import chi2, f, jarque_bera
from statsmodels.stats.diagnostic import acorr_ljungbox, het_arch
from s_master import march, multnorm, jcitestexog, johcontest

from Afkevering_rettet import VAR_OLS, comp_M

DATA_PATH = Path("Assignment 1/VARSWE.xls")
P_MAX = 6                # Maximum lag order for model selection
P = 3                    # VAR lag order investigated in questions 4-7
H_MAX = 4                # Autocorrelation test horizons
ARCH_LAGS = 2
JOHANSEN_MODEL = 3       # Course function's H1 ("ci") specification

VAR_COLS = [
    "Annual inflation rate",
    "Domestic interest rate",
    "Foreign interest rate",
    "GDP_log",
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


# %% Next assigment 