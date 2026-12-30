"""
Supplementary Information experiment: robustness of the SIS phase transition
to the choice of weight distribution.

Four weight families are considered, each parameterised so that the mean weight
mu_w can be varied continuously in (0, 1):

    1. Beta(a, b)            -- bounded on [0, 1], original choice
    2. Gamma(k, theta)        -- heavy right tail, contact-duration-like
    3. Lognormal(mu_LN, s)    -- heavy right tail, fMRI/coupling-like
    4. Clipped Normal         -- Normal draw clipped to [0, 1]

For every family we (i) reproduce the SIS phase transition at mu_w = 2/7 (the
Beta(2,5) mean used in the main text), and (ii) scan mu_w over a grid to obtain
a phase diagram (mu_w, beta) -> rho* for the full SMHG.

Network: synthetic SMHG with N = 200 nodes, L = 2 layers, 100 hyperedges/layer,
average size 5.0.

Output: si_distribution_data.json
"""

import os, sys, json, math
import numpy as np
import scipy.sparse as sp

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(SCRIPT_DIR))
DATA_DIR = SCRIPT_DIR
os.makedirs(DATA_DIR, exist_ok=True)

from core.smhg_model import SMHG
from core.exp_dynamics import (
    build_incidence,
    build_adjacency,
    sis_pairwise,
    find_threshold,
)


# ====================================================================
#  Weight samplers with nominal pre-clipping mean mu_w (clipped to
#  [0, 1] so that probabilities beta * X stay in [0, 1])
# ====================================================================

def sample_beta(rng, mu_w, M, kappa=7.0):
    """Beta(a, b) with a + b = kappa.  mean = a / (a + b) = mu_w."""
    a = max(1e-3, mu_w * kappa)
    b = max(1e-3, (1.0 - mu_w) * kappa)
    return rng.beta(a, b, size=M)


def sample_gamma(rng, mu_w, M, k=2.0):
    """Gamma(k, theta) with theta = mu_w / k, then clipped to [0, 1]."""
    theta = mu_w / k
    x = rng.gamma(k, theta, size=M)
    return np.clip(x, 0.0, 1.0)


def sample_lognormal(rng, mu_w, M, s=0.6):
    """Lognormal with shape s, location chosen so that the mean (before
    clipping) equals mu_w; clipped to [0, 1]."""
    mu_LN = math.log(max(mu_w, 1e-6)) - 0.5 * s * s
    x = rng.lognormal(mu_LN, s, size=M)
    return np.clip(x, 0.0, 1.0)


def sample_truncnorm(rng, mu_w, M, sigma=0.15):
    """Normal with location mu_w clipped to [0, 1]."""
    x = rng.normal(mu_w, sigma, size=M)
    return np.clip(x, 0.0, 1.0)


WEIGHT_SAMPLERS = {
    'Beta':       sample_beta,
    'Gamma':      sample_gamma,
    'Lognormal':  sample_lognormal,
    'TruncNormal': sample_truncnorm,
}


# ====================================================================
#  SIS hypergraph simulator with arbitrary annealed weight distribution
# ====================================================================

def sis_hg_dist(B, sizes, n, beta, gamma, T,
                weight_fn, mu_w,
                theta=0.25, n_init=10, seed=0):
    rng = np.random.RandomState(seed)
    M = B.shape[1]

    state = np.zeros(n)
    deg = np.array(B.sum(1)).ravel()
    active = np.where(deg > 0)[0]
    seeds = rng.choice(active, min(n_init, len(active)), replace=False)
    state[seeds] = 1.0
    prev = [state.sum() / n]
    for _ in range(T):
        w = weight_fn(rng, mu_w, M)
        rec = (rng.random(n) < gamma) & (state == 1)
        ns = state.copy()
        ns[rec] = 0
        frac = np.array(B.T.dot(state)).ravel() / sizes
        active_e = (frac >= theta).astype(np.float64)
        pressure = np.array(B.dot(active_e * w)).ravel()
        p_inf = np.clip(1.0 - (1.0 - beta) ** pressure, 0, 1)
        ns[(ns == 0) & (rng.random(n) < p_inf)] = 1
        state = ns
        prev.append(state.sum() / n)
    return np.asarray(prev)


# ====================================================================
#  Network and parameters
# ====================================================================
N = 200
L = 2
E_PER = 100
S_AVG = 5.0
GAMMA = 0.3
THETA = 0.25
T = 150
N_INIT = 8
N_RUNS = 5

print("Building synthetic SMHG ...")
smhg = SMHG(n_nodes=N, n_layers=L, hyperedges_per_layer=E_PER,
            avg_size=S_AVG, weight_dist='beta', weight_params=(2, 5),
            seed=99)
B_full,   sz_full   = build_incidence(smhg.hyperedges, N)
B_single, sz_single = build_incidence({0: smhg.hyperedges[0]}, N)
A_pw = build_adjacency(smhg.hyperedges, N)

E_0     = len(smhg.hyperedges[0])
E_total = sum(len(v) for v in smhg.hyperedges.values())
W_ML    = E_0 / max(E_total, 1)
print(f"  Budget conservation: E_0={E_0}, E_total={E_total}, W_ML={W_ML:.4f}")

# ------------------------------------------------------------------
# (1) Per-distribution phase diagram at fixed mu_w = 2/7
# ------------------------------------------------------------------
betas = np.linspace(0.005, 0.5, 22)
mu_ref = 2.0 / 7.0   # Beta(2,5) mean

per_dist_results = {}
print("\n[1/2] Phase transition at mu_w = 2/7 for every distribution.")
# PW, SL, ML are weight-independent; compute once
nb = len(betas)
prev_pw = np.zeros(nb)
prev_sl = np.zeros(nb)
prev_ml = np.zeros(nb)
for bi, b in enumerate(betas):
    buf_pw, buf_sl, buf_ml = [], [], []
    for r in range(N_RUNS):
        s = r * 1000 + bi
        buf_pw.append(sis_pairwise(A_pw, N, b, GAMMA, T, N_INIT, s)[-30:].mean())
        buf_sl.append(sis_hg_dist(B_single, sz_single, N, b, GAMMA, T,
                                  lambda rng, mu, M: np.ones(M), 1.0,
                                  THETA, N_INIT, s)[-30:].mean())
        buf_ml.append(sis_hg_dist(B_full, sz_full, N, b, GAMMA, T,
                                  lambda rng, mu, M: np.full(M, W_ML), W_ML,
                                  THETA, N_INIT, s)[-30:].mean())
    prev_pw[bi] = np.mean(buf_pw)
    prev_sl[bi] = np.mean(buf_sl)
    prev_ml[bi] = np.mean(buf_ml)
print("  PW/SL/ML curves computed.")

for name, sampler in WEIGHT_SAMPLERS.items():
    print(f"  -> SMHG curve for {name} ...")
    prev_mu  = np.zeros(nb)
    prev_lo  = np.zeros(nb)
    prev_hi  = np.zeros(nb)
    for bi, b in enumerate(betas):
        buf = []
        for r in range(N_RUNS):
            s = r * 1000 + bi
            buf.append(sis_hg_dist(B_full, sz_full, N, b, GAMMA, T,
                                   sampler, mu_ref,
                                   THETA, N_INIT, s)[-30:].mean())
        prev_mu[bi] = np.mean(buf)
        prev_lo[bi] = np.percentile(buf, 10)
        prev_hi[bi] = np.percentile(buf, 90)

    thr = {
        'PW': float(find_threshold(betas, prev_pw)),
        'SL': float(find_threshold(betas, prev_sl)),
        'ML': float(find_threshold(betas, prev_ml)),
        'SM': float(find_threshold(betas, prev_mu)),
    }
    per_dist_results[name] = {
        'betas':   [float(x) for x in betas],
        'prev_pw': [float(x) for x in prev_pw],
        'prev_sl': [float(x) for x in prev_sl],
        'prev_ml': [float(x) for x in prev_ml],
        'prev_sm': [float(x) for x in prev_mu],
        'prev_sm_lo': [float(x) for x in prev_lo],
        'prev_sm_hi': [float(x) for x in prev_hi],
        'thr': thr,
    }
    print(f"     thr  PW={thr['PW']:.3f}  SL={thr['SL']:.3f}  "
          f"ML={thr['ML']:.3f}  SM={thr['SM']:.3f}")

# ------------------------------------------------------------------
# (2) Phase diagram in (mu_w, beta) plane for every distribution
# ------------------------------------------------------------------
print("\n[2/2] Two-parameter phase diagram (mu_w, beta) for every "
      "distribution.")
mu_grid   = np.linspace(0.10, 0.80, 8)
beta_grid = np.linspace(0.01, 0.45, 12)
N_RUNS_PD = 3

phase_diagrams = {}
for name, sampler in WEIGHT_SAMPLERS.items():
    print(f"  Distribution = {name}")
    rho = np.zeros((len(mu_grid), len(beta_grid)))
    for mi, mu in enumerate(mu_grid):
        for bi, b in enumerate(beta_grid):
            buf = []
            for r in range(N_RUNS_PD):
                s = r * 1000 + mi * 10 + bi
                buf.append(sis_hg_dist(B_full, sz_full, N, b, GAMMA, T,
                                       sampler, mu, THETA, N_INIT, s
                                       )[-30:].mean())
            rho[mi, bi] = np.mean(buf)
        print(f"    mu_w={mu:.2f}  rho range {rho[mi].min():.3f}..{rho[mi].max():.3f}")
    phase_diagrams[name] = {
        'mu_grid':   [float(x) for x in mu_grid],
        'beta_grid': [float(x) for x in beta_grid],
        'rho':       rho.tolist(),
    }

# ------------------------------------------------------------------
# Save
# ------------------------------------------------------------------
out = {
    'N': N, 'L': L, 'E_per_layer': E_PER, 'avg_size': S_AVG,
    'gamma': GAMMA, 'theta': THETA, 'T': T,
    'mu_ref': mu_ref,
    'per_distribution': per_dist_results,
    'phase_diagrams': phase_diagrams,
}
out_path = os.path.join(DATA_DIR, 'si_distribution_data.json')
with open(out_path, 'w', encoding='utf-8') as f:
    json.dump(out, f)
print(f"\n[exp_si_distributions] Done -> {out_path}")
