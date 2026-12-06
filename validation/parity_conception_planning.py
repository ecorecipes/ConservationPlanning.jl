"""Independent Python / SciPy MILP reference values for conception-pluralistic
systematic reserve design (`ConceptionReserveAudit` & `biodiversity_planning_suite`)
in ConservationPlanning.jl.

Run from the package root:
    /path/to/python validation/parity_conception_planning.py

Writes `test/fixtures/validation/conception_planning_parity.json`, which
`test/test_conception_planning.jl` reads with zero Python runtime dependency.

Every formulation below is written directly from the published mathematical
equations using `scipy.optimize.milp` (HiGHS backend, `mip_rel_gap = 0.0`), sharing
zero code with `ConservationPlanning.jl` or `BiodiversityMetrics.jl`:

1. Six-conception budget-constrained biodiversity planning suite (Newman & Peres-Neto
   2026): `:richness_q0`, `:shannon_q1`, `:simpson_q2`, `:dark_inclusive` (Beals 1984
   smoothing), `:functional_fdis` (Laliberte & Legendre 2010), and `:phylogenetic_pd`
   (Faith 1992; Rodrigues & Gaston 2002 exact branch-length coverage).
2. Three-conception target-based `MinSetObjective` reserve audit comparing equal-weight
   species targets, endemic-weighted targets, and Polasky (2000) / Camm (2002)
   log-linearised probabilistic persistence targets.
"""

import json
import math
import platform
from pathlib import Path

import numpy as np
import scipy
from scipy.optimize import Bounds, LinearConstraint, milp

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "test" / "fixtures" / "validation" / "conception_planning_parity.json"


def beals_dark_prob(comm: np.ndarray) -> np.ndarray:
    """Exact Beals (1984) smoothing dark-diversity matrix (include_self = False)."""
    N, S = comm.shape
    P = comm > 0.0
    n_occ = P.sum(axis=0)
    cooc = (P.T.astype(int) @ P.astype(int)).astype(float)
    cond = np.zeros((S, S), dtype=float)
    for k in range(S):
        if n_occ[k] > 0:
            cond[:, k] = cooc[:, k] / float(n_occ[k])

    site_pool = np.zeros((N, S), dtype=float)
    for i in range(N):
        si = int(P[i].sum())
        if si == 0:
            continue
        for j in range(S):
            skip_self = bool(P[i, j])
            denom = si - 1 if skip_self else si
            if denom <= 0:
                site_pool[i, j] = 0.0
            else:
                acc = 0.0
                for k in range(S):
                    if P[i, k] and k != j:
                        acc += cond[j, k]
                site_pool[i, j] = min(1.0, max(0.0, acc / float(denom)))

    dark_prob = np.where(P, 0.0, site_pool)
    return dark_prob


def functional_dispersion(comm: np.ndarray, traits: np.ndarray) -> np.ndarray:
    """Exact Laliberte & Legendre (2010) FDis on z-standardised traits (ddof=1)."""
    T = traits.astype(float).copy()
    for c in range(T.shape[1]):
        mu = T[:, c].mean()
        sd = T[:, c].std(ddof=1)
        T[:, c] = (T[:, c] - mu) / sd

    N, _ = comm.shape
    fdis = np.zeros(N, dtype=float)
    for i in range(N):
        row = comm[i]
        pres = np.where(row > 0.0)[0]
        if len(pres) == 0:
            fdis[i] = 0.0
            continue
        p = row[pres] / row[pres].sum()
        X = T[pres, :]
        centroid = p @ X
        dists = np.linalg.norm(X - centroid, axis=1)
        fdis[i] = float(np.dot(p, dists))
    return fdis


def solve_max_coverage_capped(
    costs: np.ndarray,
    R: np.ndarray,
    weights: np.ndarray,
    targets: np.ndarray,
    budget: float,
    forbid_x: np.ndarray | None = None,
):
    """Solve max sum_j w_j y_j s.t. 0 <= y_j <= T_j, y_j <= sum_i R_{ij} x_i, c'x <= B."""
    N, M = R.shape
    nvar = N + M
    c_obj = np.zeros(nvar)
    c_obj[N:] = -weights  # minimize -sum w_j y_j

    integrality = np.zeros(nvar, dtype=int)
    integrality[:N] = 1

    lb_v = np.zeros(nvar)
    ub_v = np.concatenate([np.ones(N), targets])

    rows = []
    lb_c = []
    ub_c = []

    # Budget constraint: sum_i c_i x_i <= budget
    rb = np.zeros(nvar)
    rb[:N] = costs
    rows.append(rb)
    lb_c.append(-np.inf)
    ub_c.append(budget)

    # Coverage constraints: y_j - sum_i R_{ij} x_i <= 0
    for j in range(M):
        r = np.zeros(nvar)
        r[:N] = -R[:, j]
        r[N + j] = 1.0
        rows.append(r)
        lb_c.append(-np.inf)
        ub_c.append(0.0)

    # Optional no-good cut to verify strict uniqueness of optimal x
    if forbid_x is not None:
        rg = np.zeros(nvar)
        ones_cnt = 0.0
        for i in range(N):
            if forbid_x[i] > 0.5:
                rg[i] = 1.0
                ones_cnt += 1.0
            else:
                rg[i] = -1.0
        rows.append(rg)
        lb_c.append(-np.inf)
        ub_c.append(ones_cnt - 1.0)

    res = milp(
        c=c_obj,
        integrality=integrality,
        bounds=Bounds(lb_v, ub_v),
        constraints=LinearConstraint(np.vstack(rows), lb_c, ub_c),
        options={"mip_rel_gap": 0.0},
    )
    if not res.success:
        return None
    x = np.round(res.x[:N]).astype(float)
    return {
        "objective": float(-res.fun),
        "cost": float(np.dot(costs, x)),
        "selected": x,
    }


def solve_max_coverage_uncapped(
    costs: np.ndarray,
    R: np.ndarray,
    weights: np.ndarray,
    budget: float,
    forbid_x: np.ndarray | None = None,
):
    """Solve max sum_i (sum_j w_j R_{ij}) x_i s.t. c'x <= B, x in {0, 1}^N."""
    N, _ = R.shape
    site_val = R @ weights
    c_obj = -site_val

    rows = [costs.copy()]
    lb_c = [-np.inf]
    ub_c = [budget]

    if forbid_x is not None:
        rg = np.where(forbid_x > 0.5, 1.0, -1.0)
        rows.append(rg)
        lb_c.append(-np.inf)
        ub_c.append(float(np.sum(forbid_x > 0.5)) - 1.0)

    res = milp(
        c=c_obj,
        integrality=np.ones(N, dtype=int),
        bounds=Bounds(np.zeros(N), np.ones(N)),
        constraints=LinearConstraint(np.vstack(rows), lb_c, ub_c),
        options={"mip_rel_gap": 0.0},
    )
    if not res.success:
        return None
    x = np.round(res.x).astype(float)
    return {
        "objective": float(-res.fun),
        "cost": float(np.dot(costs, x)),
        "selected": x,
    }


def solve_min_set(
    costs: np.ndarray,
    R: np.ndarray,
    targets: np.ndarray,
    probabilistic: bool = False,
    forbid_x: np.ndarray | None = None,
):
    """Solve min c'x s.t. target constraints (linear or exact log-linearised)."""
    N, M = R.shape
    if probabilistic:
        A = np.zeros((M, N))
        L = np.zeros(M)
        for j in range(M):
            tj = targets[j]
            lj = -math.log1p(-tj)
            L[j] = lj
            for i in range(N):
                p = R[i, j]
                if p >= 1.0 - 1e-15:
                    A[j, i] = lj
                elif p > 0.0:
                    A[j, i] = -math.log1p(-p)
    else:
        A = R.T.copy()
        L = targets.copy()

    rows = [A[j] for j in range(M)]
    lb_c = [float(L[j]) for j in range(M)]
    ub_c = [np.inf] * M

    if forbid_x is not None:
        rg = np.where(forbid_x > 0.5, 1.0, -1.0)
        rows.append(rg)
        lb_c.append(-np.inf)
        ub_c.append(float(np.sum(forbid_x > 0.5)) - 1.0)

    res = milp(
        c=costs,
        integrality=np.ones(N, dtype=int),
        bounds=Bounds(np.zeros(N), np.ones(N)),
        constraints=LinearConstraint(np.vstack(rows), lb_c, ub_c),
        options={"mip_rel_gap": 0.0},
    )
    if not res.success:
        return None
    x = np.round(res.x).astype(float)
    return {
        "objective": float(res.fun),
        "cost": float(np.dot(costs, x)),
        "selected": x,
    }


def compute_audit_matrices(sel_list: list[np.ndarray], eval_fn, own_scores: list[float], is_minset: bool):
    K = len(sel_list)
    N = len(sel_list[0])
    sel_mat = np.array([[bool(s[u] > 0.5) for u in range(N)] for s in sel_list], dtype=bool)
    sel_freq = sel_mat.mean(axis=0).tolist()
    consensus = [u + 1 for u in range(N) if int(sel_mat[:, u].sum()) == K]
    never_sel = [u + 1 for u in range(N) if int(sel_mat[:, u].sum()) == 0]
    contested = [u + 1 for u in range(N) if 0 < int(sel_mat[:, u].sum()) < K]

    jac = np.ones((K, K), dtype=float)
    for i in range(K):
        for j in range(i + 1, K):
            inter = int(np.sum(sel_mat[i] & sel_mat[j]))
            uni = int(np.sum(sel_mat[i] | sel_mat[j]))
            v = 1.0 if uni == 0 else float(inter) / float(uni)
            jac[i, j] = v
            jac[j, i] = v

    ach = np.ones((K, K), dtype=float)
    sf = np.zeros((K, K), dtype=float)
    for j in range(K):
        for i in range(K):
            if i == j:
                ach[i, j] = 1.0
                sf[i, j] = 0.0
            else:
                val = eval_fn(i, j)
                ratio = val if is_minset else (val / own_scores[j] if own_scores[j] > 0.0 else 1.0)
                if 1.0 < ratio < 1.0 + 1e-12:
                    ratio = 1.0
                if -1e-12 < ratio < 0.0:
                    ratio = 0.0
                ach[i, j] = ratio
                sf[i, j] = max(0.0, 1.0 - ratio)

    return {
        "selection_matrix": sel_mat.tolist(),
        "selection_frequency": sel_freq,
        "consensus_units_1based": consensus,
        "never_selected_units_1based": never_sel,
        "contested_units_1based": contested,
        "pairwise_jaccard": jac.tolist(),
        "cross_conception_achievement": ach.tolist(),
        "cross_conception_shortfall": sf.tolist(),
    }


def main():
    # ==========================================================================
    # Benchmark 1: 6-conception budget-constrained biodiversity planning suite
    # ==========================================================================
    # 10 planning units x 10 species, budget = 16.3 so every conception has a
    # strictly unique global MILP optimum with non-trivial consensus, contested,
    # and excluded site partitions and asymmetric cross-conception shortfalls.
    unit_names = [f"site_{i}" for i in range(1, 11)]
    species_names = [f"sp_{j}" for j in range(1, 11)]
    costs = np.array([2.1, 6.9, 6.7, 6.6, 7.7, 6.8, 6.9, 6.1, 8.4, 14.5], dtype=float)
    budget = 16.5

    comm = np.array(
        [
            # sp1  sp2  sp3  sp4  sp5  sp6  sp7  sp8  sp9  sp10
            [64.0, 0.0, 0.0, 0.0, 18.0, 0.0, 18.0, 0.0, 0.0, 0.0],   # site_1: cheap consensus anchor
            [0.0, 80.0, 3.0, 3.0, 0.0, 3.0, 0.0, 0.0, 2.0, 0.0],     # site_2: 5 complementary spp
            [25.0, 25.0, 25.0, 25.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],  # site_3: even young clade (Shannon)
            [0.0, 0.0, 0.0, 0.0, 45.0, 30.0, 25.0, 0.0, 0.0, 0.0],   # site_4: functionally dispersed (FDis)
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 48.0, 52.0, 0.0, 0.0],    # site_5: deep-branching relicts (PD)
            [97.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],     # site_6: extreme sp1 monoculture (Simpson)
            [0.0, 0.0, 96.0, 2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],     # site_7: extreme sp3 monoculture (Simpson)
            [0.0, 0.0, 0.0, 0.0, 20.0, 20.0, 0.0, 0.0, 0.0, 20.0],   # site_8: carries sp10 + dark-pool links
            [0.0, 0.0, 20.0, 20.0, 0.0, 20.0, 0.0, 20.0, 0.0, 20.0], # site_9: 5-spp even assemblage (Shannon/dark!)
            [12.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],     # site_10: expensive low-value (excluded)
        ],
        dtype=float,
    )

    traits = np.array(
        [
            [0.0, 0.1],    # sp_1 (clustered young clade)
            [0.2, -0.1],   # sp_2
            [-0.1, 0.2],   # sp_3
            [0.1, 0.0],    # sp_4
            [3.2, -2.5],   # sp_5 (functionally distinct)
            [-3.0, 2.8],   # sp_6
            [4.5, 4.2],    # sp_7 (extreme trait corner)
            [-4.2, -4.0],  # sp_8 (opposite extreme corner)
            [0.3, -0.2],   # sp_9 (clustered with sp1..sp4)
            [-0.2, 0.3],   # sp_10 (clustered with sp1..sp4)
        ],
        dtype=float,
    )

    # Newick tree matching sp_1..sp_10:
    newick = (
        "((((sp_1:0.4,sp_2:0.4):0.5,(sp_3:0.4,(sp_4:0.3,(sp_9:0.2,sp_10:0.2):0.1):0.2):0.4):1.0,"
        "(sp_5:2.0,sp_6:2.0):1.5):2.0,(sp_7:6.5,sp_8:6.0):3.5);"
    )
    # Non-root branches (descendant 0-based species indices, branch length):
    branches = [
        ([0, 1, 2, 3, 4, 5, 8, 9], 2.0),  # clade 1-6,9,10 stem
        ([0, 1, 2, 3, 8, 9], 1.0),        # clade 1-4,9,10 stem
        ([0, 1], 0.5),                    # clade 1-2 stem
        ([0], 0.4),                       # sp_1
        ([1], 0.4),                       # sp_2
        ([2, 3, 8, 9], 0.4),              # clade 3,4,9,10 stem
        ([2], 0.4),                       # sp_3
        ([3, 8, 9], 0.2),                 # clade 4,9,10 stem
        ([3], 0.3),                       # sp_4
        ([8, 9], 0.1),                    # clade 9,10 stem
        ([8], 0.2),                       # sp_9
        ([9], 0.2),                       # sp_10
        ([4, 5], 1.5),                    # clade 5-6 stem
        ([4], 2.0),                       # sp_5
        ([5], 2.0),                       # sp_6
        ([6, 7], 3.5),                    # clade 7-8 stem
        ([6], 6.5),                       # sp_7
        ([7], 6.0),                       # sp_8
    ]

    N, S = comm.shape
    R_q0 = (comm > 0.0).astype(float)

    R_q1 = np.zeros((N, S), dtype=float)
    R_q2 = np.zeros((N, S), dtype=float)
    for i in range(N):
        tot = comm[i].sum()
        if tot > 0.0:
            p = comm[i] / tot
            for j in range(S):
                if p[j] > 0.0:
                    R_q1[i, j] = -p[j] * math.log(p[j])
                    R_q2[i, j] = p[j] * p[j]

    dark_prob = beals_dark_prob(comm)
    R_dark = np.clip(R_q0 + dark_prob, 0.0, 1.0)

    fdis = functional_dispersion(comm, traits)
    R_fdis = np.zeros((N, S), dtype=float)
    for i in range(N):
        tot = comm[i].sum()
        if tot > 0.0 and fdis[i] > 0.0:
            R_fdis[i] = (comm[i] / tot) * fdis[i]

    E = len(branches)
    R_pd = np.zeros((N, E), dtype=float)
    fw_pd = np.array([bl for _, bl in branches], dtype=float)
    for i in range(N):
        pres = set(np.where(comm[i] > 0.0)[0].tolist())
        for e, (desc, _) in enumerate(branches):
            if any(sp in pres for sp in desc):
                R_pd[i, e] = 1.0

    conception_specs = [
        ("richness_q0", R_q0, np.ones(S), np.ones(S), True),
        ("shannon_q1", R_q1, np.ones(S), None, False),
        ("simpson_q2", R_q2, np.ones(S), None, False),
        ("dark_inclusive", R_dark, np.ones(S), np.ones(S), True),
        ("functional_fdis", R_fdis, np.ones(S), None, False),
        ("phylogenetic_pd", R_pd, fw_pd, np.ones(E), True),
    ]

    sols_b1 = []
    margins_b1 = []
    for name, R_c, w_c, t_c, is_capped in conception_specs:
        if is_capped:
            sol = solve_max_coverage_capped(costs, R_c, w_c, t_c, budget)
            alt = solve_max_coverage_capped(costs, R_c, w_c, t_c, budget, forbid_x=sol["selected"])
        else:
            sol = solve_max_coverage_uncapped(costs, R_c, w_c, budget)
            alt = solve_max_coverage_uncapped(costs, R_c, w_c, budget, forbid_x=sol["selected"])
        assert sol is not None, f"Conception {name} failed"
        margin = sol["objective"] - alt["objective"] if alt is not None else float("inf")
        assert margin > 1e-4, f"Conception {name} has non-unique optimum (margin={margin})"
        sols_b1.append(sol)
        margins_b1.append(float(margin))

    def eval_b1(i: int, j: int) -> float:
        x_i = sols_b1[i]["selected"]
        _, R_j, w_j, t_j, is_capped = conception_specs[j]
        rep = x_i @ R_j
        if is_capped:
            return float(np.dot(w_j, np.minimum(t_j, rep)))
        return float(np.dot(w_j, rep))

    own_b1 = [s["objective"] for s in sols_b1]
    audit_b1 = compute_audit_matrices([s["selected"] for s in sols_b1], eval_b1, own_b1, is_minset=False)
    audit_b1["conception_names"] = [c[0] for c in conception_specs]
    audit_b1["objectives"] = own_b1
    audit_b1["total_costs"] = [s["cost"] for s in sols_b1]
    audit_b1["uniqueness_margins"] = margins_b1

    # Verify non-trivial partition and asymmetric shortfalls
    assert len(audit_b1["consensus_units_1based"]) >= 1, f"No consensus units: {audit_b1}"
    assert len(audit_b1["contested_units_1based"]) >= 2, f"Too few contested units: {audit_b1}"
    assert len(audit_b1["never_selected_units_1based"]) >= 1, f"No excluded units: {audit_b1}"
    sf_mat = np.array(audit_b1["cross_conception_shortfall"])
    assert np.max(np.abs(sf_mat - sf_mat.T)) > 1e-3, "Expected asymmetric shortfall matrix"

    # ==========================================================================
    # Benchmark 2: 3-conception MinSetObjective audit (equal, weighted, prob)
    # ==========================================================================
    costs_m = np.array([5.1, 6.4, 7.2, 5.8, 8.3, 6.9, 9.1, 11.4], dtype=float)
    unit_names_m = [f"u_{i}" for i in range(1, 9)]
    R_m1 = np.array(
        [
            [0.8, 0.1, 0.2],
            [0.2, 0.9, 0.1],
            [0.6, 0.5, 0.2],
            [0.1, 0.2, 0.9],
            [0.7, 0.4, 0.6],
            [0.3, 0.7, 0.5],
            [0.9, 0.2, 0.8],
            [0.1, 0.1, 0.1],
        ],
        dtype=float,
    )
    # Conception A: uniform 50% relative targets on R_m1
    T_a = 0.5 * R_m1.sum(axis=0)
    w_a = np.array([1.0, 1.0, 1.0])
    # Conception B: specialist-heavy targets prioritising feature 3 with weights [1, 1, 3]
    T_b = np.array([0.8, 0.9, 2.2])
    w_b = np.array([1.0, 1.0, 3.0])
    # Conception C: Polasky/Camm probabilistic persistence targets on R_m1
    T_c = np.array([0.90, 0.92, 0.85])
    w_c = np.array([1.0, 1.5, 1.0])

    ms_specs = [
        ("balanced_relative", R_m1, T_a, w_a, False),
        ("endemic_absolute", R_m1, T_b, w_b, False),
        ("probabilistic_persistence", R_m1, T_c, w_c, True),
    ]
    sols_b2 = []
    margins_b2 = []
    for name, R_c, T_k, _, is_prob in ms_specs:
        sol = solve_min_set(costs_m, R_c, T_k, probabilistic=is_prob)
        alt = solve_min_set(costs_m, R_c, T_k, probabilistic=is_prob, forbid_x=sol["selected"])
        assert sol is not None
        margin = alt["objective"] - sol["objective"] if alt is not None else float("inf")
        assert margin > 1e-4, f"MinSet {name} non-unique (margin={margin})"
        sols_b2.append(sol)
        margins_b2.append(float(margin))

    def eval_b2(i: int, j: int) -> float:
        x_i = sols_b2[i]["selected"]
        _, R_j, T_j, w_j, is_prob = ms_specs[j]
        M_j = R_j.shape[1]
        if is_prob:
            rep = np.zeros(M_j)
            for m in range(M_j):
                fail = 1.0
                for u in range(len(x_i)):
                    if x_i[u] > 0.5:
                        fail *= 1.0 - R_j[u, m]
                rep[m] = 1.0 - fail
        else:
            rep = x_i @ R_j
        ach_vec = np.array([1.0 if T_j[m] <= 0 else min(1.0, rep[m] / T_j[m]) for m in range(M_j)])
        return float(np.dot(w_j, ach_vec) / np.sum(w_j))

    audit_b2 = compute_audit_matrices([s["selected"] for s in sols_b2], eval_b2, [1.0, 1.0, 1.0], is_minset=True)
    audit_b2["conception_names"] = [c[0] for c in ms_specs]
    audit_b2["objectives"] = [s["objective"] for s in sols_b2]
    audit_b2["total_costs"] = [s["cost"] for s in sols_b2]
    audit_b2["uniqueness_margins"] = margins_b2

    payload = {
        "provenance": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "solver": "scipy.optimize.milp (HiGHS, mip_rel_gap=0.0)",
            "script": "validation/parity_conception_planning.py",
        },
        "biodiversity_suite_benchmark": {
            "unit_names": unit_names,
            "species_names": species_names,
            "costs": costs.tolist(),
            "budget": budget,
            "comm": comm.tolist(),
            "traits": traits.tolist(),
            "newick": newick,
            "audit": audit_b1,
        },
        "minset_audit_benchmark": {
            "unit_names": unit_names_m,
            "costs": costs_m.tolist(),
            "representation": R_m1.tolist(),
            "relative_target_fraction": 0.5,
            "endemic_targets": T_b.tolist(),
            "endemic_weights": w_b.tolist(),
            "prob_thresholds": T_c.tolist(),
            "prob_weights": w_c.tolist(),
            "audit": audit_b2,
        },
    }

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"Wrote {OUT}")
    print("Benchmark 1 (6-conception biodiversity suite):")
    print("  consensus (1-based):", audit_b1["consensus_units_1based"])
    print("  contested (1-based):", audit_b1["contested_units_1based"])
    print("  excluded  (1-based):", audit_b1["never_selected_units_1based"])
    for k, nm in enumerate(audit_b1["conception_names"]):
        sel_idx = [u + 1 for u, v in enumerate(audit_b1["selection_matrix"][k]) if v]
        print(f"  {nm:16s}: selected={sel_idx}, cost={audit_b1['total_costs'][k]:.2f}, obj={audit_b1['objectives'][k]:.6f}, margin={margins_b1[k]:.4f}")
    print("Benchmark 2 (3-conception MinSet audit):")
    print("  consensus (1-based):", audit_b2["consensus_units_1based"])
    print("  contested (1-based):", audit_b2["contested_units_1based"])
    print("  excluded  (1-based):", audit_b2["never_selected_units_1based"])
    for k, nm in enumerate(audit_b2["conception_names"]):
        sel_idx = [u + 1 for u, v in enumerate(audit_b2["selection_matrix"][k]) if v]
        print(f"  {nm:26s}: selected={sel_idx}, cost={audit_b2['total_costs'][k]:.2f}, margin={margins_b2[k]:.4f}")


if __name__ == "__main__":
    main()
