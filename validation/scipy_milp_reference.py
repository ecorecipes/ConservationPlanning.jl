"""Independent Python / SciPy MILP reference values for ConservationPlanning.jl.

Run from the package root:
    /path/to/python validation/scipy_milp_reference.py

Writes `test/fixtures/validation/scipy_milp_reference.json`, which
`test/test_validation.jl` reads with zero Python runtime dependency.

Every formulation below is written directly from the published mathematical
equations using `scipy.optimize.milp` (HiGHS backend), sharing zero code with
`ConservationPlanning.jl`:

1. Beyer et al. (2016) exact BLM minimum-set MILP (verified with BOTH pairwise
   Glover/Padberg and compact vertex-aggregated linearisations).
2. Polasky et al. (2000) / Camm et al. (2002) exact log-linearised probabilistic
   species-persistence coverage: 1 - prod_i (1 - p_{ij})^{x_i} >= T_j, including
   the p_{ij} = 1 boundary case.
3. Rockafellar-Uryasev (2000) linear CVaRPortfolioObjective and minimax
   RobustMinShortfallObjective across a 5-scenario climate ensemble.
4. Hermoso et al. (2011) asymmetric directed river-connectivity penalty across
   a transitive decayed dendritic river DAG.
5. Exact global (Cabeza & Moilanen 2006) and local replacement-cost
   irreplaceability, including an essential unit (replacement cost = Inf).
"""

import json
import math
import platform
from pathlib import Path

import numpy as np
import scipy
from scipy.optimize import Bounds, LinearConstraint, milp

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "test" / "fixtures" / "validation" / "scipy_milp_reference.json"


def grid_edges_and_perimeters(nrow, ncol, edge_length=1.0):
    """Return undirected shared edges (i, k, length) with i < k and total perimeters p_i."""
    N = nrow * ncol
    edges = []
    perim = np.full(N, 4.0 * edge_length, dtype=float)

    def idx(r, c):
        return c * nrow + r  # 0-based column-major, matching Julia LinearIndices

    for c in range(ncol):
        for r in range(nrow):
            i = idx(r, c)
            if r + 1 < nrow:
                k = idx(r + 1, c)
                edges.append((min(i, k), max(i, k), float(edge_length)))
            if c + 1 < ncol:
                k = idx(r, c + 1)
                edges.append((min(i, k), max(i, k), float(edge_length)))
    return edges, perim


def boundary_length_eval(edges, perim, x):
    total = float(np.dot(perim, x))
    shared = sum(b * min(x[i], x[k]) for i, k, b in edges)
    return max(0.0, total - 2.0 * shared)


def solve_beyer_minset_pairwise(costs, rep, targets, edges, perim, blm):
    """Exact Beyer et al. (2016) pairwise Glover/Padberg MILP via scipy.optimize.milp."""
    N, M = rep.shape
    E = len(edges) if blm > 0 else 0
    nvar = N + E

    c = np.zeros(nvar)
    c[:N] = costs + blm * perim
    if blm > 0:
        for e, (_, _, bik) in enumerate(edges):
            c[N + e] = -2.0 * blm * bik

    integrality = np.zeros(nvar, dtype=int)
    integrality[:N] = 1  # binary x; continuous u in [0, 1]
    bounds = Bounds(np.zeros(nvar), np.ones(nvar))

    rows = []
    lb = []
    ub = []
    # Feature target constraints: sum_i r_{ij} x_i >= T_j
    for j in range(M):
        row = np.zeros(nvar)
        row[:N] = rep[:, j]
        rows.append(row)
        lb.append(targets[j])
        ub.append(np.inf)

    # Pairwise boundary linearization: u_e <= x_i, u_e <= x_k, u_e >= x_i + x_k - 1
    if blm > 0:
        for e, (i, k, _) in enumerate(edges):
            r1 = np.zeros(nvar)
            r1[N + e] = 1.0
            r1[i] = -1.0
            rows.append(r1)
            lb.append(-np.inf)
            ub.append(0.0)

            r2 = np.zeros(nvar)
            r2[N + e] = 1.0
            r2[k] = -1.0
            rows.append(r2)
            lb.append(-np.inf)
            ub.append(0.0)

            r3 = np.zeros(nvar)
            r3[N + e] = 1.0
            r3[i] = -1.0
            r3[k] = -1.0
            rows.append(r3)
            lb.append(-1.0)
            ub.append(np.inf)

    res = milp(
        c=c,
        integrality=integrality,
        bounds=bounds,
        constraints=LinearConstraint(np.vstack(rows), lb, ub),
        options={"mip_rel_gap": 0.0},
    )
    assert res.success, f"Beyer pairwise MILP failed: {res.message}"
    x = np.round(res.x[:N]).astype(float)
    return {
        "objective": float(res.fun),
        "cost": float(np.dot(costs, x)),
        "boundary_length": boundary_length_eval(edges, perim, x),
        "selected": x.tolist(),
    }


def solve_beyer_minset_compact(costs, rep, targets, edges, perim, blm):
    """Exact Beyer/Glover compact vertex-aggregated MILP (N aux vars) via scipy."""
    N, M = rep.shape
    nbrs = [[] for _ in range(N)]
    deg = np.zeros(N)
    for i, k, bik in edges:
        nbrs[i].append((k, bik))
        nbrs[k].append((i, bik))
        deg[i] += bik
        deg[k] += bik

    nvar = 2 * N if blm > 0 else N
    c = np.zeros(nvar)
    c[:N] = costs + blm * perim
    if blm > 0:
        c[N:] = -blm

    integrality = np.zeros(nvar, dtype=int)
    integrality[:N] = 1
    ub_v = np.ones(nvar)
    if blm > 0:
        ub_v[N:] = deg
    bounds = Bounds(np.zeros(nvar), ub_v)

    rows = []
    lb = []
    ub = []
    for j in range(M):
        row = np.zeros(nvar)
        row[:N] = rep[:, j]
        rows.append(row)
        lb.append(targets[j])
        ub.append(np.inf)

    if blm > 0:
        for i in range(N):
            # w_i <= deg[i] * x_i
            r1 = np.zeros(nvar)
            r1[N + i] = 1.0
            r1[i] = -deg[i]
            rows.append(r1)
            lb.append(-np.inf)
            ub.append(0.0)
            # w_i <= sum_{k != i} B_{ik} x_k
            r2 = np.zeros(nvar)
            r2[N + i] = 1.0
            for k, bik in nbrs[i]:
                r2[k] = -bik
            rows.append(r2)
            lb.append(-np.inf)
            ub.append(0.0)
            # w_i >= sum_{k != i} B_{ik} x_k - deg[i] * (1 - x_i)
            r3 = np.zeros(nvar)
            r3[N + i] = 1.0
            r3[i] = -deg[i]
            for k, bik in nbrs[i]:
                r3[k] = -bik
            rows.append(r3)
            lb.append(-deg[i])
            ub.append(np.inf)

    res = milp(
        c=c,
        integrality=integrality,
        bounds=bounds,
        constraints=LinearConstraint(np.vstack(rows), lb, ub),
        options={"mip_rel_gap": 0.0},
    )
    assert res.success, f"Beyer compact MILP failed: {res.message}"
    return float(res.fun)


def solve_probabilistic_minset(costs, P, thresholds):
    """Exact Polasky (2000) / Camm (2002) log-linearised MILP via scipy.optimize.milp."""
    N, M = P.shape
    A = np.zeros((M, N))
    L = np.zeros(M)
    for j in range(M):
        tj = thresholds[j]
        lj = -math.log1p(-tj)
        L[j] = lj
        for i in range(N):
            pij = P[i, j]
            if pij >= 1.0 - 1e-15:
                A[j, i] = lj
            elif pij > 0.0:
                A[j, i] = -math.log1p(-pij)

    res = milp(
        c=costs,
        integrality=np.ones(N, dtype=int),
        bounds=Bounds(np.zeros(N), np.ones(N)),
        constraints=LinearConstraint(A, L, np.full(M, np.inf)),
        options={"mip_rel_gap": 0.0},
    )
    assert res.success, f"Probabilistic MILP failed: {res.message}"
    x = np.round(res.x).astype(float)
    persistence = []
    for j in range(M):
        fail = 1.0
        for i in range(N):
            if x[i] > 0.5:
                fail *= 1.0 - P[i, j]
        persistence.append(1.0 - fail)
    return {
        "objective": float(res.fun),
        "cost": float(np.dot(costs, x)),
        "selected": x.tolist(),
        "persistence": persistence,
    }


def solve_cvar_or_robust(costs, scenarios, weights, targets, feature_weights, budget,
                         alpha=0.2, lam=0.5, robust=False):
    """Rockafellar-Uryasev linear CVaR or worst-case RobustMinShortfall MILP."""
    S = len(scenarios)
    N, M = scenarios[0].shape
    # Variables:
    #   x: 0..N-1 (binary)
    #   s[j, sc]: N + sc*M + j (>= 0)
    #   if robust: t at N + S*M (>= 0)
    #   else: eta at N + S*M (free), z[sc] at N + S*M + 1 + sc (>= 0)
    if robust:
        nvar = N + S * M + 1
        t_idx = N + S * M
    else:
        nvar = N + S * M + 1 + S
        eta_idx = N + S * M
        z_start = N + S * M + 1

    c = np.zeros(nvar)
    if robust:
        c[t_idx] = 1.0
    else:
        for sc in range(S):
            for j in range(M):
                if targets[j] > 0:
                    c[N + sc * M + j] = (1.0 - lam) * weights[sc] * (feature_weights[j] / targets[j])
            c[z_start + sc] = lam * (weights[sc] / alpha)
        c[eta_idx] = lam

    integrality = np.zeros(nvar, dtype=int)
    integrality[:N] = 1
    lb_v = np.zeros(nvar)
    ub_v = np.full(nvar, np.inf)
    ub_v[:N] = 1.0
    if not robust:
        lb_v[eta_idx] = -np.inf

    rows = []
    lb_c = []
    ub_c = []

    # Budget constraint: sum c_i x_i <= budget
    rb = np.zeros(nvar)
    rb[:N] = costs
    rows.append(rb)
    lb_c.append(-np.inf)
    ub_c.append(budget)

    # Shortfall constraints & scenario loss constraints
    for sc in range(S):
        R_sc = scenarios[sc]
        for j in range(M):
            r = np.zeros(nvar)
            r[:N] = R_sc[:, j]
            r[N + sc * M + j] = 1.0
            rows.append(r)
            lb_c.append(targets[j])
            ub_c.append(np.inf)

        if robust:
            # L_sc <= t  <=>  L_sc - t <= 0
            rt = np.zeros(nvar)
            for j in range(M):
                if targets[j] > 0:
                    rt[N + sc * M + j] = feature_weights[j] / targets[j]
            rt[t_idx] = -1.0
            rows.append(rt)
            lb_c.append(-np.inf)
            ub_c.append(0.0)
        else:
            # z_sc >= L_sc - eta  <=>  z_sc + eta - L_sc >= 0
            rz = np.zeros(nvar)
            rz[z_start + sc] = 1.0
            rz[eta_idx] = 1.0
            for j in range(M):
                if targets[j] > 0:
                    rz[N + sc * M + j] = -(feature_weights[j] / targets[j])
            rows.append(rz)
            lb_c.append(0.0)
            ub_c.append(np.inf)

    res = milp(
        c=c,
        integrality=integrality,
        bounds=Bounds(lb_v, ub_v),
        constraints=LinearConstraint(np.vstack(rows), lb_c, ub_c),
        options={"mip_rel_gap": 0.0},
    )
    assert res.success, f"Scenario MILP failed: {res.message}"
    x = np.round(res.x[:N]).astype(float)
    return {
        "objective": float(res.fun),
        "cost": float(np.dot(costs, x)),
        "selected": x.tolist(),
    }


def solve_asym_connectivity_minset(costs, rep, targets, arcs, lam_c):
    """Hermoso et al. (2011) asymmetric upstream->downstream river connectivity MILP."""
    N, M = rep.shape
    E = len(arcs) if lam_c > 0 else 0
    nvar = N + E

    in_deg = np.zeros(N)
    for _, k, w in arcs:
        in_deg[k] += w

    c = np.zeros(nvar)
    c[:N] = costs + lam_c * in_deg
    if lam_c > 0:
        for e, (_, _, w) in enumerate(arcs):
            c[N + e] = -lam_c * w

    integrality = np.zeros(nvar, dtype=int)
    integrality[:N] = 1
    bounds = Bounds(np.zeros(nvar), np.ones(nvar))

    rows = []
    lb = []
    ub = []
    for j in range(M):
        r = np.zeros(nvar)
        r[:N] = rep[:, j]
        rows.append(r)
        lb.append(targets[j])
        ub.append(np.inf)

    if lam_c > 0:
        for e, (i, k, _) in enumerate(arcs):
            r1 = np.zeros(nvar)
            r1[N + e] = 1.0
            r1[i] = -1.0
            rows.append(r1)
            lb.append(-np.inf)
            ub.append(0.0)

            r2 = np.zeros(nvar)
            r2[N + e] = 1.0
            r2[k] = -1.0
            rows.append(r2)
            lb.append(-np.inf)
            ub.append(0.0)

            r3 = np.zeros(nvar)
            r3[N + e] = 1.0
            r3[i] = -1.0
            r3[k] = -1.0
            rows.append(r3)
            lb.append(-1.0)
            ub.append(np.inf)

    res = milp(
        c=c,
        integrality=integrality,
        bounds=bounds,
        constraints=LinearConstraint(np.vstack(rows), lb, ub),
        options={"mip_rel_gap": 0.0},
    )
    assert res.success, f"Connectivity MILP failed: {res.message}"
    x = np.round(res.x[:N]).astype(float)
    c_val = sum(w * x[k] * (1.0 - x[i]) for i, k, w in arcs)
    return {
        "objective": float(res.fun),
        "cost": float(np.dot(costs, x)),
        "connectivity_penalty_value": float(c_val),
        "selected": x.tolist(),
    }


def solve_replacement_costs(costs, rep, targets):
    """Compute exact global (Cabeza & Moilanen 2006) and local replacement costs."""
    N, M = rep.shape
    base = milp(
        c=costs,
        integrality=np.ones(N, dtype=int),
        bounds=Bounds(np.zeros(N), np.ones(N)),
        constraints=LinearConstraint(rep.T, targets, np.full(M, np.inf)),
        options={"mip_rel_gap": 0.0},
    )
    assert base.success
    x0 = np.round(base.x).astype(float)
    base_obj = float(base.fun)

    rc_global = []
    rc_local = []
    for i in range(N):
        if x0[i] < 0.5:
            rc_global.append(0.0)
            rc_local.append(0.0)
            continue
        # Global: lock out i only
        lb_g = np.zeros(N)
        ub_g = np.ones(N)
        ub_g[i] = 0.0
        rg = milp(
            c=costs,
            integrality=np.ones(N, dtype=int),
            bounds=Bounds(lb_g, ub_g),
            constraints=LinearConstraint(rep.T, targets, np.full(M, np.inf)),
            options={"mip_rel_gap": 0.0},
        )
        rc_global.append(float(rg.fun - base_obj) if rg.success else "Inf")

        # Local: lock out i and lock in all other selected units
        lb_l = x0.copy()
        ub_l = np.ones(N)
        lb_l[i] = 0.0
        ub_l[i] = 0.0
        rl = milp(
            c=costs,
            integrality=np.ones(N, dtype=int),
            bounds=Bounds(lb_l, ub_l),
            constraints=LinearConstraint(rep.T, targets, np.full(M, np.inf)),
            options={"mip_rel_gap": 0.0},
        )
        rc_local.append(float(rl.fun - base_obj) if rl.success else "Inf")

    return {
        "baseline_objective": base_obj,
        "selected": x0.tolist(),
        "replacement_cost_global": rc_global,
        "replacement_cost_local": rc_local,
    }


def main():
    rng = np.random.default_rng(20261129)

    # 1. Beyer et al. (2016) 5x5 BLM min-set MILP
    nrow, ncol = 5, 5
    N_b = nrow * ncol
    edges, perim = grid_edges_and_perimeters(nrow, ncol, 1.0)
    costs_b = np.round(6.0 + 10.0 * rng.random(N_b), 2)
    rep_b = np.round(np.maximum(0.0, rng.random((N_b, 4)) - 0.2), 2)
    targets_b = 0.40 * rep_b.sum(axis=0)
    beyer_runs = []
    for blm in [0.0, 0.5, 2.0, 5.0]:
        pw = solve_beyer_minset_pairwise(costs_b, rep_b, targets_b, edges, perim, blm)
        cp_obj = solve_beyer_minset_compact(costs_b, rep_b, targets_b, edges, perim, blm)
        assert abs(pw["objective"] - cp_obj) < 1e-7
        pw["blm"] = blm
        pw["compact_objective"] = cp_obj
        beyer_runs.append(pw)

    # 2. Polasky (2000) / Camm (2002) probabilistic coverage (including p_ij = 1.0 edge case)
    N_p, M_p = 16, 4
    costs_p = np.round(4.0 + 9.0 * rng.random(N_p), 2)
    P_occ = np.round(0.05 + 0.55 * rng.random((N_p, M_p)), 3)
    P_occ[2, 3] = 1.0  # exact p = 1.0 edge case
    thresholds_p = [0.85, 0.90, 0.80, 0.88]
    prob_res = solve_probabilistic_minset(costs_p, P_occ, thresholds_p)

    # 3. Rockafellar-Uryasev CVaR & RobustMinShortfall across 5 climate scenarios
    N_s, M_s, S_n = 15, 3, 5
    costs_s = np.round(5.0 + 8.0 * rng.random(N_s), 2)
    sweights = [0.15, 0.30, 0.25, 0.20, 0.10]
    fw_s = [1.0, 1.5, 1.2]
    base_s = np.round(np.maximum(0.0, rng.random((N_s, M_s)) - 0.15), 3)
    scens = []
    for sc in range(S_n):
        scale = 1.05 - 0.10 * sc
        shift = np.roll(base_s, sc, axis=0)
        scens.append(np.round(np.maximum(0.0, scale * shift), 3))
    targets_s = (0.45 * base_s.sum(axis=0)).tolist()
    budget_s = 50.0

    cvar_runs = []
    for alpha, lam in [(0.2, 0.0), (0.2, 0.5), (0.2, 1.0), (0.05, 1.0)]:
        r = solve_cvar_or_robust(costs_s, scens, sweights, targets_s, fw_s, budget_s,
                                 alpha=alpha, lam=lam, robust=False)
        r["alpha"] = alpha
        r["lambda"] = lam
        cvar_runs.append(r)
    rob_run = solve_cvar_or_robust(costs_s, scens, sweights, targets_s, fw_s, budget_s,
                                   robust=True)

    # 4. Transitive decayed directed river connectivity (12 reaches)
    N_r = 12
    direct_edges = [
        (0, 2), (1, 2), (2, 4), (3, 4), (4, 7),
        (5, 6), (6, 7), (7, 9), (8, 9), (9, 10), (10, 11),
    ]
    # Compute shortest-hop transitive upstream->downstream arcs with decay = 0.8
    decay = 0.8
    adj = [[] for _ in range(N_r)]
    for u, v in direct_edges:
        adj[u].append(v)
    arcs = []
    for src in range(N_r):
        dist = {src: 0}
        queue = [src]
        while queue:
            u = queue.pop(0)
            for v in adj[u]:
                if v not in dist:
                    dist[v] = dist[u] + 1
                    queue.append(v)
        for dst, d in sorted(dist.items()):
            if dst != src:
                arcs.append((src, dst, decay ** (d - 1)))

    costs_r = np.round(4.0 + 7.0 * rng.random(N_r), 2)
    rep_r = np.zeros((N_r, 3))
    for i in range(N_r):
        rep_r[i, 0] = round(2.0 + 4.0 * rng.random(), 2) if i < 6 else 0.1
        rep_r[i, 1] = round(2.0 + 4.0 * rng.random(), 2) if i >= 3 else 0.1
        rep_r[i, 2] = round(2.5 + 4.5 * rng.random(), 2) if i >= 6 else 0.1
    targets_r = (0.40 * rep_r.sum(axis=0)).tolist()
    riv_runs = []
    for lam_c in [0.0, 2.0, 6.0]:
        rr = solve_asym_connectivity_minset(costs_r, rep_r, targets_r, arcs, lam_c)
        rr["connectivity_penalty"] = lam_c
        riv_runs.append(rr)

    # 5. Global & local replacement-cost irreplaceability (12 units, unit 0 essential)
    N_i = 12
    costs_i = np.round(5.0 + 10.0 * rng.random(N_i), 2)
    rep_i = np.round(np.maximum(0.0, rng.random((N_i, 3)) - 0.2), 2)
    rep_i[:, 2] = 0.0
    rep_i[0, 2] = 5.0
    rep_i[1, 2] = 1.5
    rep_i[2, 2] = 1.0  # total = 7.5; target = 4.0 => unit 0 strictly essential (max without it = 2.5)
    targets_i = [
        round(0.45 * float(rep_i[:, 0].sum()), 4),
        round(0.45 * float(rep_i[:, 1].sum()), 4),
        4.0,
    ]
    rc_res = solve_replacement_costs(costs_i, rep_i, targets_i)

    payload = {
        "provenance": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "solver": "scipy.optimize.milp (HiGHS, mip_rel_gap=0.0)",
            "script": "validation/scipy_milp_reference.py",
            "seed": 20261129,
        },
        "beyer_blm": {
            "nrow": nrow,
            "ncol": ncol,
            "costs": costs_b.tolist(),
            "representation": rep_b.tolist(),
            "target_fraction": 0.40,
            "runs": beyer_runs,
        },
        "probabilistic_coverage": {
            "costs": costs_p.tolist(),
            "probabilities": P_occ.tolist(),
            "thresholds": thresholds_p,
            "solution": prob_res,
        },
        "cvar_and_robust": {
            "costs": costs_s.tolist(),
            "baseline_representation": base_s.tolist(),
            "scenarios": [s.tolist() for s in scens],
            "scenario_weights": sweights,
            "feature_weights": fw_s,
            "targets": targets_s,
            "budget": budget_s,
            "cvar_runs": cvar_runs,
            "robust_run": rob_run,
        },
        "asym_connectivity": {
            "n_units": N_r,
            "direct_edges_1based": [[u + 1, v + 1] for u, v in direct_edges],
            "decay": decay,
            "costs": costs_r.tolist(),
            "representation": rep_r.tolist(),
            "target_fraction": 0.40,
            "runs": riv_runs,
        },
        "replacement_cost": {
            "costs": costs_i.tolist(),
            "representation": rep_i.tolist(),
            "targets": targets_i,
            "solution": rc_res,
        },
    }

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"Wrote {OUT}")


if __name__ == "__main__":
    main()
