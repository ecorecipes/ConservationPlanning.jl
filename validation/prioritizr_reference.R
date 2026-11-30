# Cross-language reference values from R `prioritizr` (with the `highs` solver)
# for ConservationPlanning.jl's `test/test_validation.jl`.
#
# Run from the package root:
#   Rscript validation/prioritizr_reference.R
#
# Writes `test/fixtures/validation/prioritizr_reference.json` with inputs,
# provenance (R and package versions), and exact (gap = 0) numerical outputs.
# No GPL R code is copied into the Julia package; only numerical reference
# values are compared.

suppressPackageStartupMessages({
  library(prioritizr)
  library(highs)
  library(Matrix)
  library(jsonlite)
  library(tibble)
})

set.seed(20260424)

out_path <- "test/fixtures/validation/prioritizr_reference.json"

# Build a regular nrow x ncol grid boundary matrix in BOTH conventions:
#   B_ext: diagonal = external perimeter (ConservationPlanning.jl / Marxan bound.dat)
#   B_tot: diagonal = total perimeter (R prioritizr convention; external = diag - offdiag sum)
grid_boundaries <- function(nrow, ncol, edge_length = 1.0) {
  N <- nrow * ncol
  B_ext <- Matrix(0, N, N, sparse = TRUE)
  B_tot <- Matrix(0, N, N, sparse = TRUE)
  idx <- function(r, c) (c - 1L) * nrow + r
  for (c in seq_len(ncol)) {
    for (r in seq_len(nrow)) {
      i <- idx(r, c)
      deg <- 0L
      nbrs <- list(c(r - 1L, c), c(r + 1L, c), c(r, c - 1L), c(r, c + 1L))
      for (nb in nbrs) {
        if (nb[1] >= 1L && nb[1] <= nrow && nb[2] >= 1L && nb[2] <= ncol) {
          k <- idx(nb[1], nb[2])
          B_ext[i, k] <- edge_length
          B_tot[i, k] <- edge_length
          deg <- deg + 1L
        }
      }
      B_ext[i, i] <- (4L - deg) * edge_length
      B_tot[i, i] <- 4.0 * edge_length
    }
  }
  list(B_ext = B_ext, B_tot = B_tot)
}

# ------------------------------------------------------------------------------
# 1. Shared 5x5 (N = 25) single-zone problem with 4 features
# ------------------------------------------------------------------------------
nrow_s <- 5L
ncol_s <- 5L
N <- nrow_s * ncol_s
gb <- grid_boundaries(nrow_s, ncol_s, 1.0)
B_tot <- gb$B_tot

costs <- round(5.0 + 12.0 * runif(N), 2)
# 4 features: f1..f3 spatially varied, f4 concentrated so unit 7 is essential at target 0.45.
f1 <- round(10.0 * pmax(0, runif(N) - 0.25), 2)
f2 <- round(10.0 * pmax(0, runif(N) - 0.25), 2)
f3 <- round(10.0 * pmax(0, runif(N) - 0.20), 2)
f4 <- numeric(N)
f4[c(7, 8, 12, 13, 18)] <- c(8.0, 2.5, 2.0, 1.5, 1.0) # total = 15.0; 45% = 6.75, without u7 max = 7.0; at 55% = 8.25 u7 is strictly essential!
rep_mat <- cbind(f1, f2, f3, f4)
fw <- c(1.0, 1.5, 1.2, 2.0)

pu <- data.frame(id = seq_len(N), cost = costs, f1 = f1, f2 = f2, f3 = f3, f4 = f4)
fnames <- c("f1", "f2", "f3", "f4")

solve_summary <- function(prob, B = B_tot) {
  sol <- solve(prob)
  x <- as.numeric(sol$solution_1)
  b_val <- as.numeric(eval_boundary_summary(prob, data.frame(solution_1 = x),
                                            edge_factor = 1.0, data = B)$boundary[1])
  list(
    objective = as.numeric(attr(sol, "objective")),
    cost = sum(costs * x),
    boundary_ef1 = b_val,
    selected = x,
    representation = as.numeric(colSums(rep_mat * x))
  )
}

# Min-set across BLM values (edge_factor = 1.0 matches ConservationPlanning.jl's B(x) identically)
blm_values <- c(0.0, 0.5, 2.0, 5.0)
min_set_blm <- list()
for (blm in blm_values) {
  pr <- problem(pu, features = fnames, cost_column = "cost") |>
    add_min_set_objective() |>
    add_relative_targets(0.40) |>
    add_binary_decisions() |>
    add_highs_solver(gap = 0, verbose = FALSE)
  if (blm > 0) {
    pr <- pr |> add_boundary_penalties(penalty = blm, edge_factor = 1.0, data = B_tot)
  }
  res <- solve_summary(pr)
  res$blm <- blm
  min_set_blm[[length(min_set_blm) + 1L]] <- res
}

# Min-set with default edge_factor = 0.5 (documented convention comparison)
pr_ef05 <- problem(pu, features = fnames, cost_column = "cost") |>
  add_min_set_objective() |>
  add_relative_targets(0.40) |>
  add_boundary_penalties(penalty = 2.0, edge_factor = 0.5, data = B_tot) |>
  add_binary_decisions() |>
  add_highs_solver(gap = 0, verbose = FALSE)
sol_ef05 <- solve(pr_ef05)
min_set_blm_ef05 <- list(
  blm = 2.0,
  edge_factor = 0.5,
  objective = as.numeric(attr(sol_ef05, "objective")),
  cost = sum(costs * sol_ef05$solution_1),
  selected = as.numeric(sol_ef05$solution_1)
)

# Min-set with locked-in and locked-out constraints + BLM = 1.5
locked_in_idx <- c(1L, 13L)
locked_out_idx <- c(5L, 25L)
pr_locked <- problem(pu, features = fnames, cost_column = "cost") |>
  add_min_set_objective() |>
  add_relative_targets(0.40) |>
  add_locked_in_constraints(locked_in_idx) |>
  add_locked_out_constraints(locked_out_idx) |>
  add_boundary_penalties(penalty = 1.5, edge_factor = 1.0, data = B_tot) |>
  add_binary_decisions() |>
  add_highs_solver(gap = 0, verbose = FALSE)
min_set_locked <- solve_summary(pr_locked)
min_set_locked$blm <- 1.5
min_set_locked$locked_in <- locked_in_idx
min_set_locked$locked_out <- locked_out_idx

# Min-set with continuous proportion decisions + BLM = 1.5
pr_prop <- problem(pu, features = fnames, cost_column = "cost") |>
  add_min_set_objective() |>
  add_relative_targets(0.40) |>
  add_boundary_penalties(penalty = 1.5, edge_factor = 1.0, data = B_tot) |>
  add_proportion_decisions() |>
  add_highs_solver(gap = 0, verbose = FALSE)
min_set_proportion <- solve_summary(pr_prop)
min_set_proportion$blm <- 1.5

# Budget-constrained objectives with feature weights fw
budget_cov <- 50.0
pr_nt <- problem(pu, features = fnames, cost_column = "cost") |>
  add_max_n_targets_met_objective(budget = budget_cov) |>
  add_relative_targets(0.40) |>
  add_feature_weights(fw) |>
  add_binary_decisions() |>
  add_highs_solver(gap = 0, verbose = FALSE)
max_n_targets_met <- solve_summary(pr_nt)
max_n_targets_met$budget <- budget_cov

budget_sf <- 40.0
pr_sf <- problem(pu, features = fnames, cost_column = "cost") |>
  add_min_shortfall_objective(budget = budget_sf) |>
  add_relative_targets(0.40) |>
  add_feature_weights(fw) |>
  add_binary_decisions() |>
  add_highs_solver(gap = 0, verbose = FALSE)
min_shortfall <- solve_summary(pr_sf)
min_shortfall$budget <- budget_sf

# Note: prioritizr's add_min_largest_shortfall_objective is unweighted (ignores feature weights).
pr_lsf <- problem(pu, features = fnames, cost_column = "cost") |>
  add_min_largest_shortfall_objective(budget = budget_sf) |>
  add_relative_targets(0.40) |>
  add_binary_decisions() |>
  add_highs_solver(gap = 0, verbose = FALSE)
min_largest_shortfall <- solve_summary(pr_lsf)
min_largest_shortfall$budget <- budget_sf

# Max-cover objective on binary presence-absence features (weighted count of features with rep >= 1).
pu_bin <- data.frame(
  id = seq_len(N),
  cost = costs,
  b1 = as.numeric(f1 >= 4.5),
  b2 = as.numeric(f2 >= 4.5),
  b3 = as.numeric(f3 >= 5.0),
  b4 = as.numeric(f4 >= 1.5)
)
budget_mc <- 18.0
pr_mc <- problem(pu_bin, features = c("b1", "b2", "b3", "b4"), cost_column = "cost") |>
  add_max_cover_objective(budget = budget_mc) |>
  add_feature_weights(fw) |>
  add_binary_decisions() |>
  add_highs_solver(gap = 0, verbose = FALSE)
sol_mc <- solve(pr_mc)
x_mc <- as.numeric(sol_mc$solution_1)
max_cover <- list(
  budget = budget_mc,
  representation = unname(as.matrix(pu_bin[, c("b1", "b2", "b3", "b4")])),
  objective = as.numeric(attr(sol_mc, "objective")),
  cost = sum(costs * x_mc),
  selected = x_mc
)

pr_util <- problem(pu, features = fnames, cost_column = "cost") |>
  add_max_wtd_sum_objective(budget = budget_sf) |>
  add_feature_weights(fw) |>
  add_binary_decisions() |>
  add_highs_solver(gap = 0, verbose = FALSE)
max_utility <- solve_summary(pr_util)
max_utility$budget <- budget_sf

pr_util_blm <- problem(pu, features = fnames, cost_column = "cost") |>
  add_max_wtd_sum_objective(budget = 65.0) |>
  add_feature_weights(fw) |>
  add_boundary_penalties(penalty = 0.5, edge_factor = 1.0, data = B_tot) |>
  add_binary_decisions() |>
  add_highs_solver(gap = 0, verbose = FALSE)
max_utility_blm <- solve_summary(pr_util_blm)
max_utility_blm$budget <- 65.0
max_utility_blm$blm <- 0.5

# Replacement importance (local marginal replacement cost, rescale = FALSE) and
# Ferrier importance on the 55% relative-target min-set problem (so unit 7 is essential!).
pr_imp <- problem(pu, features = fnames, cost_column = "cost") |>
  add_min_set_objective() |>
  add_relative_targets(0.55) |>
  add_binary_decisions() |>
  add_highs_solver(gap = 0, verbose = FALSE)
sol_imp <- solve(pr_imp)
x_imp <- as.numeric(sol_imp$solution_1)
rc_local <- eval_replacement_importance(pr_imp, data.frame(solution_1 = x_imp),
                                        rescale = FALSE)$rc
fer_tbl <- eval_ferrier_importance(pr_imp, data.frame(solution_1 = x_imp))

# Encode Inf cleanly as "Inf" string for JSON round-trip.
encode_inf <- function(v) {
  lapply(as.numeric(v), function(x) if (is.infinite(x)) "Inf" else x)
}

importance_ref <- list(
  target_fraction = 0.55,
  objective = as.numeric(attr(sol_imp, "objective")),
  selected = x_imp,
  replacement_cost_local = encode_inf(rc_local),
  ferrier_total = as.numeric(fer_tbl$total),
  ferrier_per_feature = unname(as.matrix(fer_tbl[, fnames]))
)

# ------------------------------------------------------------------------------
# 2. Multi-zone 4x4 (N = 16, Z = 3, M = 3) problem with zone-boundary matrix
# ------------------------------------------------------------------------------
nrow_z <- 4L
ncol_z <- 4L
Nz <- nrow_z * ncol_z
gb_z <- grid_boundaries(nrow_z, ncol_z, 1.0)
B_tot_z <- gb_z$B_tot

c_base <- round(8.0 + 10.0 * runif(Nz), 2)
C_z <- cbind(c_base, round(0.35 * c_base, 2), round(0.75 * c_base, 2))
R_base <- matrix(round(10.0 * pmax(0, runif(Nz * 3L) - 0.25), 2), Nz, 3L)
R_z1 <- R_base
R_z2 <- cbind(round(0.20 * R_base[, 1], 2), round(0.75 * R_base[, 2], 2), round(0.85 * R_base[, 3], 2))
R_z3 <- cbind(round(0.50 * R_base[, 1], 2), round(1.10 * R_base[, 2], 2), round(0.45 * R_base[, 3], 2))
ZB <- matrix(c(1.0, 0.4, 0.6,
               0.4, 1.0, 0.5,
               0.6, 0.5, 1.0), 3L, 3L, byrow = TRUE)
t_mz <- round(0.40 * colSums(R_z1), 3)

pu_z <- data.frame(
  id = seq_len(Nz),
  c1 = C_z[, 1], c2 = C_z[, 2], c3 = C_z[, 3],
  f1_z1 = R_z1[, 1], f2_z1 = R_z1[, 2], f3_z1 = R_z1[, 3],
  f1_z2 = R_z2[, 1], f2_z2 = R_z2[, 2], f3_z2 = R_z2[, 3],
  f1_z3 = R_z3[, 1], f2_z3 = R_z3[, 2], f3_z3 = R_z3[, 3]
)
z_spec <- zones(
  sanctuary = c("f1_z1", "f2_z1", "f3_z1"),
  harvest = c("f1_z2", "f2_z2", "f3_z2"),
  restoration = c("f1_z3", "f2_z3", "f3_z3"),
  feature_names = c("f1", "f2", "f3")
)
t_tbl <- tibble(
  feature = c("f1", "f2", "f3"),
  zone = list(c("sanctuary", "harvest", "restoration"),
              c("sanctuary", "harvest", "restoration"),
              c("sanctuary", "harvest", "restoration")),
  type = c("absolute", "absolute", "absolute"),
  sense = c(">=", ">=", ">="),
  target = t_mz
)
pr_mz <- problem(pu_z, features = z_spec, cost_column = c("c1", "c2", "c3")) |>
  add_min_set_objective() |>
  add_manual_targets(t_tbl) |>
  add_boundary_penalties(penalty = 1.0, edge_factor = c(1.0, 1.0, 1.0),
                         zones = ZB, data = B_tot_z) |>
  add_binary_decisions() |>
  add_highs_solver(gap = 0, verbose = FALSE)
sol_mz <- solve(pr_mz)
X_mz <- cbind(as.numeric(sol_mz$solution_1_sanctuary),
              as.numeric(sol_mz$solution_1_harvest),
              as.numeric(sol_mz$solution_1_restoration))
b_mz <- as.numeric(eval_boundary_summary(pr_mz,
                                         data.frame(solution_1_sanctuary = X_mz[, 1],
                                                    solution_1_harvest = X_mz[, 2],
                                                    solution_1_restoration = X_mz[, 3]),
                                         edge_factor = c(1.0, 1.0, 1.0),
                                         zones = ZB, data = B_tot_z)$boundary[1])
multizone_ref <- list(
  nrow = nrow_z,
  ncol = ncol_z,
  zone_names = c("sanctuary", "harvest", "restoration"),
  costs = unname(C_z),
  contributions_z1 = unname(R_z1),
  contributions_z2 = unname(R_z2),
  contributions_z3 = unname(R_z3),
  zone_boundary = unname(ZB),
  targets = t_mz,
  blm = 1.0,
  objective = as.numeric(attr(sol_mz, "objective")),
  cost = sum(C_z * X_mz),
  boundary_ef1 = b_mz,
  zone_allocation = unname(X_mz)
)

# ------------------------------------------------------------------------------
# 3. Asymmetric directed river connectivity (12 reaches, 3 features)
#    prioritizr penalises ∑ W_p[i, k] x_i (1 - x_k); ConservationPlanning.jl
#    stores W_cp[u, d] (upstream u -> downstream d) and penalises ∑ W_cp[u, d] x_d (1 - x_u),
#    so W_prioritizr = t(W_cp).
# ------------------------------------------------------------------------------
Nr <- 12L
# Direct upstream -> downstream edges in a 12-reach branching river DAG.
riv_edges <- list(
  c(1, 3), c(2, 3), c(3, 5), c(4, 5), c(5, 8),
  c(6, 7), c(7, 8), c(8, 10), c(9, 10), c(10, 11), c(11, 12)
)
# Build direct (non-transitive) upstream->downstream matrix W_cp
W_cp <- Matrix(0, Nr, Nr, sparse = TRUE)
for (e in riv_edges) {
  W_cp[e[1], e[2]] <- 1.0
}
riv_costs <- round(4.0 + 8.0 * runif(Nr), 2)
riv_rep <- matrix(0, Nr, 3L)
riv_rep[, 1] <- round(ifelse(seq_len(Nr) <= 6L, 2.0 + 5.0 * runif(Nr), 0.2), 2)
riv_rep[, 2] <- round(ifelse(seq_len(Nr) >= 4L, 2.0 + 5.0 * runif(Nr), 0.2), 2)
riv_rep[, 3] <- round(ifelse(seq_len(Nr) >= 7L, 3.0 + 5.0 * runif(Nr), 0.2), 2)
pu_r <- data.frame(id = seq_len(Nr), cost = riv_costs,
                   s1 = riv_rep[, 1], s2 = riv_rep[, 2], s3 = riv_rep[, 3])
pr_riv <- problem(pu_r, features = c("s1", "s2", "s3"), cost_column = "cost") |>
  add_min_set_objective() |>
  add_relative_targets(0.40) |>
  add_asym_connectivity_penalties(penalty = 5.0, data = t(W_cp)) |>
  add_binary_decisions() |>
  add_highs_solver(gap = 0, verbose = FALSE)
sol_riv <- solve(pr_riv)
x_riv <- as.numeric(sol_riv$solution_1)
asym_conn_ref <- list(
  n_units = Nr,
  edges = riv_edges,
  costs = riv_costs,
  representation = unname(riv_rep),
  target_fraction = 0.40,
  connectivity_penalty = 5.0,
  objective = as.numeric(attr(sol_riv, "objective")),
  cost = sum(riv_costs * x_riv),
  selected = x_riv
)

payload <- list(
  provenance = list(
    R = R.version.string,
    prioritizr = as.character(packageVersion("prioritizr")),
    highs = as.character(packageVersion("highs")),
    jsonlite = as.character(packageVersion("jsonlite")),
    script = "validation/prioritizr_reference.R",
    seed = 20260424L,
    solver_gap = 0.0,
    conventions = list(
      boundary_matrix_diagonal = "prioritizr diagonal = total unit perimeter p_i; ConservationPlanning diagonal = external perimeter B_ii = p_i - sum_{k!=i} B_ik; edge_factor = 1.0 makes both identical",
      asym_connectivity = "prioritizr penalises sum W_p[i,k] x_i (1 - x_k); ConservationPlanning stores W_cp[u,d] (upstream -> downstream) and penalises sum W_cp[u,d] x_d (1 - x_u), so W_prioritizr = transpose(W_cp)",
      replacement_cost = "prioritizr eval_replacement_importance(rescale = FALSE) locks in other selected units (ConservationPlanning mode = :local); Cabeza & Moilanen (2006) global re-optimisation is ConservationPlanning mode = :global",
      ferrier_importance = "prioritizr eval_ferrier_importance(prob, sol) evaluates selected sites using fixed subset size k = sum(sol) over all N units and sums per-feature scores; ConservationPlanning ferrier_irreplaceability(prob) is solution-free using k_j = clamp(T_j / mean_nonzero_j, 1, n_j) and probability union 1 - prod(1 - I_ij)"
    )
  ),
  single_zone = list(
    nrow = nrow_s,
    ncol = ncol_s,
    costs = costs,
    representation = unname(rep_mat),
    feature_names = fnames,
    feature_weights = fw,
    target_fraction = 0.40,
    min_set_blm = min_set_blm,
    min_set_blm_ef05 = min_set_blm_ef05,
    min_set_locked = min_set_locked,
    min_set_proportion = min_set_proportion,
    max_n_targets_met = max_n_targets_met,
    max_cover = max_cover,
    min_shortfall = min_shortfall,
    min_largest_shortfall = min_largest_shortfall,
    max_utility = max_utility,
    max_utility_blm = max_utility_blm,
    importance = importance_ref
  ),
  multizone = multizone_ref,
  asym_connectivity = asym_conn_ref
)

write_json(payload, out_path, auto_unbox = TRUE, digits = 12, pretty = TRUE)
cat("Wrote", out_path, "\n")
