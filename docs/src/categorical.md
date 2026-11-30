# Categorical Blueprint (`CategoricalConservationPlanning.jl`)

`ConservationPlanning.jl` follows **ADR 0009**: the core package is strictly Catlab-free
(zero `Catlab`, `GATlab`, or `ACSets` dependencies, and zero use of reserved categorical
names such as `compose`, `otimes`, `id`, `mcopy`, `delete`, `braid`, `dom`, or `codom`),
while exposing mathematically clean compositional primitives that lift directly into a
thin companion package **`CategoricalConservationPlanning.jl`**.

This page documents the three categorical structures already verified by algebraic law
tests in `test/test_algebraic_laws.jl`.

---

## 1. Open Conservation Regions as Structured / Decorated Cospans

A regional conservation network with explicit border planning units is an
[`OpenConservationRegion`](@ref): a [`ConservationProblem`](@ref) paired with named
boundary ports `ports::Dict{Symbol,Vector{Int}}`.

In `CategoricalConservationPlanning.jl`, an open conservation region is realised as a
**decorated / structured cospan** (Fong 2015; Baez & Courser 2020) over the left adjoint
embedding $L : \mathbf{FinSet} \to \mathbf{Graph}$ (discrete port graphs):

```math
L(A) \xrightarrow{\;i\;} (G, c, R, B) \xleftarrow{\;o\;} L(B)
```

where:
- **Objects** $A, B \in \mathbf{FinSet}$ are finite sets of boundary-port segments
  (weighted by border length).
- **Apex** $(G, c, R, B)$ is a conservation planning graph carrying planning-unit costs
  $c \in \mathbb{R}_{\ge 0}^{V(G)}$, feature representation matrix
  $R \in \mathbb{R}_{\ge 0}^{V(G) \times M}$, and symmetric boundary matrix
  $B \in \mathbb{R}_{\ge 0}^{V(G) \times V(G)}$ with external perimeter on the diagonal
  and internal shared borders off-diagonal.
- **Horizontal composition** (`compose` in `CategoricalConservationPlanning.jl`, backed by
  [`glue_regions`](@ref) in the core) is the pushout along the shared boundary interface
  $B$: identifying corresponding border segments removes their length $b_{ik}$ from both
  regions' external diagonals and inserts the symmetric internal shared edge
  $B_{i, N_1 + k} = B_{N_1 + k, i} = b_{ik}$.
- **Monoidal product** (`otimes`, backed by `glue_regions(r1, r2, [])`) is the disjoint
  union of non-adjacent regions.

### Boundary Length as a Symmetric Monoidal Cost Functor

Because gluing preserves every planning unit's total perimeter $p_i = \sum_m B_{im}$,
the reserve perimeter functional $B(x) = \sum_i p_i x_i - 2 \sum_{i < k} B_{ik} x_i x_k$
satisfies the **exact boundary-cancellation cocycle law** for every selection
$x_1 \in \{0, 1\}^{N_1}$, $x_2 \in \{0, 1\}^{N_2}$:

```math
B_{\mathrm{glued}}(x_1 \cup x_2)
\;=\; B_1(x_1) + B_2(x_2)
\;-\; 2 \sum_{(i, k) \in \mathrm{shared}} b_{ik}\, x_{1, i}\, x_{2, k}.
```

Every cross-region interaction lives **exclusively on the shared port apex**; interior
units of region 1 never couple with interior units of region 2. In a categorical
hypergraph-category implementation (`StructuredCospan` / `UndirectedWiringDiagram`),
gluing is strictly associative (`(A ∘ B) ∘ C ≅ A ∘ (B ∘ C)`), which is verified directly
on [`glue_regions`](@ref) in `test/test_algebraic_laws.jl`.

---

## 2. Pareto Frontiers as a Lax Symmetric Monoidal Functor

Single-objective scalar optimisation does **not** compose across sub-regions: solving
`MaxUtilityObjective(B₁)` on region 1 and `MaxUtilityObjective(B₂)` on region 2 does not
tell you how to split a global budget $B = B_1 + B_2$ between them.

By contrast, **multi-objective Pareto frontiers do compose functorially**, mirroring Lean
Theorem S3 (`paretoFilter_minkowskiSum_eq`) in `CategoricalDecisionAnalysis.jl`
(`ParetoFrontValue` and `pareto_sum`):

Define the frontier assignment $\mathcal{P}$ mapping an open conservation region $R$ to
its non-dominated cost–utility Pareto front `BudgetFrontier` (equivalently
`CategoricalDecisionAnalysis.ParetoFrontValue([:neg_cost, :utility], ...)`):

```math
\mathcal{P} : (\mathbf{OpenCons}, \sqcup, \emptyset)
\;\longrightarrow\;
(\mathbf{Pareto}, \oplus_{\mathrm{Pareto}}, \{(0, 0)\}),
```

where the monoidal product $\oplus_{\mathrm{Pareto}}$ is **pruned Minkowski addition /
tropical (min-plus) convolution**, implemented in core Julia by
[`convolve_pareto_frontiers`](@ref):

```math
F_1 \oplus_{\mathrm{Pareto}} F_2
\;=\; \mathrm{ParetoFilter}\Bigl(
\bigl\{ (c_1 + c_2,\; v_1 + v_2) : (c_1, v_1) \in F_1,\; (c_2, v_2) \in F_2 \bigr\}
\Bigr).
```

Two exact functoriality theorems hold:

1. **Strong monoidality without cross-border boundary coupling** ($\mathrm{BLM} = 0$,
   additive costs and additive utility such as [`MaxUtilityObjective`](@ref)):
   ```math
   \mathcal{P}(R_1) \oplus_{\mathrm{Pareto}} \mathcal{P}(R_2)
   \;=\; \mathcal{P}(R_1 \sqcup R_2).
   ```
   Pruning dominated plans locally within each region commutes identically with global
   Minkowski addition, so convolving regional frontiers reproduces the exact global MILP
   frontier without ever solving the joint MILP (`test/test_algebraic_laws.jl`, Law 3).
2. **Lax monoidality with cross-border boundary sharing** ($\mathrm{BLM} > 0$):
   Gluing along shared edges reduces boundary length by
   $2 \sum_{(i,k) \in \mathrm{shared}} b_{ik} x_{1,i} x_{2,k} \ge 0$, so every convolved
   point in $\mathcal{P}(R_1) \oplus_{\mathrm{Pareto}} \mathcal{P}(R_2)$ is dominated by
   (or equal to) a feasible point in $\mathcal{P}(R_1 \circ_{\mathrm{shared}} R_2)$. Thus
   `convolve_pareto_frontiers` induces a **lax symmetric monoidal structure map**
   $\mu_{R_1, R_2} : \mathcal{P}(R_1) \oplus_{\mathrm{Pareto}} \mathcal{P}(R_2) \preceq \mathcal{P}(R_1 \circ_{\mathrm{shared}} R_2)$,
   with the exact gap bounded by the shared-port interaction!

---

## 3. Conservation Targets and Budgets as a Symmetric Monoidal Resource Theory

A conservation planning problem can also be read as a **symmetric monoidal resource
theory** (Coecke, Fritz & Spekkens 2016) with acquisition cost $c \in \mathbb{R}_{\ge 0}$
as input resource and biodiversity feature achievement as output resource:

- **Deterministic linear coverage** ([`AbsoluteTarget`](@ref), [`RelativeTarget`](@ref)):
  features compose in the additive preordered commutative monoid
  $(\mathbb{R}_{\ge 0}^M, +, \mathbf{0}, \le)$:
  ```math
  R(x_1 \sqcup x_2) = R(x_1) + R(x_2).
  ```
- **Probabilistic persistence coverage** ([`ProbabilisticCoverageTarget`](@ref); Polasky
  et al. 2000; Camm et al. 2002): under conditionally independent site persistence
  probabilities $p_{ij} \in [0, 1]$, features compose in the **noisy-OR / independent-union
  commutative monoid** $([0, 1]^M, \star, \mathbf{0}, \le)$:
  ```math
  (p \star q)_j \;=\; 1 - (1 - p_j)(1 - q_j) \;=\; p_j + q_j - p_j q_j \;\le\; p_j + q_j.
  ```
  The map $\phi : ([0, 1), \star, 0, \le) \xrightarrow{\sim} ([0, \infty), +, 0, \le)$
  defined by $\phi(p) = -\log(1 - p)$ is an **order-preserving monoid isomorphism**:
  ```math
  \phi(p \star q) = -\log\bigl((1 - p)(1 - q)\bigr) = \phi(p) + \phi(q).
  ```
  This isomorphism is the categorical reason why exact MILP log-linearization in
  [`build_program`](@ref) is lossless, and the strict subadditivity $p \star q < p + q$
  for $p, q \in (0, 1)$ explains why naive expected-sum approximations systematically
  overestimate true species persistence.
- **Monotonicity of irreplaceability**: both analytical Ferrier irreplaceability
  ([`ferrier_irreplaceability`](@ref)) and exact replacement cost
  ([`replacement_cost_irreplaceability`](@ref)) measure resource slack relative to the
  target cone $\{r \in \mathbb{R}_{\ge 0}^M : r \ge T\}$: increasing a feature target $T_j$
  or locking out competing sites weakly increases essentiality and replacement cost.

---

## 4. Mapping Core Primitives to `CategoricalConservationPlanning.jl`

| `ConservationPlanning.jl` (Catlab-free core) | `CategoricalConservationPlanning.jl` (Catlab layer) |
|---|---|
| [`OpenConservationRegion`](@ref) | `StructuredCospan` / `DecoratedCospan` in $\mathbf{Cospan}(\mathbf{Graph})$ |
| [`glue_regions`](@ref) | Categorical `compose` / `oapply` via `UndirectedWiringDiagram` |
| Disjoint `glue_regions(r1, r2, [])` | Monoidal product `otimes` |
| [`BudgetFrontier`](@ref) | `CategoricalDecisionAnalysis.ParetoFrontValue` |
| [`convolve_pareto_frontiers`](@ref) | Lax monoidal structure map delegating to `CategoricalDecisionAnalysis.pareto_sum` |
| [`portfolio_decision_problem`](@ref) | Kleisli / decision-pipeline morphism into `CategoricalDecisionAnalysis` |
| `ResilienceCore.coarsening_bound` | Graded fidelity morphism (`with_error` / `fidelity_bound`) |
