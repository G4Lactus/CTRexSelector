# CTRexSelector refresh plan (2026-08-03)

Sync CTRexSelector with the work done in `~/Documents/C++/TRexSelector` (main),
`~/Documents/C++/TRexSelector-beyond` (`dev_beyond`), and
`~/Documents/C++/TRexSelector_Examples-beyond` since the last audit (2026-07-11,
which covered TRexSelector up to `5ad5425`).

Baseline at the time of writing: working tree = uncommitted seeding/λ₂ audit
(13 files, +441/−55); verified green: 108/108 C++ tests (release), 60/60 pytest.

---

## Phase 0 — Commit the audit work

- [x] Commit the uncommitted 2026-07-11 audit tree (64-bit `mix_seed64` seeding,
      `col_offset` prefix-stable HCONCAT, tie-seed wiring via
      `ExperimentRunner::setTieSeedBase`, GVS λ₂ working-scale conversion +
      scaling-mode invariance, Python bindings/stubs, ~155 lines of new tests).
      It has been sitting for three weeks; everything below builds on top of it.

## Phase 1 — Correctness fixes (port from TRexSelector main)

### 1.1 OpenMP exception propagation  (ref: `f645a54`) — small, crash bug

CTRex today: no try/catch in the parallel experiment loop
(`cpp/src/ctrex_selector_methods/ctrex_utils/ctrex_experiment_runner.hpp:167`)
nor in the GVS K-loop. Any throw (e.g. `pruneTiedDummies`' `logic_error`,
`bad_alloc`) → `std::terminate`, killing the process — **even in serial runs**
(an inactive `omp parallel if(false)` region still traps exceptions). From
Python this crashes the interpreter.

Port the reference pattern (identical at every site):
`std::exception_ptr first_error` + `std::atomic<bool> has_error`; loop body in
try/catch, catch stores `std::current_exception()` under a named
`omp critical`, remaining iterations drain via `continue`; rethrow **after**
the region. Sites in CTRex:

- [x] `ExperimentRunner` parallel loop (`ctrex_experiment_runner.hpp`) —
      done in `f7853b8`; fresh-solver construction extracted into a protected
      virtual `makeSolver(k)` seam along the way.
- [x] GVS: needs no wrapper of its own — CTRex GVS has no `runKExperiments`,
      it feeds the shared runner (checked: the only OpenMP sites in
      `ctrex_selector_methods/` are the runner, the DA correlation loop, and
      the normalizer).
- [x] Left unwrapped: DA correlation loop, normalizer loops (pure arithmetic
      on preallocated buffers, cannot throw)
- [x] Regression tests in `test_ctrex_experiment_runner.cpp`: throw
      propagates in parallel AND serial (inactive-region) paths, error-free
      experiments stay warm after a failure. Trigger: `ThrowingRunner` probe
      overriding `makeSolver` (CTRex has no dispatch layer to misconfigure).

### 1.2 PRIOR_GROUPS = constrained sub-clustering  (ref: `de982ee`) — DA correctness

CTRex today (`ctrex_da.cpp:311` `setupDA_PriorGroups`): prior labels are used
**directly** as neighbor sets, one rho level per label vector, optional
`rho_grid_labels`. That is the semantics the reference identified as broken:
inside a large prior group nearly every variable has a partner with
near-identical Phi, so the deflation penalty `delta = 2 − min|Phi_j − Phi_k|`
saturates uniformly and the shadow/active ranking is left invariant.

New semantics (4 stages, port from `trex_da.cpp:381-503` @ de982ee):

1. **Constraint partition** = finest common refinement over all supplied label
   levels (two vars share a constraint group iff same label on *every* level).
   Composite-key map → consecutive ids.
2. **Constrained HAC**: one dendrogram per constraint group (≥2 members) via a
   new `clusterColumns(cols)` helper — correlation distance (complex: `1−|ρ|`,
   Hermitian, already in `complex_moments.hpp`), configured linkage. Merges
   across group boundaries structurally impossible.
3. **rho grid**: `rho = 1 − height`, descending-height order, terminated by the
   conservative `rho = 1` singleton anchor (all neighborhoods empty → paper's
   Ψ = 1/2 penalty everywhere). Subsample to `hc_grid_length` by index.
   `use_BT_style = true`, `opt_point_BT = round(0.75·len) − 1` clamped, `kap = 0`.
4. **Per-rho neighborhoods**: cut each group dendrogram at `1 − rho`, clusters
   of size ≥ 2 → other members into `gr_j_list_[j][r]` (local→global mapping).

API changes:

- [x] Remove `rho_grid_labels` from `CTRexDAControlParameter` + its validation
      + Python bindings/stubs/tests.
- [x] Prior-group labels must be non-negative (new validation throw).
- [x] Linkage validation message covers PRIOR_GROUPS (CTRex validates the
      linkage unconditionally; kept that, updated the message).
- [x] Add `clusterColumns` protected helper (complex: sub-matrix +
      `correlationDistanceMatrix` + `hclust`, exact for pairwise distances).
- [x] Tests: existing PRIOR_GROUPS smoke updated to the new grid semantics;
      new structure guards (boundary containment + rho = 1 anchor, finest
      common refinement via group x parity levels, negative-label rejection)
      through a `DASetupProbe` exposing the now-protected setup machinery.
      Python test updated likewise. Grid subsampling reuses CTRex's
      `subsampleEven` (BT convention: grid may be SHORTER than
      hc_grid_length when heights are scarce — deliberate deviation from the
      reference's always-grid_len duplication).

### 1.3 CTLARS "no valid gamma" classification  (ref: `541bd88`) — trivial

CTRex today: the `gamma == max()` fallback at `ctlars_solver.cpp:352` is
completely **silent**. Port the classification (logging only, no numerical
change):

- [x] inactive set empty → `logInfo("Inactive set empty; taking terminal LS step.")`
      (benign: terminal least-squares step, expected on small designs)
- [x] candidates existed but every root filtered → `logWarning("No valid gamma
      among N inactive candidates; using fallback step.")` (genuine degeneracy)
- [x] fallback step `{Cmax / A_A_, a}` unchanged in both branches.

## Phase 2 — Sparse beta-path + streaming aggregation  (ref: `6c1a4be`, `e16bef2`, `bc9f6f9`)

Biggest mechanical rework. CTRex today: dense `MatrixXcd p_total × steps` path
per solver (`ctsolver_base.hpp:134`, geometric growth + trim), all K solvers
retained across the whole T-loop for warm starts, `collect()` copies each full
path once more before reducing. Complex entries cost 16 bytes — double the
real-valued case, so the memory argument is *stronger* for us.

### 2.1 Solver layer (`ctsolver_base`, `ctlars_solver`)

- [x] New value types (complex variants of the reference):
      `SparseBetaStep { std::vector<size_t> idx; std::vector<Complex> val; }`
      (cereal-serializable) and
      `SparseBetaPath { size_t p_total; std::vector<SparseBetaStep> steps;
      MatrixXcd dense() const; }`.
- [x] Delete `betaPath_` (dense), `ensureBetaPathCapacity()`,
      `trimBetaPathToRecordedSteps()`. Replace with running sparse state:
      `betaPathSparse_`, `beta_idx_`, `beta_val_`, `beta_pos_` (unordered_map,
      NOT serialized — rebuilt from `beta_idx_` in `load()`).
- [x] Port the seven-method mutation API: `initBetaPathStorage`, `runningBeta`,
      `runningBetaRef`, `removeRunningBeta`, `clearRunningBeta`,
      `setRunningBeta`, `recordBetaStep` (exactly once per recorded step, after
      all same-step mutations), plus `makeScaledSparsePath(pre_divisor)` —
      divide by `pre_divisor` FIRST, then de-normalize by `normsx_`/`normsd_`
      (order is load-bearing for bit-parity with the old accessors).
- [x] `getBetaPath()` (dense, by value) — **remove**; only accessor is
      `getBetaPathSparse()` (base impl `makeScaledSparsePath(1.0)`).
      Consumers that need a matrix call `.dense()` at the call site.
- [x] `getBeta(int step)` materializes one dense column from
      `betaPathSparse_[use_step]`.
- [x] `validateConnected()` drops the "betaPath rows == p_total" check.
- [x] CTLARS call sites: ctor init, `updateBetaPath` → running-beta writes +
      `recordBetaStep()`, rollback path in the empty-active-set branch.
- [x] Serialization round-trip test for the sparse path (cereal), warm-start
      continuation equality vs old behavior pinned BEFORE the switch (golden
      values from the current dense implementation on a fixed seed).
- [x] Port `fpc::quiet_nan()` into `fp_classify.hpp` (NaN through
      `static volatile uint64_t` + memcpy; `std::numeric_limits::quiet_NaN()`
      is unusable under `-ffast-math`). We already follow the no-NaN-sentinel
      rule; this gives a safe sentinel where one is genuinely needed.

### 2.2 Runner layer (`ctrex_experiment_runner.hpp`)

- [x] `ExperimentSummary { std::vector<std::vector<size_t>> selected; }`
      (drop the Screen-TRex-only beta capture fields — screening is out of
      scope for CTRex).
- [x] `summarizePath(SparseBetaPath bp, cfg)` **by value** (consumed on
      return): dummy_count per step from `idx >= p && |val| > eps`; for each
      t = 1..T_stop record original predictors at the first step reaching t.
- [x] `aggregateResults(summaries, cfg)` merges in k-order with the former FP
      addition order → `phi_T_mat`/`Phi` bit-identical to non-streaming.
- [x] **Decision (Fabian):** the reference now deliberately deviates from R —
      when no step reaches dummy count t, the experiment contributes *nothing*
      for that t. CTRex still has R's fallback-to-last-column with a warning.
      DECIDED (Fabian, 2026-08-03): adopt the reference deviation — harmonize with TRexSelector main, not ancient R behavior. Also adopted: >= t dummy matching and Phi = last column of phi_T_mat.
- [x] Solver retention: keep warm-start retention (in scope), but paths inside
      solvers are now sparse; the K dense-path copies disappear.
- [x] GVS `aggregateResults` consumes `SparseBetaPath` as well.
- [x] Python bindings: keep the numpy `getBetaPath` surface, densify inside the
      wrapper (reference approach); regenerate stubs.

## Phase 3 — Scope decisions (DECIDED with Fabian, 2026-08-03)

**No CD family (TCCD/TCENET/TCIENET), no Tikhonov selector for now.**
**All solver ports deferred: CTLARS remains the single solver, and all
methods are realized through it** (as GVS already does — cEN/cIEN via row
augmentation feeding CTLARS). The immediate work is instead: make sure all
mechanisms are correctly updated and the code is polished.

### 3.1 Future solver-family roadmap (deferred — notes for when it opens)

Desired family when the time comes: CTLASSO, CTENET, CTIENET, CTOMP
(references: tlasso_solver, tenet_solver(+_AUG), tienet_solver(+_AUG),
tomp_solver in TRexSelector main).

- Base-class machinery those solvers will need: Cholesky DOWNdate (Givens)
  for LASSO drops, drop-action recording, cycling detection, per-solver
  getBetaPathSparse override with pre_divisor (d2 for the EN family), refit
  path via setRunningBeta (OMP). removeRunningBeta/setRunningBeta are
  already ported (unused by CTLARS).
- Solver dispatch layer (the runner hardcodes CTLARS in makeSolver):
  SolverTypeForCTRex enum + dispatch + selector control parameter +
  isGreedySolver classification.
- Exchangeable tie-breaking (ref 65c19ff): required by CTOMP — greedy
  winner-take-all breaks the DA deflation without it. Complex band decision
  needed (|corr| ranking, Hermitian dot in the distance term).
- OPEN MATH DECISION (Fabian, before CTLASSO): complex LASSO drop
  condition — a complex coefficient path beta_j + gamma*w_j generically
  never crosses zero exactly (the modulus has a positive minimum along the
  ray). Options: (a) modulus-threshold drop at the minimizing gamma,
  (b) drop at the real-part zero crossing of the phase-aligned coefficient,
  (c) structural port of the reference tlasso rule with a documented
  complex analogue. No complex reference exists (R ctlars deliberately has
  no drop machinery).
- Port order when opened: mechanics/dispatch -> CTLASSO -> CTENET ->
  CTIENET -> CTOMP (+ tie-break) -> GVS solver axes wiring.
- lambda2 tuners (ienet_cv_ccd / tikhonov_cv_svd) deferred with CD/Tikhonov;
  the tuner critique may still apply to our GVS oracles — cheap evaluation
  stays on the list.

### 3.2 Mechanics correctness + polish (ACTIVE)

- [x] Audit DONE (2026-08-03, two independent review agents): port-fidelity
      review vs the reference found ZERO confirmed deviations across all six
      ported areas (64-bit seeding, exception propagation, PRIOR_GROUPS,
      gamma classification, sparse path + streaming aggregation, quiet_nan)
      including the warm-start/GVS interactions. One observation acted on:
      WardD2 linkage now REJECTED for DA BT/PRIOR_GROUPS (Ward heights are
      not correlation distances, rho = 1 - height would leave [0, 1]; GVS
      keeps WardD2 — R-faithful for its fixed-height cut). Noted, no action:
      per-run sparse-path copy (parity with reference, perf only); `long`
      seed is 32-bit on LLP64 (reference has the same limitation); stale
      gitignored cpp/install tree (regenerate on demand).
- [x] Polish pass applied (12 findings from the polish review): stale
      rho_thresh doc, include hygiene (limits/cstdint/complex added, fstream/
      logger removed), dead numDummies() accessor removed, allFinite gains
      [[nodiscard]] noexcept, getResiduals drops wrong noexcept, dummygen
      file doc updated to scaling modes, demo seed no longer truncated to
      32 bit, GVS rng param-name drift + two-step scaling one-lined.
      Deferred as RISKY: consolidating the duplicated grouped-design test
      generator (would change seeded draws; needs a re-verification pass).
- [x] gtest discovery at ctest time (`DISCOVERY_MODE PRE_TEST`, ref
      `ed4e6f9`) in `cpp/tests/CMakeLists.txt` — done, verified.

## Phase 4 — Examples repo: `CTRex_Examples`

Location (Fabian, 2026-08-03): `/Users/fabianscheidt/Documents/C++/CTRex_Examples`.
STARTED 2026-08-03 (first commit 4d29d71): install prefix regenerated
(sparse API verified in the installed headers), repo scaffolded (README,
LIBRARY_TARGET.txt pinning CTRexSelector main 08be683, cpp CMake project
with add_demo_target + presets, Python tree), and the first vertical slice
demo_ctrex_01_single_run lands in BOTH legs with committed outputs.
Directive (Fabian): demos are REWORKED for the complex field, not copied —
CN designs, phase-coded coefficients (generalizing +-1 signs), SNR via
E|X beta|^2, Hermitian correlation semantics. Sizes may be adapted where
complex FLOP cost (~4x) hurts interactivity (low-dim scenario 1000x500
instead of 5000x1000, documented in the demo README).

Modeled on `TRexSelector_Examples-beyond` (53 demos, per-demo folder layout,
shared plotters, MC harness, overnight runners; validated-against pinning via
`LIBRARY_TARGET.txt`). CTRex today has 2 demo files and **no GVS demo**.

Target shape: `cpp/` + `Python/` only (no R — CTRex has no R package; R is
also the least-synced tree in the reference repo). ~29 of the 53 reference
demos are in scope:

| Suite        | Demos in scope | Notes                                                                                                  |
|--------------|----------------|--------------------------------------------------------------------------------------------------------|
| ctrex (core) | 5              | single run, MC fixed/variable support, L-loop strategies, dummy distributions                          |
| ctrex_da     | 8              | AR(1), BT blocks, heavy-tailed, PRIOR_GROUPS, NN, EQUI                                                 |
| ctrex_gvs    | 8              | Hastie blocks, scattered, mixed/traps, ARMA, HAC-vs-oracle                                             |
| ml_methods   | 7              | scaler, pca, svd, ridge, ridge-CV, enet-CV, HAC                                                        |
| ctsolvers    | 1              | CTLARS 4-part demo (early stop, external normalization, serialization/warm start; drop the mmap part)  |

Transfers nearly verbatim: folder convention (README with DGP math +
correlation heatmap + results table, `simulation_results/{data,plots}`), tidy
CSV schema `solver,metric,snr,value`, per-suite plotters shared C++/Python,
seed-space convention (DGP = trial_seed, support +500k, coefs +600k, selector
seed −1 for valid MC FDR), `TREX_NUM_WORKERS` budget, `_overnight_lib.sh`
reaping logic, `add_demo_target` CMake macro with `DEMO_OUTPUT_DIR`.

Needs complex redesign:

- DGPs: circularly-symmetric complex normal (properness decision), complex
  AR/ARMA innovations, SNR via `E|Xβ|²`.
- Correlation heatmaps: Hermitian covariance; magnitude/phase or
  real/imag two-panel rendering.
- Dummy-distribution catalogue: complex families (CN, circular-uniform,
  complex Rademacher/QPSK, uniform on the complex sphere) — only worth a demo
  if the library exposes them (today: ComplexGaussian, ComplexCircularUniform).
- Complex amplitude/phase formatting in printed tables.

- [ ] Decision (Fabian): build now, or after Phases 1–2 land? __________
- [ ] Start small: repo scaffold + `LIBRARY_TARGET.txt` + one suite
      (suggestion: ctrex core 01–03) before mass-porting.

## Watch list (no action)

- **`dev_beyond` fork** is ~6,900 committed lines ahead of main plus ~600
  uncommitted: two new experimental selector families — `trex_sd`
  (SD/SD2 TLARS/TOMP/TAFS + calibration) and `trex_vd` (VD-LARS/OMP/AFS incl.
  a logistic variant). No demos yet, actively moving. Track; do not port.
- Memmap, screening, SPCA, PERMUTATION strategies: remain permanently out of
  CTRex scope (original design decision).
- Dynamic tree cut: permanently dropped (2026-07-06 directive) — do not revisit.

## Suggested execution order

1. Phase 0 (commit) — immediately.
2. Phase 1.1 (exceptions) → 1.2 (PRIOR_GROUPS) → 1.3 (gamma logging), each
   with tests, one commit per item.
3. Phase 2 (sparse path) as one coherent branch; pin golden values from the
   dense implementation first.
4. Phase 3 decisions with Fabian, then whichever items are approved
   (3.3 evaluation is cheap and can run early).
5. Phase 4 examples repo, once the library surface has settled.
