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

### 3.1 Solver family — DONE (2026-08-15, 11 commits 79d6aae..b6054c4)

Roster (Fabian's scope): CTLARS, CTLASSO, CTENET (+CTENET_AUG),
CTIENET (+CTIENET_AUG), CTOMP. NO CD/TCD family, no Tikhonov (ignore all
TCD* developments — Fabian, plan approval).

Decisions and findings of the port:

- Complex LASSO drop rule (Fabian): MODULUS MINIMUM —
  z_i = -Re(conj(w_i) beta_i)/|w_i|^2, candidate window (eps, gamma_hat);
  reduces EXACTLY to the real -beta/w. No extra threshold.
- REFERENCE-FAITHFUL WART kept (Fabian's decision; FLAG UPSTREAM to the
  real TRexSelector): at a drop breakpoint the dropped variable's
  correlation is still exactly at the equicorrelation level, so TLASSO
  immediately re-adds it next step and the re-entered coefficient can ride
  a non-lasso branch (sign(beta) != sign(c) for many steps; the z = 0
  crossing is filtered by z > eps). Verified BIT-IDENTICAL between our
  CTLASSO (real-degenerate) and the reference TLASSO; it explains the
  reference's own validation divergence (0.24-0.47) from CRAN tlars on
  drop-heavy SPCA data — R-lars semantics treat a drop as its own
  breakpoint (move along the reduced active set, no add). Our KKT test
  exempts exactly this branch; everything else strict.
  SUPERSEDED 2026-08-15 (drop-recovery round): the wart was FIXED, not
  kept — R-lars drop-breakpoint semantics adopted upstream
  (TRexSelector-beyond ffcfd62 + 13d84a8, all five validation rows at
  machine precision vs CRAN tlars) and mirrored here (eaa67bd); the KKT
  exemptions were REMOVED, the oracles gate strictly. The CTIENET
  rank-bound saturation branch (upstream 4af971a) followed in c023909.
- Test oracles (no R needed — Fabian's choice after the SPCA rdump
  fixtures proved unusable, the reference validator fails its own gates):
  LASSO-KKT self-check on real-degenerate data (equicorrelation + sign
  alignment), EN-KKT via the equivalent augmented lasso, native-vs-AUG
  machine precision (<1e-10) for BOTH EN and IEN, brute-force OMP oracle,
  DA occurrence-spread test for the tie-break.
- COMPLEX-ONLY consistency fix (found by the IEN equivalence oracle):
  complex drops zero nonzero-modulus coefficients whose phantom stays in
  the never-adjusted residual; CTIENET's sigma refresh rebuild keeps it
  via a per-group drop-offset accumulator fed by the new dormant
  onCoefficientDropped hook (exactly zero in real arithmetic).
- Dispatch = FRESH-CONSTRUCTION FACTORY only (runner owns warm starts);
  setTieSeed/setExchangeableTie applied on the CONCRETE type (AUG wrappers
  shadow setTieSeed non-virtually to forward to their inner solver).
- Exchangeable tie-break band: phase-blind |x_j^H x_k| modulus
  (generalizing the reference's sign-blind |dot|); dummy picks never
  randomized. Stagnation stop: optional<bool> AUTO via isGreedySolver.
- GVS on the solver-encapsulated architecture: plain X + CENTER-ONLY dummy
  blocks (realized norms kept — the missed eee2584 convention), en_solver /
  ien_solver knobs, flat prior_groups Route 1, buildAugmentedBase deleted.
  ALL pre-existing GVS tests passed UNCHANGED (incl. ScalingModeParity).
- Python: full family bound (lars_based + new omp_based submodule),
  dispatch surface + stagnation fields, GVS knobs incl. the previously
  unbound cv_seed; stubs regenerated. 161/161 C++ debug+release, 66 pytest.

Still deferred: CTGP/CTMP/CTAFS greedy siblings, lambda2 tuner evaluation
(ienet_cv_ccd / tikhonov_cv_svd critique may still apply to our GVS
oracles — cheap evaluation stays on the list).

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

### 3.3 New-land round — demo-07 root cause (DONE 2026-08-17, commit c023909)

DIRECTION CHANGE (Fabian): the old R code is left behind; design decisions
are made on their own merits from here on. Triggered by the demo-07 GVS
crash, whose root cause was NOT a stack overflow (the OMP_STACKSIZE
diagnosis in the demo was wrong): constant theta=0 steering atom ->
default centering zeroed it in place -> complexCorrelation 0/0 -> NaN
row+column in the coherence distance -> hclust NN-chain nn = -1 ->
(size_t)-1 wrap indexing -> wild SIGBUS/SEGV. A second independent bug
made surviving trials hang: the GVS cluster-Cholesky ridge retry starts at
1e-12 * maxCoeff(diag) = exactly 0 for an all-zero cluster covariance and
never grows.

- CENTERING IS A MODEL STATEMENT (intercept absorption), not data hygiene:
  `CTRexControlParameter::center`, default OFF (sensing designs have no
  intercept; centering annihilates constant atoms); X and y follow the
  same switch. `ScalingMode::NONE` added. normalizeX/normalizeMatrix
  replace centerAndNormalize*; the near-zero-scale warning always fires.
  Upstream-preprocessed data: the caller's matrix IS the design — a column
  killed by the user's own centering warns at construction, throws loudly
  at the GVS clustering guard, and is silently unselectable in plain CTRex.
- GVS + DA cluster on the RAW column directions via base
  `rawCoherenceDistanceMatrix()` (full + subset): rank-2 Gram correction
  from stored means/scales,
  `raw(i,j) = s_i s_j G_ij + s_i conj(c_i) m_j + s_j conj(m_i) c_j + n conj(m_i) m_j`
  — no raw-matrix copy (Fabian rejected the copy for huge data);
  correction vanishes with means = 0.
  Cluster labels invariant to ctrl.center (tested).
- Loud guards (fp_classify bit-based, fast-math-consumer-proof):
  complexCorrelation throws on non-finite/(near-)zero variance (relative
  1e-12 floor); hclust rejects non-finite distances; GVS ridge floor.
- Build: -ffast-math / /fp:fast REMOVED (Fabian's flag policy — hard IEEE
  breaking not necessary; Release = -O3 -funroll-loops [+ -march=native
  non-portable]). fpc:: stays mandatory in HEADERS (consumers may still
  compile them with fast-math — the examples currently do).
- CTIENET rank-bound saturation branch (upstream 4af971a) + test. Test
  findings: the complex equi-correlation invariant holds only UP TO THE
  FIRST DROP (complex drops zero a nonzero-modulus coefficient — the fit
  jumps; inherent, unlike real zero-crossing drops); native-vs-AUG parity
  fp-diverges in collinear-cascade regimes (do not assert at the bound);
  rank-bound endgames can produce ~1e14 betas on degenerate seeds in BOTH
  native and AUG (pre-existing numerics observation, revisit with the
  CTIKNET package).
- 168/168 debug+release (7 new tests); demo-07 first GVS cell verified
  fixed (crash/hang -> 20 trials / 1.5 s). Both packages rebuilt from
  scratch on c023909; cpp installed via local-install (portable) preset;
  Python editable + fresh wheel, 66 pytest.
- Upstream communication: TRexSelector-beyond "TODO before main merge.txt"
  4.14 + `notes/to_communicate_to_TRexBeyond.txt` (implementation detail
  for the port).

NEXT (Fabian-approved order): (1) CTIKNET complex port + CV-methods check;
(2) demo side — remove the OMP_STACKSIZE workaround + wrong comment from
demo 07, optional prior_groups oracle variant, re-run demos 02/03/07,
bump LIBRARY_TARGET to c023909 (demo 02's committed results include
CTENET_AUG in a roster the reference's plain suite avoids; demo 07's
committed GVS results are garbage).

## Phase 4 — Examples repo: `CTRex_Examples`

Location (Fabian, 2026-08-03): `/Users/fabianscheidt/Documents/C++/CTRex_Examples`
(own git repo, branch main). Directive (Fabian): demos are REWORKED for the
complex field, not copied — CN designs, phase-coded coefficients
`exp(i pi k/3)` (generalizing +-1 signs), SNR via `E|X beta|^2`, Hermitian
correlation semantics. Sizes adapted where complex FLOP cost (~4x) hurts
interactivity (150x300 for the reference's 300x1000; documented per demo).

### Status (2026-08-03): plain ctrex suite COMPLETE (demos 01–05, both legs)

- [x] Step 0: `CTRexSelector/cpp/install` prefix regenerated; sparse API
      verified in the installed headers.
- [x] Scaffold (4d29d71): README, `LIBRARY_TARGET.txt` (pins CTRexSelector
      main 08be683 + install commands), `.gitignore`, cpp CMake project
      (find_package consumer, `add_demo_target` + DEMO_OUTPUT_DIR, presets
      defaulting CMAKE_PREFIX_PATH to `../../CTRexSelector/cpp/install`,
      `.clangd`), Python tree, repo-root `.venv` (matplotlib, pandas,
      editable ctrex package).
- [x] MC infrastructure (6e3cec6): `ctrex_sim_common.py` (seed spaces
      DGP=trial_seed / support +500k / coefs +600k / selector seed −1;
      spawn-context pool, 6-worker cap = cpp `omp_set_num_threads(6)`,
      1 OpenMP thread per worker), `dgp_ccg_snr.py` (X-then-noise
      single-stream contract, ddof=1 SNR), shared plotter
      `ctrex_plt_utils.py` (byte-identical copies in both trees; tidy CSV
      `solver,metric,snr,value`), cpp `run_mc_trials`/`save_mc_results`
      (noise via `generate_dummies col_offset=p` — injective seed domain).
- [x] demo_ctrex_01_single_run (4d29d71): high-dim 150x300 + low-dim
      1000x500; C++ exact recovery both scenarios; Python low-dim draw
      FDP 0.25 documented as the FDR-is-an-expectation teaching point.
- [x] demo_ctrex_02_mc_sim_fixed_support (6e3cec6): series = dummy families
      CN-Gaussian vs Circ-Uniform (single-solver library — replaces the
      reference's 14-solver sweep). FDR under target everywhere; TPR
      transition by SNR ~1; families indistinguishable.
- [x] demo_ctrex_03_mc_sim_variable_support (96a8d8e): per-trial support,
      21-point SNR grid, HCONCAT, AvgL/AvgT rows. Full TPR sigmoid; avg L
      peaks ~7.5 at SNR 0.3 and settles ~2 (calibration effort follows
      difficulty).
- [x] demo_ctrex_04_mc_sim_lloop_strategies (0b37f91): STANDARD-10 /
      HCONCAT-10 vs SKIPL-5/10/20. FINDING: L-calibration buys the FDR
      safety margin — pinned L erodes it (SKIPL-20 touches the target,
      T_stop ~70) for marginal transition TPR gain; STANDARD == HCONCAT
      statistically.
- [x] demo_ctrex_05_mc_sim_fdr_calibration (0b37f91): REWORKED topic — the
      reference's 12-family dummy catalogue is real-specific and our two
      complex families already serve as the 02/03 series; instead tFDR
      sweep {0.05, 0.10, 0.20}. FINDING: realized FDR scales
      proportionally at ~half the target across the grid; TPR at SNR 0.5:
      0.53 -> 0.70 -> 0.82. Plot script passes `--tfdr 0` (per-series
      targets).

All MC demos: 200 trials/cell, committed CSV/TXT results + PNG/PDF figures
in both legs, per-demo README with findings; cross-leg parity is
protocol-level, not bit-level (numpy vs mix_seed64 streams).

### Next: ctrex_gvs and ctrex_da suites (Fabian's directive)

Infrastructure (Python leg DONE, CTRex_Examples `b93b96a`):

- [x] Complex grouped/correlated DGP generators: `ctrex_da/dgp_generators.py`
      + `ctrex_gvs/ctrex_gvs_dgps.py` (8+8 reference DGPs). Uniform
      complexification contract: CN(0,1) innovations (chi-squared scale
      mixture for heavy tails) composed with a deterministic per-column
      phase rotation `X -> X diag(e^{i theta_j})` — a diagonal unitary
      congruence, so |corr| matches the real reference EXACTLY (what DA/GVS
      consume via 1 - |rho|) while arg(corr_{jk}) = theta_k - theta_j
      carries genuine phase structure (linear gradient per lag for
      AR/NN/ARMA, full circle per group for factor copies, faithful pi flip
      for the traps). Active coefficients compensate the rotation
      (beta ~ e^{-i theta_j}) so signal coherence/difficulty match the real
      reference; GVS adds the per-group phase code e^{i pi g/3} (group
      analogue of the core exp(i pi k/3)). 36 numeric checks green
      (|rho|/phase structure, unit variances, coherent signal variance
      within 3% of the real analogue, heavy-tail kurtosis, block layout).
- [x] Correlation-heatmap plotter `corr_plt_utils.py`: Hermitian correlation
      rho_jk = E[conj(x_j) x_k]/(s_j s_k), natural order. RENDERING DECIDED
      (Fabian, 2026-08-03): default single |rho| magnitude panel (the
      algorithmic view), `--phase` flag adds an arg(rho) panel (cyclic
      colormap, masked at |rho| < 0.1). Per-suite generate_corr_plots.sh
      (ctrex/ctrex_da/ctrex_gvs) commit both `KEY.png` and `KEY_phase.png`
      (33 images). Exemplar params = generator defaults for now — re-sync
      with each demo's DGP call when the demo lands.
- [x] Python-leg suite scaffolds (CTRex_Examples `079427b`):
      `gvs_sim_common.py` (cEN/cIEN via CT-LARS row augmentation replaces
      the TENET/TENET_AUG/TIENET_AUG triple; lambda oracles RidgeCV_1SE /
      EnetCCD_1SE / EnetCCD_min; linkages Single/Complete/Average/WardD2 —
      the four the complex library exposes; selector seed -1, documented
      deviation from the reference GVS trial-seed convention),
      `da_sim_common.py` (CTLARS-only solver rows, descriptor shape kept
      for the solver-family port; DA/base runners; grid, gap-x-rho, and
      two-support writers), suite plotters adapted (cEN/cIEN order).
      NOTE: CTRexGVSControlParameter has no prior_groups/cv_seed — the
      reference's GVS block-benchmark oracle comparison (demo 08) will
      need rethinking (DA PRIOR_GROUPS route or a library extension).
- [x] demo_ctrex_gvs_01 (Hastie, 150x300, 3 phase-rotated groups of 30,
      200 MC/cell): FDR under target except cEN's rho=0.99 column
      (0.115-0.124 at n=150); TPR rises with rho; cIEN collapses at
      rho=0.99 like the reference TIENET_AUG. FINDING (new vs the real
      reference): the lambda_2 oracle matters — EnetCCD_1SE/min lift TPP
      0.74 -> 1.00 at unchanged (cEN) or much lower (cIEN 0.084 -> 0.017)
      FDP vs the RidgeCV_1SE default. Feeds the lambda2-tuner-evaluation
      backlog item. Linkage-insensitive (all four identical).
- [x] demo_ctrex_da_01 (complex AR(1) pole rho e^{i pi/4}, 150x300, s=10,
      tFDR=0.2, 200 MC/cell): base CTRex FDR climbs 0.12 -> 0.63 with rho
      (violates from rho >= 0.5); DA+AR1 holds <= 0.09 flat. kappa
      boundary ceil(log 0.02/log rho) predicts the TPP collapse exactly
      (gap <= kappa -> TPP ~ 0); Avg T ~ 62 at rho=0.9. Gap grid capped
      at p/s = 30 (reference gaps 50/100 do not fit p=300).
- [ ] cpp-leg GVS/DA suites: DGP headers (`ctrex_gvs_dgps.hpp` /
      `dgp_generators.hpp` mirroring the Python complexification
      contract), sim-common headers, cpp demo 01 twins.
- [ ] Remaining demos in reference order: gvs 02-08 (scattered, mixed,
      rotation traps, t3, AR(1)/ARMA blocks, block bench — pending the
      prior-groups note above); da 02-08 (BT designs, da 06 PRIOR_GROUPS
      on the constrained-sub-clustering semantics, da 07 NN, da 08 EQUI).
- [ ] Later, cheap: ml_methods suite (7 demos), ctsolvers demo_cts_01
      (CT-LARS 4-part, mmap part dropped); overnight-runner scripts once
      suites grow; correlation heatmaps embedded in the suite READMEs.

Reference-scope table (for orientation; ~29 of 53 reference demos in scope,
cpp + Python only, no R):

| Suite        | In scope | Status                                        |
|--------------|----------|-----------------------------------------------|
| ctrex (core) | 5        | DONE (01–05; 05 topic reworked to tFDR sweep) |
| ctrex_gvs    | 8        | next                                          |
| ctrex_da     | 8        | next                                          |
| ml_methods   | 7        | later                                         |
| ctsolvers    | 1        | later                                         |

## Watch list (no action)

- **`dev_beyond` fork** is ~6,900 committed lines ahead of main plus ~600
  uncommitted: two new experimental selector families — `trex_sd`
  (SD/SD2 TLARS/TOMP/TAFS + calibration) and `trex_vd` (VD-LARS/OMP/AFS incl.
  a logistic variant). No demos yet, actively moving. Track; do not port.
- Memmap, screening, SPCA, PERMUTATION strategies: remain permanently out of
  CTRex scope (original design decision).
- Dynamic tree cut: permanently dropped (2026-07-06 directive) — do not revisit.

## Execution record

Phases 0–3 completed 2026-08-03 (library repo): audit committed as three
bisectable commits; exception propagation, PRIOR_GROUPS sub-clustering,
gamma classification; sparse beta-path + streaming aggregation (goldens
verified); mechanics audit (zero port deviations) + polish + WardD2
rejection for DA. Phase 4 in progress (CTRex_Examples repo): plain ctrex
suite done, GVS/DA suites next — see the Phase 4 status section above.
Deferred backlog: solver family (§3.1 roadmap incl. the complex-LASSO drop
question), λ₂ tuner evaluation, duplicated test-DGP consolidation
(RISKY, needs re-baselining), upstream int64 seed widening.

Solver family completed 2026-08-15 (§3.1, 11 commits) and drop-recovery
semantics adopted same day (eaa67bd, mirroring upstream ffcfd62 + 13d84a8
— the §3.1 TLASSO wart was fixed everywhere, not kept). New-land round
completed 2026-08-17 (§3.3, c023909): demo-07 root cause (centering /
NaN coherence / ridge-loop hang), opt-in centering + ScalingMode::NONE,
raw-direction clustering via the rank-2 Gram correction, loud NaN guards,
-ffast-math dropped, CTIENET rank-bound saturation branch. 168/168
debug+release, both packages rebuilt from scratch and locally installed.
Next: CTIKNET port + CV-methods check, then the demo-side cleanup
(§3.3 NEXT list).
