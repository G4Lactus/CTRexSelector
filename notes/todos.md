# CTRexSelector — open points (refreshed 2026-08-17)

Open work only; completed phases live in git history
(`notes/todo_refresh_plan.md` @ 77b13f1 holds the full 2026-08-03 plan with
its execution record). Baseline: c023909, 168/168 C++ debug+release,
66 pytest, both packages rebuilt and locally installed.

---

## 1. Center/scaling policy audit (2026-08-17) — DONE, resolved same day

Question: do the selector's center/scaling policies communicate correctly to
the terminating solvers inside CTRex / DA / GVS calls? (Solver-side
centering/scaling as an on-demand option is fine — Fabian.)

**Verified clean:** the runner's `makeSolver` is the ONLY solver
construction site in all three selector paths and hardwires
`normalize=false` — solvers never re-center/re-scale selector data, and the
solver-side preprocessing layer is unreachable from selector calls (the old
Q1 "back door" does not exist). Core routes X/y/dummies through one
`(ctrl.center, ctrl.scaling_mode)` policy; DA clusters on raw coherence at
both sites; GVS dummy covariance tracks the working scale, and its
unconditional center-only dummy convention is correct under both
`ctrl.center` settings.

**Found + fixed (DECIDED Fabian, 2026-08-17): `ScalingMode::NONE` now
carries an explicit unit-L2 contract.** Previously NONE was silently lumped
with ZSCORE (raw CN(0,1) dummy scale; GVS EnetCCD λ₂ `scale_adjust = n−1`),
so a unit-L2-prescaled design got ~sqrt(n)-long dummies and a (n−1)×-off
λ₂. Now: base-path dummies follow the unit-L2 standard under NONE (honoring
`ctrl.center`); GVS λ₂ handles the three modes explicitly with NONE = L2
working scale; `normalizeX` warns once when NONE columns stray from unit-L2
(band [0.25, 4]) and keeps the dead-predictor warning active; docs state
the contract (normalizer enum, GVS `lambda_2`, solver_preprocessing bypass
note, Python bindings + regenerated stubs). Bit-parity pinned by two new
tests: NONE-on-unit-L2 ≡ L2 for the core path and for GVS (both λ oracles).
170/170 C++ debug+release, 66 pytest.

## 2. Library — next (Fabian-approved order)

- [ ] CTIKNET complex port + CV-methods check. Fold in the parked numerics
      observation: rank-bound endgames can produce ~1e14 betas on
      degenerate seeds in both native and AUG (revisit with the CTIKNET
      package).
- [ ] λ₂ tuner evaluation (cheap): the ienet_cv_ccd / tikhonov_cv_svd
      critique may apply to our GVS oracles; demo_ctrex_gvs_01 already
      shows the oracle matters (EnetCCD_1SE/min lift TPP 0.74 → 1.00 vs
      RidgeCV_1SE).

Deferred backlog: CTGP/CTMP/CTAFS greedy siblings; duplicated test-DGP
consolidation (RISKY — changes seeded draws, needs re-baselining); upstream
int64 seed widening.

## 3. Examples repo (`CTRex_Examples`)

- [ ] Demo-side cleanup after c023909: remove the OMP_STACKSIZE workaround
      + wrong stack-overflow comment from demo 07; optional prior_groups
      oracle variant; re-run demos 02/03/07 (demo 02's committed results
      include CTENET_AUG in a roster the reference's plain suite avoids;
      demo 07's committed GVS results are garbage); bump LIBRARY_TARGET to
      c023909.
- [ ] cpp-leg GVS/DA suites: DGP headers (`ctrex_gvs_dgps.hpp` /
      `dgp_generators.hpp` mirroring the Python complexification contract),
      sim-common headers, cpp demo 01 twins.
- [ ] Remaining demos in reference order: gvs 02–08 (scattered, mixed,
      rotation traps, t3, AR(1)/ARMA blocks, block bench — the old scaffold
      note is STALE: GVS now has `prior_groups` Route 1 and `cv_seed`, so
      demo 08's oracle comparison is unblocked); da 02–08 (BT designs,
      da 06 PRIOR_GROUPS on the constrained-sub-clustering semantics,
      da 07 NN, da 08 EQUI).
- [ ] Later, cheap: ml_methods suite (7 demos); ctsolvers demo_cts_01
      (CT-LARS 4-part, mmap part dropped); overnight-runner scripts once
      suites grow; correlation heatmaps embedded in suite READMEs (re-sync
      exemplar params with each demo's DGP call when the demo lands).

Reference-scope: ~29 of 53 reference demos in scope (cpp + Python, no R).
ctrex core 5/5 DONE; gvs 1/8, da 1/8 done; ml_methods 0/7, ctsolvers 0/1.

## Watch list (no action)

- **`dev_beyond` fork**: two experimental selector families (`trex_sd`,
  `trex_vd`), ~7,500 lines ahead, actively moving. Track; do not port.
- Memmap, screening, SPCA, PERMUTATION strategies: permanently out of
  scope. Dynamic tree cut: permanently dropped — do not revisit.
