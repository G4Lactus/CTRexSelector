# CTRexSelector — open points (refreshed 2026-08-17)

Open work only; completed phases live in git history
(`notes/todo_refresh_plan.md` @ 77b13f1 holds the full 2026-08-03 plan with
its execution record; center/scaling audit + ScalingMode::NONE unit-L2
contract = 06b2c63; λ₂ CV audit + complex ienet_cv_ccd tuner + AUTO track
default = a149531; white dummies always centered — reference convention,
ctrl.center = X/y-only intercept statement — = the commit after a149531).
Baseline: 182/182 C++ debug+release, 69 pytest, cpp install prefix + Python
editable current.

---

## 1. Library — next (Fabian-approved order)

- [ ] Rename the Python package: CTRexSelectorNeo → CTRexSelector, and
      drop the "Neo" appendix from ALL internal callings (import package
      ctrex_selector_neo → ctrex_selector, source dir, pyproject/dist
      name, bindings, stubs, tests, notes). Rationale (Fabian,
      2026-08-17): the "Neo" suffix is a flag of the real-valued
      TRexSelector software to distinguish its new package from
      already-installed ones — the complex package has no such collision.
      Downstream on execution: CTRex_Examples imports + both venv
      reinstalls (library + Examples) + the LIBRARY_TARGET install
      instructions. Best done BEFORE the new Examples suites land, to
      avoid import churn in fresh demo code.
- [ ] λ₂ oracle EVALUATION on the demo side (Examples repo work):
      demo_ctrex_gvs_01 showed the oracle matters (EnetCCD_1SE/min lift
      TPP 0.74 → 1.00 vs RidgeCV_1SE); rerun the GVS suite under the new
      AUTO defaults and compare IenetCCD vs EnetCCD on the cIEN track
      (demo-08 block bench is the designed vehicle; diagnostics exposed
      via getLambda2CVDiagnostics).

Deferred backlog: CTGP/CTMP/CTAFS greedy siblings; duplicated test-DGP
consolidation (RISKY — changes seeded draws, needs re-baselining); upstream
int64 seed widening.

## 2. Examples repo (`CTRex_Examples`)

- [ ] Demo-side cleanup after c023909: remove the OMP_STACKSIZE workaround
      + wrong stack-overflow comment from demo 07; optional prior_groups
      oracle variant; re-run demos 02/03/07 (demo 02's committed results
      include CTENET_AUG in a roster the reference's plain suite avoids;
      demo 07's committed GVS results are garbage); bump LIBRARY_TARGET to
      cd6043f (last library-code commit; install prefix regenerated on it
      2026-08-17; NOTE: white dummies are now always centered, so committed
      base-path demo results shift by the O(1/sqrt(n)) correction on
      re-run — expected, not a regression).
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

## 3. Last on the list (DECIDED Fabian, 2026-08-17: deferred behind Examples)

- [ ] CTIKNET complex port + CV-methods check — general Hermitian PSD K
      penalty (banded/Laplacian smoothness priors; K = I ≡ cEN,
      group-K ≡ GVS-cIEN as anchor oracles), realized via the LARS row
      augmentation [X; sqrt(λ₂)·Γ] (no CD family). The general-K mode of
      ComplexIenetCV (a149531) is ready as its λ₂ tuner; evaluate
      tikhonov_cv_svd only if the n > p regime matters there. Fold in the
      parked numerics observation: rank-bound endgames can produce ~1e14
      betas on degenerate seeds in both native and AUG (a PD K regularizes
      exactly those endgames). Nothing depends on it — pick up when an
      application asks for non-group structure priors.

## Watch list (no action)

- **`dev_beyond` fork**: two experimental selector families (`trex_sd`,
  `trex_vd`), ~7,500 lines ahead, actively moving. Track; do not port.
- Memmap, screening, SPCA, PERMUTATION strategies: permanently out of
  scope. Dynamic tree cut: permanently dropped — do not revisit.
