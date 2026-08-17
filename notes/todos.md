# CTRexSelector — open points (refreshed 2026-08-17)

Open work only; completed phases live in git history
(`notes/todo_refresh_plan.md` @ 77b13f1 holds the full 2026-08-03 plan with
its execution record; the center/scaling audit + ScalingMode::NONE unit-L2
contract landed as 06b2c63). Baseline: 06b2c63, 170/170 C++ debug+release,
66 pytest, both packages rebuilt and locally installed.

---

## 1. Library — next (Fabian-approved order)

λ₂ cross-validation check — DONE 2026-08-17. Audit: ComplexEnetCV is
glmnet-faithful (fold-SEM 1SE, correct complex adaptations, p/2 +
working-scale conversion match upstream); RidgeCV_1SE is R-faithful incl.
its grid-spread "1SE" quirk (not a fold SE — upstream deleted the tuner;
ours stays as documented legacy). The upstream geometry critique CONFIRMED
for cIEN (EN-shaped calibration is the wrong geometry for the group-mean
penalty). DECIDED (Fabian): complex port of the sped-up ienet_cv_ccd in
BOTH modes (group-mean + general sparse Hermitian K — the latter is
CTIKNET's future tuner: ComplexIenGaussian / ComplexIenetCV, grid-once
reference scan, warm starts across λ₂, dfmax support cap, λ₁ profiled out,
Lambda2CVDiagnostics health record) + track-dependent AUTO default
(cEN → EnetCCD_1SE, cIEN → IenetCCD_1SE; IenetCCD_* gated to cIEN;
solver-scale λ₂, no p/2, ZSCORE factor only). Found + fixed along the way:
AUTO's EnetCCD branch initially read the unresolved method and picked
cv_min. tikhonov_cv_svd NOT ported (structurally uninformative for
p − M ≥ n_train; revisit only with CTIKNET if needed). 181/181 C++
debug+release, 69 pytest, stubs regenerated.

- [ ] CTIKNET complex port + CV-methods check. The general-K mode of
      ComplexIenetCV is ready as its λ₂ tuner; evaluate tikhonov_cv_svd
      only if the n > p regime matters there. Fold in the parked numerics
      observation: rank-bound endgames can produce ~1e14 betas on
      degenerate seeds in both native and AUG (revisit with the CTIKNET
      package).
- [ ] λ₂ oracle EVALUATION on the demo side (moved to the Examples repo
      work): demo_ctrex_gvs_01 showed the oracle matters (EnetCCD_1SE/min
      lift TPP 0.74 → 1.00 vs RidgeCV_1SE); rerun the GVS suite under the
      new AUTO defaults and compare IenetCCD vs EnetCCD on the cIEN track
      (demo-08 block bench is the designed vehicle; diagnostics now
      exposed via getLambda2CVDiagnostics).

Deferred backlog: CTGP/CTMP/CTAFS greedy siblings; duplicated test-DGP
consolidation (RISKY — changes seeded draws, needs re-baselining); upstream
int64 seed widening.

## 2. Examples repo (`CTRex_Examples`)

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
