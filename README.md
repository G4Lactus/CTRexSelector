# CTRexSelector

**Variable selection in complex-valued linear regression that aims to control the false discovery rate (FDR).
A C++20 library with a Python package.**

---

## What it does

Many problems in signal processing are variable selection problems in a complex-valued linear model. In the
estimation of directions of arrival each variable stands for a direction, and in spectral estimation it stands for a
frequency. Only a few variables are active, and there are often more variables than observations. A selected variable
that is not active is a false positive, such as a source that does not exist.

The complex-valued Terminating-Random Experiments (CT-Rex) selector selects variables in such problems and aims to
control the FDR, which is the expected share of false positives among the selected variables, at a chosen target level.

It fuses the results of $K$ independent random experiments. In each experiment the design matrix is extended by random
dummy variables, which are null variables by construction. A terminating solver, such as the complex-valued least angle
regression, runs along its path on the extended matrix and stops as soon as $T$ dummies are active. The relative
occurrence of a variable is the share of the $K$ experiments in which it is active at that point. The selector returns
all variables whose relative occurrence exceeds a voting level $v$.

The dummies that enter show at which rate null variables enter. With this rate the selector estimates the false
discovery proportion for every pair of $T$ and $v$. Among the pairs whose estimate does not exceed the target level, it
takes the one that selects the most variables.

**Project website:** [trexselector.com](https://trexselector.com)

---

## Selectors

| Class              | Made for                                                                                  |
| ------------------ | ----------------------------------------------------------------------------------------- |
| `CTRexSelector`    | Single variables. This is the one to start with.                                          |
| `CTRexGVSSelector` | Grouped variable selection, for groups of correlated variables that are active together.  |
| `CTRexDASelector`  | Groups of correlated variables with one active member. It is a heuristic and a trial.     |

The experiments run on complex-valued forms of four solvers, which are least angle regression (the default), the elastic
net, the informed elastic net and orthogonal matching pursuit. Each of them can also be used without a selector.

---

## Repository layout

Both languages run the same C++ core. Each has its own README with installation, a first example and the details.

* **C++ library** in [`cpp/`](cpp), documented in [cpp/README.md](cpp/README.md).
* **Python package** in [`Python/CTRexSelector/`](Python/CTRexSelector), documented in
  [Python/CTRexSelector/README.md](Python/CTRexSelector/README.md) and imported as `ctrex_selector`.

The version is 0.1.0, and nothing is released yet. Both parts are built from this repository and run on Linux, macOS and
Windows.

---

## Relation to the real-valued T-Rex selector

The project follows the architecture of the real-valued
[TRexSelector](https://github.com/trexselector/TRexSelector), which also offers an R package and further selectors. This
project covers complex-valued data and takes real-valued data as well.

---

## References

The method for complex-valued data and its form with groups is based on:

* F. Scheidt, J. Machkour, and M. Muma, "FDR control for complex-valued data with application in single snapshot
  multi-source detection and DOA estimation," in Proc. IEEE Int. Conf. Acoust., Speech, Signal Process. (ICASSP),
  2025, pp. 1–5, [doi: 10.1109/ICASSP49660.2025.10889705](https://doi.org/10.1109/ICASSP49660.2025.10889705).
* F. Scheidt and M. Muma, "FDR controlled grouped variable selection for high-dimensional complex-valued data," in
  Proc. Eur. Signal Process. Conf. (EUSIPCO), 2025, pp. 2592–2596,
  [doi: 10.23919/EUSIPCO63237.2025.11226177](https://doi.org/10.23919/EUSIPCO63237.2025.11226177).

The complex variant is an adaptation of the T-Rex selector, its grouped and its dependency-aware form, and the informed
elastic net:

* J. Machkour, M. Muma, and D. P. Palomar, "The Terminating-Random Experiments selector: Fast high-dimensional variable
  selection with false discovery rate control," Signal Process., vol. 231, Art. no. 109894, 2025,
  [doi: 10.1016/j.sigpro.2025.109894](https://doi.org/10.1016/j.sigpro.2025.109894).
* J. Machkour, M. Muma, and D. P. Palomar, "False discovery rate control for grouped variable selection in
  high-dimensional linear models using the T-Knock filter," in Proc. 30th Eur. Signal Process. Conf. (EUSIPCO), 2022,
  pp. 892–896, [doi: 10.23919/EUSIPCO55093.2022.9909883](https://doi.org/10.23919/EUSIPCO55093.2022.9909883).
* J. Machkour, M. Muma, and D. P. Palomar, "High-dimensional false discovery rate control for dependent variables,"
  Signal Process., vol. 234, Art. no. 109990, 2025,
  [doi: 10.1016/j.sigpro.2025.109990](https://doi.org/10.1016/j.sigpro.2025.109990).
* J. Machkour, M. Muma, and D. P. Palomar, "The informed elastic net for fast grouped variable selection and FDR control
  in genomics research," in Proc. IEEE 9th Int. Workshop Comput. Adv. Multi-Sensor Adapt. Process. (CAMSAP), 2023,
  pp. 466–470, [doi: 10.1109/CAMSAP58249.2023.10403489](https://doi.org/10.1109/CAMSAP58249.2023.10403489).

The solver for complex-valued least angle regression is based on:

* J. Graff, X. Xu, F. D. Lagor, and T. Singh, "Reduced-order modeling using dynamic mode decomposition and least angle
  regression," in Proc. AIAA Aviation Forum, AIAA Paper 2019-3072, 2019,
  [doi: 10.2514/6.2019-3072](https://doi.org/10.2514/6.2019-3072).
* J. Graff, M. J. Ringuette, T. Singh, and F. D. Lagor, "Reduced-order modeling for dynamic mode decomposition without
  an arbitrary sparsity parameter," AIAA J., vol. 58, no. 9, pp. 3919–3931, 2020,
  [doi: 10.2514/1.J059207](https://doi.org/10.2514/1.J059207).

---

## License

GPL-3.0-or-later. See [LICENSE](LICENSE).
