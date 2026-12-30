# =============================================================================
# generate_fixtures.R
# =============================================================================
# Exports numerical reference fixtures from the R reference packages (ctlars,
# CTrex) for the CTRexSelector C++ test suite. Run once from this directory:
#
#   Rscript generate_fixtures.R
#
# The resulting CSVs in data/ are committed to the repository; C++ tests
# compare against them within tolerance. Complex matrices are written as two
# files (<name>_re.csv, <name>_im.csv) with full double precision.
# =============================================================================

suppressMessages({
  library(ctlars)
})

set.seed(20260706)
out_dir <- file.path(dirname(sub("--file=", "", grep("--file=", commandArgs(FALSE), value = TRUE)[1])), "data")
if (is.na(out_dir) || out_dir == "data") out_dir <- "data"
dir.create(out_dir, showWarnings = FALSE)

write_real <- function(m, name) {
  m <- as.matrix(m)
  write.table(formatC(m, format = "e", digits = 17),
              file.path(out_dir, paste0(name, ".csv")),
              sep = ",", row.names = FALSE, col.names = FALSE, quote = FALSE)
}
write_cplx <- function(m, name) {
  write_real(Re(as.matrix(m)), paste0(name, "_re"))
  write_real(Im(as.matrix(m)), paste0(name, "_im"))
}

# =============================================================================
# 1. Base problem: small complex regression with appended CN(0,1) dummies
# =============================================================================
n <- 50; p <- 15; num_dummies <- 15
data <- ctlars::generate_ccg_data(n, p, beta_cardinality = 3,
                                  set_snr = TRUE, snr_is_linear = TRUE,
                                  snr_val_linear = 10)
X <- data$X
y <- data$y
D <- matrix(complex(real = rnorm(n * num_dummies),
                    imaginary = rnorm(n * num_dummies)) / sqrt(2),
            nrow = n, ncol = num_dummies)

write_cplx(X, "base_X")
write_cplx(as.matrix(y), "base_y")
write_cplx(D, "base_D")

# =============================================================================
# 2. ctlars solution path (t_stop = 3, early stop, standardize, no intercept)
# =============================================================================
t_stop <- 3
learner <- ctlars::ctlars$new(cbind(X, D), y,
                              has_intercept = FALSE,
                              standardize = TRUE,
                              num_dummies = num_dummies,
                              verbose = FALSE)
learner$execute_clars_step(t_stop = t_stop, early_stop = TRUE, use_chol = TRUE)

beta_history <- learner$get_beta_history()   # (p + num_dummies) x steps
write_cplx(beta_history, "ctlars_beta_history")
write_real(matrix(learner$get_active_set()), "ctlars_active_set")  # 1-based, order
write_real(matrix(learner$get_ssr()), "ctlars_ssr")
write_real(matrix(learner$get_r2()), "ctlars_r2")
write_real(matrix(c(t_stop,
                    length(learner$get_active_dummies()),
                    ncol(beta_history))), "ctlars_meta")

# =============================================================================
# 3. CTrex internals: scale_x, complex_cov, complex_corr_dist, complex_ridge,
#    lambda_grid, lambda_cv (with exported fold assignment)
# =============================================================================
scale_x <- CTrex:::scale_x
complex_cov <- CTrex:::complex_cov
complex_corr_dist <- CTrex:::complex_corr_dist
complex_ridge <- CTrex:::complex_ridge
lambda_grid <- CTrex:::lambda_grid

write_cplx(scale_x(X), "scale_x_out")
write_cplx(complex_cov(X), "complex_cov_out")
write_real(as.matrix(complex_corr_dist(X)), "corr_dist_out")

ridge_lambda <- 0.7
write_cplx(as.matrix(complex_ridge(X, y, ridge_lambda)), "ridge_beta")
write_real(matrix(ridge_lambda), "ridge_lambda")

L <- 20; epsilon <- 1e-3
write_real(matrix(lambda_grid(X, y, epsilon, L)), "lambda_grid_out")
write_real(matrix(c(epsilon, L)), "lambda_grid_params")

# lambda_cv with an explicit fold assignment (replicates lambda_cv.R verbatim
# but with injected folds so C++ can reproduce the exact result). The response is 20 * y: its grid holds
# the minimum in the middle, and the one-standard-error pick is another grid point.
nfolds <- 5
indices <- sample(rep(1:nfolds, length.out = n))
y_cv <- 20 * y
lambdas <- lambda_grid(X, y_cv, epsilon, L)
cv_errors <- numeric(length(lambdas))
for (i in seq_along(lambdas)) {
  errors <- numeric(nfolds)
  for (k in 1:nfolds) {
    train_idx <- which(indices != k)
    val_idx <- which(indices == k)
    beta <- complex_ridge(X[train_idx, ], y_cv[train_idx], lambdas[i])
    errors[k] <- mean(Mod(y_cv[val_idx] - X[val_idx, ] %*% beta)^2)
  }
  cv_errors[i] <- mean(errors)
}
se_errors <- sd(cv_errors) / sqrt(L)
best_lambda <- lambdas[which.min(cv_errors)]
lambda_1se <- max(lambdas[cv_errors <= (min(cv_errors) + se_errors)])
stopifnot(best_lambda > min(lambdas), lambda_1se > best_lambda, lambda_1se < max(lambdas))
write_real(matrix(indices), "lambda_cv_folds")
write_real(matrix(cv_errors), "lambda_cv_errors")
write_real(matrix(c(best_lambda, lambda_1se)), "lambda_cv_selection")

# =============================================================================
# 4. Hierarchical clustering on the coherence distance (R hclust + cutree). The cut height
#    lies between the merges of every linkage: 5 to 10 clusters of the 15 variables.
# =============================================================================
d <- complex_corr_dist(X)
for (method in c("single", "complete", "average", "ward.D2")) {
  fit <- hclust(d, method = method)
  tag <- gsub("\\.", "", method)
  write_real(matrix(fit$height), paste0("hclust_", tag, "_heights"))
  labels <- cutree(fit, h = 0.775)
  stopifnot(max(labels) > 1, max(labels) < p)
  write_real(matrix(labels), paste0("hclust_", tag, "_labels_h0775"))
}

# =============================================================================
# 5. FDP estimator math: Phi_prime_fun, fdp_hat, select_var_fun on a pinned
#    synthetic phi_T_mat (T = 3 steps, K = 20 experiments)
# =============================================================================
Phi_prime_fun <- CTrex:::Phi_prime_fun
fdp_hat <- CTrex:::fdp_hat
select_var_fun <- CTrex:::select_var_fun

K <- 20; T_steps <- 3; p_fdp <- 12; nd_fdp <- 24
# phi_T_mat: cumulative relative occurrences in [0, 1], nondecreasing in T
raw <- matrix(runif(p_fdp * T_steps), nrow = p_fdp, ncol = T_steps)
phi_T_mat <- t(apply(raw, 1, function(row) pmin(cumsum(row) / T_steps, 1)))
# make a few strong variables (high occurrence at every T)
phi_T_mat[1:4, ] <- matrix(rep(c(0.8, 0.9, 1.0), each = 4), nrow = 4)
Phi <- phi_T_mat[, T_steps]

V <- seq(0.5, 1 - .Machine$double.eps, by = 1 / K)
Phi_prime <- Phi_prime_fun(p = p_fdp, T_stop = T_steps, num_dummies = nd_fdp,
                           phi_T_mat = phi_T_mat, Phi = Phi,
                           eps = .Machine$double.eps)
FDP_hat <- fdp_hat(V = V, Phi = Phi, Phi_prime = Phi_prime)

# select_var_fun over a stacked (T x p) Phi matrix and (T x V) FDP matrix
Phi_mat <- t(phi_T_mat)                      # T x p
FDP_hat_mat <- t(sapply(seq_len(T_steps), function(t) {
  pp <- Phi_prime_fun(p = p_fdp, T_stop = t, num_dummies = nd_fdp,
                      phi_T_mat = phi_T_mat[, seq_len(t), drop = FALSE],
                      Phi = phi_T_mat[, t], eps = .Machine$double.eps)
  fdp_hat(V = V, Phi = phi_T_mat[, t], Phi_prime = pp)
}))
sel <- select_var_fun(p = p_fdp, tFDR = 0.2, T_stop = T_steps,
                      FDP_hat_mat = FDP_hat_mat, Phi_mat = Phi_mat, V = V)

write_real(phi_T_mat, "fdp_phi_T_mat")
write_real(matrix(Phi), "fdp_Phi")
write_real(matrix(V), "fdp_V")
write_real(matrix(Phi_prime), "fdp_Phi_prime_out")
write_real(matrix(FDP_hat), "fdp_FDP_hat_out")
write_real(FDP_hat_mat, "fdp_FDP_hat_mat")
write_real(matrix(c(p_fdp, nd_fdp, T_steps, K, 0.2)), "fdp_params")
write_real(matrix(sel$selected_var), "fdp_selected_var")
write_real(matrix(sel$v_thresh), "fdp_v_thresh")
write_real(sel$R_mat, "fdp_R_mat")

cat("Fixtures written to", normalizePath(out_dir), "\n")
