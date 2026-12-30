fEIG <- function(y, mu, phi) {

  d <- sqrt(phi^2 + 2 * (y / mu))

  (phi / mu) *
    exp(phi^2 - phi * d) *
    (d^(-3)) *
    (phi * d + 1)
}
#############################################################################
surv <- function(y, mu, phi) {
  t <- sqrt(phi^2 + 2 * y / mu)
  (phi / t) * exp(-phi * (t - phi))
}

dPA <- function(y, mu, phi) {
  ((phi + 1) * (phi * mu)^(phi + 1)) / (y + phi * mu)^(phi + 2)
}
surv <- function(y, mu, phi) {
  (phi * mu / (y + phi * mu))^(phi + 1)
}


# EIG CDF
pEIG <- function(y, mu, phi) {

  t <- sqrt(phi^2 + 2 * y / mu)

  1 - (phi / t) * exp(-phi * (t - phi))
}


# Pareto CDF
pPareto <- function(y, mu, phi) {

  1 - (phi * mu / (y + phi * mu))^(phi + 1)
}

library(actuar)
gamma <- c(0.05, 0.10, 0.15, 0.25, 0.50,
           0.65, 0.75, 0.90, 0.95, 0.99)
#mu.par   =  exp(X1 %*% beta1)
#phi.par  =  exp(X2 %*% beta2)
model_mu <- load_model_hdf5("modelmulglmeig.h5", compile = FALSE)
model_phi <- load_model_hdf5("modelphilglmeig.h5", compile = FALSE)

mu.par  <- as.vector(predict(model_mu, as.matrix(X1)))
phi.par <- as.vector(predict(model_phi, as.matrix(X2)))

VaR_Pareto_dataset <- function(mu, phi, gamma) {

  fitted_cdf <- function(z) {
    mean(pPareto(z, mu, phi))
  }

  uniroot(
    function(z) fitted_cdf(z) - gamma,
    interval = c(0, max(y) * 1e6)
  )$root
}
VaR_emp <- sapply(gamma, function(g) {
  as.numeric(quantile(y, probs = g, type = 1))
})
VaR_Pareto_fit <- sapply(gamma, function(g) {
  VaR_Pareto_dataset(mu.par, phi.par, g)
})
Pareto_VaR = VaR_Pareto_fit
Pareto_VaR
VaR_emp

# Empirical VaR
VaR_Emp <- c(
  0.200, 0.200, 0.200, 0.354, 0.761,
  1.362, 2.091, 4.956, 8.125, 17.998
)
Model1=round(VaR_Emp,2)
# Three models
Model1 <- c(
  0.05687386, 0.11833405, 0.18503482, 0.33748434,
  0.89636718, 1.48142561, 2.12799988, 4.49754982,
  7.12000383, 18.25076630
)
Model1=round(Model1,3)

Model2 <- c(
  0.05099587, 0.10710220, 0.16897644, 0.31353824,
  0.86859886, 1.47654399, 2.16961017, 4.84560835,
  8.01356291, 23.39924660
)
Model2=round(Model2,3)
Model3 <- c(
  0.05253135, 0.11017804, 0.17360504, 0.32126348,
  0.88177964, 1.48390811, 2.15583326, 4.62677586,
  7.36559596, 19.38176750
)
Model3=round(Model3,3)

gamma <- c(5, 10, 15, 25, 50, 65, 75, 90, 95, 99)

diff_M1 <- abs((Model1 - VaR_emp) / VaR_emp) * 100
diff_M2 <- abs((Model2 - VaR_emp) / VaR_emp) * 100
diff_M3 <- abs((Model3 - VaR_emp) / VaR_emp) * 100

diff_matrix <- cbind(
  Model1 = diff_M1,
  Model2 = diff_M2,
  Model3 = diff_M3
)

ranks <- t(apply(diff_matrix, 1, rank))

print(ranks)

results <- data.frame(
  Confidence = gamma,
  Empirical = VaR_Emp,
  Model1 = Model1,
  Model2 = Model2,
  Model3 = Model3
)
