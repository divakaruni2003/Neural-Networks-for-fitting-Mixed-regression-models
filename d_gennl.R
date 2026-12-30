rm(list = ls())

base_path = "C:\\Users\\hp\\Desktop\\rscripts\\datanl"

data_folder = file.path(base_path, "datasets")
mu_folder   = file.path(base_path, "mu_true")
phi_folder  = file.path(base_path, "phi_true")

dir.create(data_folder, recursive = TRUE, showWarnings = FALSE)
dir.create(mu_folder,   recursive = TRUE, showWarnings = FALSE)
dir.create(phi_folder,  recursive = TRUE, showWarnings = FALSE)

n = 7000

for (k in 1:100) {

  Var1 = rbinom(n, 1, 0.7)
  Var2 = rbinom(n, 1, 0.7)
  Var3 = rbinom(n, 1, 0.7)
  Var4 = rbeta(n, 2, 3)

  eta_mu = (0.5 * Var1) + (-0.2*Var2)  +  (0.5 *Var3) +  exp(2*Var4)

  eta_phi = (-0.2 * Var1) + (0.8 * Var2) + (0.7*Var3) + exp(2*Var4)

  mu  = exp(eta_mu)
  phi = exp(eta_phi)

  Z = numeric(n)
  Y = numeric(n)

  for (i in 1:n) {
    U = rgamma(1, shape = phi[i] + 1, rate = phi[i])
    Z[i] = 1 / U
    Y[i] = rexp(1, rate = 1/(mu[i]*Z[i]))
  }

  toy_data = data.frame(Resp = Y,
                        Var1 = Var1,
                        Var2 = Var2,
                        Var3 = Var3,
                        Var4 = Var4)

  true.mu  = data.frame(mu = mu)
  true.phi = data.frame(phi = phi)

  write.csv(toy_data, file.path(data_folder, paste0("data_", k, ".csv")), row.names = FALSE)
  write.csv(true.mu,  file.path(mu_folder, paste0("true.mu_", k, ".csv")), row.names = FALSE)
  write.csv(true.phi, file.path(phi_folder, paste0("true.phi_", k, ".csv")), row.names = FALSE)
}