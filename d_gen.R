rm(list = ls())

base_path = "C:\\Users\\hp\\Desktop\\rscripts\\data"

data_folder = file.path(base_path, "datasets")
mu_folder   = file.path(base_path, "mu_true")
phi_folder  = file.path(base_path, "phi_true")

dir.create(data_folder, recursive = TRUE, showWarnings = FALSE)
dir.create(mu_folder,   recursive = TRUE, showWarnings = FALSE)
dir.create(phi_folder,  recursive = TRUE, showWarnings = FALSE)

n = 7000

beta1_true = c(2, -0.2, 0.5, 0.8, 1.2)
beta2_true = c(0.3, -0.8, 1.1, 1.4, 1.6)

for (k in 1:100) {

  Var1 = rbinom(n, 1, 0.7)
  Var2 = rbinom(n, 1, 0.7)
  Var3 = rbinom(n, 1, 0.7)
  Var4 = rbeta(n, 2, 3)
  
  X1 = cbind(1, Var1, Var2, Var3, Var4)
  X2 = cbind(1, Var1, Var2, Var3, Var4)
  
  mu  = as.vector(exp(X1 %*% beta1_true))
  phi = as.vector(exp(X2 %*% beta2_true))
  
  Z = numeric(n)
  Y = numeric(n)
  
  for (i in 1:n) {
    U = rgamma(1, shape = phi[i] + 1, rate = phi[i])
    Z[i] = 1 / U
    Y[i] = rexp(1, rate = 1/(mu[i]*Z[i]))
  }

  toy_data = data.frame(Resp = Y,Var1 = Var1,Var2 = Var2,Var3 = Var3,Var4 = Var4)
  true.mu = data.frame(mu = mu)
  true.phi=data.frame(phi = phi)

  file_data = file.path(data_folder, paste0("data_", k, ".csv"))
  file_true.mu = file.path(mu_folder, paste0("true.mu_", k, ".csv"))
  file_true.phi = file.path(phi_folder, paste0("true.phi_", k, ".csv"))

  write.csv(toy_data, file_data, row.names = FALSE)
  write.csv(true.mu, file_true.mu, row.names = FALSE)
  write.csv(true.phi, file_true.phi, row.names = FALSE)
}


