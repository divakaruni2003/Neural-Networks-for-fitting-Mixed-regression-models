rm(list = ls())
toy_data=read.csv("C:\\Users\\Dell\\Desktop\\Major Project\\r scripts\\toy_data.csv")
mf = model.frame(Resp ~ Var1 + Var2+Var3+Var4 , data = toy_data)
y  = model.response(mf, "numeric")
X1 = model.matrix(Resp ~ Var1 + Var2+ Var3+Var4 , data = toy_data)
X2 = model.matrix(~ Var1 + Var2+Var3+Var4 , data = toy_data)
colnames(X2) <- paste(colnames(X2), "_s", sep = "")
p = ncol(X1)
X = cbind(X1, X2)
if (any(is.na(cbind(y, X)))) stop("Some data are missing!")
n = length(y)

library(gamlss)
expglm = gamlss(y~X1-1, family = EXP,   data = toy_data)
beta1.old =  coef(expglm,"mu") 
mu.start = exp(X1 %*% beta1.old)
mu.par = mu.start

beta2.old <-  c(1, rep(0, ncol(X2)-1))    
beta2.old[1] <- 1 
phi.par.start= exp(X2 %*% beta2.old)                                           
phi.par = phi.par.start


dpareto = function(y, mu = 1, phi = 2.1, log = FALSE) {
  n = length(y)
  log.lik = numeric(n)
  for (i in 1:n) {
    log.lik[i] =
      log(phi[i] + 1) +
      (phi[i] + 1) * log(phi[i]) +
      (phi[i] + 1) * log(mu[i]) -
      (phi[i] + 2) * log(y[i] + phi[i] * mu[i])
  }
  
  if (!log) {
    return(exp(log.lik))
  } else {
    return(log.lik)
  }
}
Sjll2.pareto <- function(y, mu, phi) {
  sum(dpareto(y, mu, phi, log = TRUE))
}

epsylon = 10^(-12)

s  = rep(0, n)
t  = rep(0, n)
w1=rep(0,n)
w2=rep(0,n)
w3= rep(0,n)
beta1_vec = list()
beta2_vec = list()
liknew = 0
iter   = 0
end    = 0
lik_vec=c()
EM_patience=10

while (iter<=300) {
  
  iter = iter + 1
  lik  = 0
  for (i in 1:n) {
    s[i]= (phi.par[i]+2)/((phi.par[i])+(y[i]/mu.par[i]))  
    t[i]=log((phi.par[i])+(y[i]/mu.par[i]))-digamma(phi.par[i]+2) 
    lik<-lik+  Sjll2.pareto(y[i], mu.par[i],phi.par[i])
    }
  
  g_beta1 = t(X1) %*% ((y * s / mu.par) - 1)
  W1 = matrix(rep(0, n^2), ncol = n)
  for (i in 1:n) {
    W1[i, i] = -(y[i] * s[i]) / mu.par[i]
  }
  
  G_beta1 = t(X1) %*% W1 %*% X1
  beta.new1 = beta1.old - solve(G_beta1) %*% g_beta1
  beta1.old = beta.new1
  beta1_vec[[iter]] = beta1.old
  mu.par = exp(X1 %*% beta1.old)
  
  g_beta2 =  t(X2) %*%((log(phi.par) + 1 + (1/phi.par) - digamma(phi.par + 1) - s - t)*phi.par  )
  W2 = matrix(rep(0, n^2), ncol = n)
  for (i in 1:n) {
    W2[i,i] <-  phi.par[i] * (log(phi.par[i]) + 1 + (1/phi.par[i]) - digamma(phi.par[i] + 1) - s[i] - t[i]) + ((phi.par[i]^2) * 
                                                                                           ( (1/phi.par[i]) - 1/(phi.par[i]^2) - trigamma(phi.par[i] + 1)))
  }
  
  G_beta2 = t(X2) %*% W2 %*% X2
  beta.new2 = beta2.old - solve(G_beta2) %*% g_beta2
  beta2.old = beta.new2
  beta2_vec[[iter]] = beta2.old
  phi.par = exp(X2 %*% beta2.old)
  
  liknew=lik
  lik_vec=c(lik_vec, liknew)
  #cat("Iteration", iter, "log-lik =", liknew, "\n")
  
  if (length(lik_vec) > EM_patience) {
    recent_values = tail(lik_vec, EM_patience)
    recent_best = max(recent_values)
    previous_best = max(head(lik_vec, length(lik_vec) - EM_patience))
    if (recent_best <= previous_best) {
      break
    }
  }
}
optimal_iteration = which.max(lik_vec)
beta1_opt = beta1_vec[[optimal_iteration]]
beta2_opt = beta2_vec[[optimal_iteration]]
mu.par = exp(X1 %*% beta1_opt)
phi.par = exp(X2 %*% beta2_opt)
final_loglik = Sjll2.pareto(y, mu.par, phi.par)
cat("Final observed log-likelihood:", final_loglik, "\n")

