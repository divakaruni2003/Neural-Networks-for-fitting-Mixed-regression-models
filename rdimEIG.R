rm(list = ls())
library(keras)
library(tensorflow)
library(fastDummies)
library(gamlss)

#-------data-----------
vidata=read.csv("C:\\Users\\Dell\\Downloads\\vidscsv.csv")
vidataN=vidata[-c(7,8,9)]

table(vidataN$gen)
table(vidataN$veh_age)
table(vidataN$agecat)
summary(vidataN)

vidataN$veh_age=as.factor(vidataN$veh_age)
vidataN$gen=as.factor(vidataN$gen)
vidataN$agecat=as.factor(vidataN$agecat)

vidataN = dummy_cols(vidataN, select_columns = c("veh_age", "gen", "agecat"),
                          remove_first_dummy = FALSE, 
                          remove_selected_columns = TRUE)
summary(vidataN)
mf = model.frame(clmsize ~ exposure + veh_age_2 + veh_age_3 + veh_age_4 + gen_1 +
                   agecat_2 + agecat_3 + 
                  agecat_4 + agecat_5 + agecat_6, data=vidataN)
y = model.response(mf, "numeric")
y=as.numeric(y)
X1 = model.matrix(clmsize ~ exposure + veh_age_2 + veh_age_3 + veh_age_4 + gen_1 +
                   agecat_2 + agecat_3 + 
                  agecat_4 + agecat_5 + agecat_6-1, data=vidataN)

X2 = model.matrix(clmsize ~ exposure + veh_age_2 + veh_age_3 + veh_age_4 + gen_1 +
                   agecat_2 + agecat_3 + 
                  agecat_4 + agecat_5 + agecat_6-1, data=vidataN) 
colnames(X2) <- paste(colnames(X2), "_s", sep="")

p =ncol(X1) 
X = cbind(X1, X2)
if (any(is.na(cbind(y, X)))) stop("Some data are missing!")
n = length(y)





#----------dpaeto and loss functions----------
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


Sjll2.pareto = function(y, mu, phi) {
  sum(dpareto(y, mu, phi, log = TRUE))
}

l1 = function(y_true, y_pred) {
  y_obs = y_true[, 1, drop = FALSE]
  s_val = y_true[, 2, drop = FALSE]
  loss = (y_obs*s_val/y_pred)+ k_log(y_pred)
  return(k_sum(loss))
}

l2 = function(y_true, y_pred) {
  s_val = y_true[, 2, drop = FALSE]
  t_val = y_true[, 3, drop = FALSE]
  phi = y_pred
  loss = -((phi + 1) * k_log(phi) -tf$math$lgamma(phi + 1) -phi * s_val -(phi + 2) * t_val)
  return(k_sum(loss))
}




#-----Intilization-----
expglm = gamlss(y~X1-1, family=EXP, data = vidataN)
beta1.old =  coef(expglm,"mu") 
mu.start = exp(X1 %*% beta1.old)
mu.par = mu.start
summary(mu.par)

beta2.old =    c(1, rep(0, ncol(X2)- 1))    
beta2.old[1] = 1 
phi.par.start= exp(X2 %*% beta2.old)                                           
phi.par = phi.par.start
summary(phi.par)

#---------EM Loop------------
lik_vec=c()
weights_mu = list()
weights_phi = list()
s=rep(0,n)  
t=rep(0,n)
liknew=0
iter=0
EM_patience = 10

while(iter<=300){
  
  iter = iter + 1
  lik  = 0
  
  for (i in 1:n) {
    s[i]= (phi.par[i]+2)/((phi.par[i])+(y[i]/mu.par[i]))  
    t[i]=log((phi.par[i])+(y[i]/mu.par[i]))-digamma(phi.par[i]+2) 
    lik<-lik+  Sjll2.pareto(y[i], mu.par[i],phi.par[i])
  }

  
  #----------mu------------------
  model_mu = keras_model_sequential() %>%
    layer_dense(units = 15, activation = "relu", input_shape = ncol(X1)) %>%
    layer_dense(units = 10, activation = "relu") %>%
    layer_dense(units = 1, activation = "exponential")

  if (iter > 1 ) {
    model_mu$set_weights(weights_mu[[iter-1]])
  }
  
  callback_mu = callback_early_stopping(
    monitor = 'val_loss', 
    patience = 15,         
    restore_best_weights = TRUE
  )
  
  model_mu %>% compile(
    optimizer = optimizer_adam(learning_rate = 0.005),
    loss = l1)
  
  y_mu_com = cbind(y, s)
  model_mu %>% fit(X1,y_mu_com,
                   epochs = 30,
                   batch_size = 64,
                   verbose = 0,
                   validation_split = 0.3,
                   callbacks = list(callback_mu))
  mu.par = as.vector(model_mu %>% predict(X1))
  #print(summary(mu.par))
  weights_mu[[iter]] = model_mu$get_weights()

  
  
  
  
  
  #--------------phi------------
  model_phi = keras_model_sequential() %>%
    layer_dense(units = 15, activation = "relu", input_shape = ncol(X2)) %>%
    layer_dense(units = 10, activation = "relu") %>%
    layer_dense(units = 1, activation = "exponential")

  if (iter > 1 ) {
    model_phi$set_weights(weights_phi[[iter-1]])
  }
  
  callback_phi = callback_early_stopping(
    monitor = 'val_loss', 
    patience = 15,         
    restore_best_weights = TRUE
  )
  
  model_phi %>% compile(
    optimizer = optimizer_adam(learning_rate = 0.005),
    loss = l2)
  
  y_phi_com = cbind(y, s, t)
  model_phi %>% fit(X2,y_phi_com,
                    epochs=30, 
                    batch_size =64,
                    verbose = 0,
                    validation_split = 0.3,
                    callbacks = list(callback_phi))
  
  phi.par  = as.vector(model_phi %>% predict(X2))
  #print(summary(phi.par))
  weights_phi[[iter]] = model_phi$get_weights()
  
  
  
  
  #-------Early stopping ---------
  liknew=lik
  lik_vec=c(lik_vec, liknew)
  print(c(iter,liknew))
  
  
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
model_mu$set_weights(weights_mu[[optimal_iteration]])
model_phi$set_weights(weights_phi[[optimal_iteration]])
mu.par = as.vector(model_mu %>% predict(X1))
phi.par = (as.vector(model_phi %>% predict(X2)))
summary(mu.par)
summary(phi.par)
plot(-lik_vec,type="l")
final_loglik = Sjll2.pareto(y, mu.par, phi.par)
cat("Final observed log-likelihood:", final_loglik, "\n")


mu_hat   =  mu.par
phi_hat  =  phi.par
n <- length(y)
u <- numeric(n)
for(i in 1:n)
{
  u[i] <- 1 - (1 + y[i]/(phi_hat[i]*mu_hat[i]))^(-(phi_hat[i]+1))
}
r <- qnorm(u)
qqnorm(r,
       main="Neural Net EIG",
       pch=19,
       col="blue")

qqline(r,col="red",lwd=2)


save_model_hdf5(model_mu, "nnmodelmueig.h5")
save_model_hdf5(model_phi, "nnmodelphieig.h5")
model_mu <- load_model_hdf5("nnmodelmueig.h5", compile = FALSE)
model_phi <- load_model_hdf5("nnmodelphieig.h5", compile = FALSE)

mu.par  <- as.vector(predict(model_mu, as.matrix(X1)))
phi.par <- as.vector(predict(model_phi, as.matrix(X2)))
final_loglik = Sjll2.pareto(y, mu.par, phi.par)
cat("Final observed log-likelihood:", final_loglik, "\n")
