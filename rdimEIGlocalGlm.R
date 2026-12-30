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
  Design.mu = layer_input(shape = ncol(X1), name = "Design_mu")
  
  Attention.mu = Design.mu %>%
    layer_dense(units = 15, activation = "relu", name = "hidden1mu") %>%
    layer_dense(units = 10, activation = "relu", name = "hidden2mu") %>%
    layer_dense(units = ncol(X1), activation = "linear", name = "Attention_mu")
  
  Network.mu = list(Design.mu, Attention.mu) %>%
    layer_dot(axes = 1) %>%
    layer_dense(units = 1, activation = "linear", name = "Network_mu")
  
  Response.mu = Network.mu %>%
    layer_dense(units = 1,
              activation = "exponential",
              name = "Response_mu",
              trainable = FALSE,
              weights = list(array(1, c(1,1)), array(0, c(1))))
  
  model_mu = keras_model(inputs = Design.mu, outputs = Response.mu)
  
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
  Design.phi = layer_input(shape = ncol(X2), name = "Design_mu")
  
  Attention.phi = Design.phi %>%
    layer_dense(units = 15, activation = "relu", name = "hidden1phi") %>%
    layer_dense(units = 10, activation = "relu", name = "hidden2phi") %>%
    layer_dense(units = ncol(X2), activation = "linear", name = "Attention_phi")
  
  Network.phi = list(Design.phi, Attention.phi) %>%
    layer_dot(axes = 1) %>%
    layer_dense(units = 1, activation = "linear", name = "Network_phi")
  
  Response.phi = Network.phi %>%
    layer_dense(units = 1,
              activation = "exponential",
              name = "Response_phi",
              trainable = FALSE,
              weights = list(array(1, c(1,1)), array(0, c(1))))
  
  model_phi = keras_model(inputs = Design.phi, outputs = Response.phi)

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
plot(-lik_vec,type="l")
final_loglik = Sjll2.pareto(y, mu.par, phi.par)
cat("Final observed log-likelihood:", final_loglik, "\n")

zz = keras_model(inputs = model_mu$input, outputs = get_layer(model_mu, 'Attention_mu')$output)
summary(zz)
beta_x = data.frame(zz %>% predict(X1))
colnames(beta_x) = colnames(X1)
ww = get_weights(model_mu)
beta_x = beta_x * as.numeric(ww[[7]])
str(beta_x)
VI = abs(beta_x)
VI = colMeans(VI)
idx = order(VI)
VI.names = colnames(beta_x)[idx]
VI = VI[idx]
par(mar=c(5.1,7,4.1,2.1)) # increase y-axis margin.
barplot(t(VI), las=1, beside=TRUE, col=c("red"), names.arg=VI.names,main=list("importance measure", cex=1.5), horiz=TRUE)
abline(v=0)
abline(v=mean(VI[1:1]), col="blue", lwd=2)
par(mar=c(5.1,4.1,4.1,2.1))


zz_phi = keras_model(inputs = model_phi$input, 
                     outputs = get_layer(model_phi, 'Attention_phi')$output)
beta_x_phi = data.frame(zz_phi %>% predict(X2))
colnames(beta_x_phi) = colnames(X2)
ww_phi = get_weights(model_phi)
beta_x_phi = beta_x_phi * as.numeric(ww_phi[[7]])
str(beta_x_phi)
VI_phi = abs(beta_x_phi)
VI_phi = colMeans(VI_phi)
idx_phi = order(VI_phi)
VI.names_phi = colnames(beta_x_phi)[idx_phi]
VI_phi = VI_phi[idx_phi]
par(mar=c(5.1,7,4.1,2.1)) # increase y-axis margin.
barplot(t(VI_phi), las=1, beside=TRUE, col=c("red"), names.arg=VI.names_phi,main=list("importance measure", cex=1.5), horiz=TRUE)
abline(v=0)
abline(v=mean(VI_phi[1:1]), col="blue", lwd=2)
par(mar=c(5.1,4.1,4.1,2.1))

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
       main="EIGLocalGLM",
       pch=19,
       col="blue")

qqline(r,col="red",lwd=2)

save_model_hdf5(model_mu, "modelmulglmeig.h5")
save_model_hdf5(model_phi, "modelphilglmeig.h5")

model_mu <- load_model_hdf5("modelmulglmeig.h5", compile = FALSE)
model_phi <- load_model_hdf5("modelphilglmeig.h5", compile = FALSE)


mu.par  <- as.vector(predict(model_mu, as.matrix(X1)))
phi.par <- as.vector(predict(model_phi, as.matrix(X2)))
final_loglik = Sjll2.pareto(y, mu.par, phi.par)
cat("Final observed log-likelihood:", final_loglik, "\n")

