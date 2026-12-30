rm(list = ls())

base_path = "C:\\Users\\hp\\Desktop\\rscripts\\datanl"
data_folder = file.path(base_path, "datasets")
mu_folder   = file.path(base_path, "mu_true")
phi_folder  = file.path(base_path, "phi_true")
library(gamlss)
library(keras)
library(tensorflow)
results_train = data.frame()
results_test  = data.frame()




for (k in 81:100) {
  k_clear_session()
  cat("Processing dataset:", k, "\n")
  toy_data = read.csv(file.path(data_folder, paste0("data_", k, ".csv")))
  true_mu  = read.csv(file.path(mu_folder, paste0("true.mu_", k, ".csv")))
  true_phi = read.csv(file.path(phi_folder, paste0("true.phi_", k, ".csv")))
  n = nrow(toy_data)

  train_idx = sample(1:n, size = 0.72 * n)
  test_idx  = setdiff(1:n, train_idx)
  train_data = toy_data[train_idx, ]
  test_data  = toy_data[test_idx, ]
  
  true_mu_train  = true_mu$mu[train_idx]
  true_mu_test   = true_mu$mu[test_idx]
  
  true_phi_train = true_phi$phi[train_idx]
  true_phi_test  = true_phi$phi[test_idx]





  #------Train------------
  mf = model.frame(Resp ~ Var1 + Var2 + Var3 + Var4, data = train_data)
  y_train = model.response(mf, "numeric")
  X1_train = model.matrix(Resp ~ Var1 + Var2 + Var3 + Var4, data = train_data)
  X2_train = model.matrix(~ Var1 + Var2 + Var3 + Var4, data = train_data)
  colnames(X2_train) = paste0(colnames(X2_train), "_s")
  n_train = length(y_train)

  #------Test--------------
  X1_test = model.matrix(Resp ~ Var1 + Var2 + Var3 + Var4, data = test_data)
  X2_test = model.matrix(~ Var1 + Var2 + Var3 + Var4, data = test_data)
  colnames(X2_test) = paste0(colnames(X2_test), "_s")
  y_test = test_data$Resp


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
  
  Sjll2.pareto <- function(y, mu, phi) {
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
  
  
  #------Initialization---------
  expglm = gamlss(y_train ~ X1_train - 1, family = EXP, data = train_data)
  beta1.old =  coef(expglm,"mu") 
  mu.start = exp(X1_train %*% beta1.old)
  mu.par = mu.start
  
  beta2.old <-  c(1, rep(0, ncol(X2_train) - 1))    
  beta2.old[1] <- 1 
  phi.par.start= exp(X2_train%*% beta2.old)                                           
  phi.par = phi.par.start
  length(mu.par)
  length(y_train)
  

  #---------EM Loop------------
  s  = rep(0, n_train)
  t  = rep(0, n_train)
  weights_mu = list()
  weights_phi = list()
  liknew = 0
  iter   = 0
  lik_vec = c()
  EM_patience = 10
  
  while (iter<=300) {
    iter = iter + 1
    lik  = 0
    
    for (i in 1:n_train) {
      s[i]= (phi.par[i]+2)/((phi.par[i])+(y_train[i]/mu.par[i]))  
      t[i]=log((phi.par[i])+(y_train[i]/mu.par[i]))-digamma(phi.par[i]+2) 
      lik<-lik+  Sjll2.pareto(y_train[i], mu.par[i],phi.par[i])
    }
    

    #----------mu------------------
    model_mu = keras_model_sequential() %>%
      layer_dense(units = 15, activation = "relu", input_shape = ncol(X1_train)) %>%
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
    
    y_mu_com = cbind(y_train, s)
    
    model_mu %>% fit(X1_train,y_mu_com,
                   epochs = 30,
                   batch_size = 64,
                   verbose = 0,
                   validation_split = 0.3,
                   callbacks = list(callback_mu))
    
    mu.par = as.vector(model_mu %>% predict(X1_train))
    weights_mu[[iter]] = model_mu$get_weights()





    #--------------phi------------
    model_phi = keras_model_sequential() %>%
      layer_dense(units = 15, activation = "relu", input_shape = ncol(X2_train)) %>%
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
    
    y_phi_com = cbind(y_train, s, t)
    
    model_phi %>% fit(X2_train,y_phi_com,
                    epochs=30, 
                    batch_size =64,
                    verbose = 0,
                    validation_split = 0.3,
                    callbacks = list(callback_phi))
    
    phi.par  = as.vector(model_phi %>% predict(X2_train))
    weights_phi[[iter]] = model_phi$get_weights()
    



    liknew=lik
    lik_vec=c(lik_vec, liknew)


    #------ Early stopping-----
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

  # --------------Train lik---------------
  mu_train_est  = as.vector(model_mu %>% predict(X1_train))
  phi_train_est = as.vector(model_phi %>% predict(X2_train))
  loglik_train = Sjll2.pareto(y_train, mu_train_est, phi_train_est)
  MAE_mu_train  = mean(abs(true_mu_train - mu_train_est))
  MSE_mu_train  = mean((true_mu_train - mu_train_est)^2)
  MAE_phi_train = mean(abs(true_phi_train - phi_train_est))
  MSE_phi_train = mean((true_phi_train - phi_train_est)^2)
  


  # --------------Test lik---------------
  mu_test_est  = as.vector(model_mu %>% predict(X1_test))
  phi_test_est = as.vector(model_phi %>% predict(X2_test))
  loglik_test = Sjll2.pareto(y_test, mu_test_est, phi_test_est)
  MAE_mu_test  = mean(abs(true_mu_test - mu_test_est))
  MSE_mu_test  = mean((true_mu_test - mu_test_est)^2)
  MAE_phi_test = mean(abs(true_phi_test - phi_test_est))
  MSE_phi_test = mean((true_phi_test - phi_test_est)^2)


  cat("data", k,"log-lik.train =", loglik_train, "log-lik.test =", loglik_test,"iter",iter,"\n")

  results_train = rbind(results_train, data.frame(
    dataset = k,
    loglik = loglik_train,
    MAE_mu = MAE_mu_train,
    MSE_mu = MSE_mu_train,
    MAE_phi = MAE_phi_train,
    MSE_phi = MSE_phi_train
  ))
  
  results_test = rbind(results_test, data.frame(
    dataset = k,
    loglik = loglik_test,
    MAE_mu = MAE_mu_test,
    MSE_mu = MSE_mu_test,
    MAE_phi = MAE_phi_test,
    MSE_phi = MSE_phi_test
  ))
}



write.csv(results_train, file.path(base_path, "NN5100restrain.csv"), row.names = FALSE)
write.csv(results_test,  file.path(base_path, "NN5100restest.csv"),  row.names = FALSE)