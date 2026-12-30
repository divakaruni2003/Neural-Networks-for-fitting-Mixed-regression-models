library(ggplot2)
dataNRtest = read.csv("C:\\Users\\Dell\\Desktop\\rscripts1\\rscripts\\data\\NRrestest.csv")
dataNRtrain = read.csv("C:\\Users\\Dell\\Desktop\\rscripts1\\rscripts\\data\\NRrestrain.csv")


dataNNtest1 = read.csv("C:\\Users\\Dell\\Desktop\\rscripts1\\rscripts\\data\\NN20restest.csv")
dataNNtest2= read.csv("C:\\Users\\Dell\\Desktop\\rscripts1\\rscripts\\data\\NN140restest.csv")
dataNNtest3 = read.csv("C:\\Users\\Dell\\Desktop\\rscripts1\\rscripts\\data\\NN1100restest.csv")
dataNNtest4 = read.csv("C:\\Users\\Dell\\Desktop\\rscripts1\\rscripts\\data\\NN2100restest.csv")
dataNNtest5 = read.csv("C:\\Users\\Dell\\Desktop\\rscripts1\\rscripts\\data\\NN3100restest.csv")

dataNNtrain1 = read.csv("C:\\Users\\Dell\\Desktop\\rscripts1\\rscripts\\data\\NN20restrain.csv")
dataNNtrain2= read.csv("C:\\Users\\Dell\\Desktop\\rscripts1\\rscripts\\data\\NN140restrain.csv")
dataNNtrain3 = read.csv("C:\\Users\\Dell\\Desktop\\rscripts1\\rscripts\\data\\NN1100restrain.csv")
dataNNtrain4 = read.csv("C:\\Users\\Dell\\Desktop\\rscripts1\\rscripts\\data\\NN2100restrain.csv")
dataNNtrain5 = read.csv("C:\\Users\\Dell\\Desktop\\rscripts1\\rscripts\\data\\NN3100restrain.csv")


dataNNtest = rbind(dataNNtest1, dataNNtest2,dataNNtest3,dataNNtest4,dataNNtest5)
dataNNtrain = rbind(dataNNtrain1, dataNNtrain2,dataNNtrain3,dataNNtrain4,dataNNtrain5)
head(dataNNtest)
head(dataNRtest)


restest = data.frame(
  neg_loglik = c(-dataNNtest$loglik, -dataNRtest$loglik),
  Model = factor(c(
    rep("NN", nrow(dataNNtest)),
    rep("NR", nrow(dataNRtest))
  ))
)

ggplot(restest, aes(x = Model, y = neg_loglik, color = Model)) +
  geom_jitter(width = 0.15, size = 2, alpha = 0.7) +
  labs(
    x = "Model",
    y = "Negative log-likelihood"
  ) +
  theme_minimal() +
  theme(legend.position = "none")

restrain = data.frame(
  neg_loglik = c(-dataNNtrain$loglik, -dataNRtrain$loglik),
  Model = factor(c(
    rep("NN", nrow(dataNNtest)),
    rep("NR", nrow(dataNRtest))
  ))
)


ggplot(restrain, aes(x = Model, y = neg_loglik, color = Model)) +
  geom_jitter(width = 0.15, size = 2, alpha = 0.7) +
  labs(
    x = "Model",
    y = "Negative log-likelihood"
  ) +
  theme_minimal() +
  theme(legend.position = "none")



resmsetestmu = data.frame(
  MSE_mu = c(dataNNtest$MAE_mu, dataNRtest$MAE_mu),
  Model = factor(c(
    rep("NN", nrow(dataNNtest)),
    rep("NR", nrow(dataNRtest))
  ))
)

ggplot(resmsetestmu, aes(x = Model, y = MSE_mu, fill = Model)) +
  geom_boxplot(alpha = 0.7) +
  labs(
    x = "Model",
    y = "MAE mu",
  ) +
  theme_minimal() +
  theme(legend.position = "none")



resmsetestphi = data.frame(
  MSE_mu = c(dataNNtest$MAE_phi, dataNRtest$MAE_phi),
  Model = factor(c(
    rep("NN", nrow(dataNNtest)),
    rep("NR", nrow(dataNRtest))
  ))
)

ggplot(resmsetestphi, aes(x = Model, y = MSE_mu, fill = Model)) +
  geom_boxplot(alpha = 0.7) +
  labs(
    x = "Model",
    y = "MAE phi",
  ) +
  theme_minimal() +
  theme(legend.position = "none")




