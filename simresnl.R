library(ggplot2)
dataNRtest = read.csv("C:\\Users\\Dell\\Desktop\\rscripts1\\rscripts\\datanl\\NRrestest.csv")
dataNRtrain = read.csv("C:\\Users\\Dell\\Desktop\\rscripts1\\rscripts\\datanl\\NRrestrain.csv")


dataNNtest1 = read.csv("C:\\Users\\Dell\\Desktop\\rscripts1\\rscripts\\datanl\\NN1100restest.csv")
dataNNtest2= read.csv("C:\\Users\\Dell\\Desktop\\rscripts1\\rscripts\\datanl\\NN2100restest.csv")
dataNNtest3 = read.csv("C:\\Users\\Dell\\Desktop\\rscripts1\\rscripts\\datanl\\NN3100restest.csv")
dataNNtest4 = read.csv("C:\\Users\\Dell\\Desktop\\rscripts1\\rscripts\\datanl\\NN4100restest.csv")
dataNNtest5 = read.csv("C:\\Users\\Dell\\Desktop\\rscripts1\\rscripts\\datanl\\NN5100restest.csv")

dataNNtrain1 = read.csv("C:\\Users\\Dell\\Desktop\\rscripts1\\rscripts\\datanl\\NN1100restrain.csv")
dataNNtrain2= read.csv("C:\\Users\\Dell\\Desktop\\rscripts1\\rscripts\\datanl\\NN2100restrain.csv")
dataNNtrain3 = read.csv("C:\\Users\\Dell\\Desktop\\rscripts1\\rscripts\\datanl\\NN3100restrain.csv")
dataNNtrain4 = read.csv("C:\\Users\\Dell\\Desktop\\rscripts1\\rscripts\\datanl\\NN4100restrain.csv")
dataNNtrain5 = read.csv("C:\\Users\\Dell\\Desktop\\rscripts1\\rscripts\\datanl\\NN5100restrain.csv")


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





