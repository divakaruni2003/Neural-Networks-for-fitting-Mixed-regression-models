library(gamlss)
vidata=read.csv("C:\\Users\\Dell\\Downloads\\vidscsv.csv")
vidataN=vidata[-c(7,8,9)]

vidataN=vidata[-c(7,8,9)]
table(vidataN$gen)
table(vidataN$veh_age)

table(vidataN$agecat)
summary(vidataN)
vidataN$veh_age=as.factor(vidataN$veh_age)
vidataN$gen=as.factor(vidataN$gen)
vidataN$agecat=as.factor(vidataN$agecat)
mf <- model.frame(clmsize ~  exposure +veh_age+gen+agecat , data=vidataN)
y <- model.response(mf, "numeric")
y<-as.numeric(y)
X1 <- model.matrix(clmsize ~  exposure +veh_age+gen+agecat , data=vidataN)
X1

X2 <- model.matrix(clmsize ~ exposure+veh_age+gen+agecat , data=vidataN) 
colnames(X2) <- paste(colnames(X2), "_s", sep="")
p <- ncol(X1) 
p
X <- cbind(X1, X2)
if (any(is.na(cbind(y, X)))) stop("Some data are missing!")


n = length(y)


expglm = gamlss(y~X1-1, family = EXP,   data = vidataN)
beta1.old =  coef(expglm,"mu") 
mu.start = exp(X1 %*% beta1.old)
mu.par = mu.start
beta2.old <-    c(1, rep(0, ncol(X) - p - 1))    
beta2.old[1] <- 1 
phi.par.start= exp(X2 %*% beta2.old)                                           
phi.par = phi.par.start 


################################################################################
#1) EM Algorithm for the Pareto Model
################################################################################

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

Sjll2.pareto <- function(y,mu,phi) {
sum(dpareto(y,mu,phi,log = TRUE) )
  }
  
epsylon = 10^(-12)
s=rep(0,n)  
t=rep(0,n)
w1=rep(0,n)
w2=rep(0,n)
w3= rep(0,n)
liknew<-0
iter<-0
end<-0

while (end==0) {
iter<-iter+1
lik<-0
for (i in 1:n) {
s[i]= (phi.par[i]+2)/((phi.par[i])+(y[i]/mu.par[i]))  
t[i]=log((phi.par[i])+(y[i]/mu.par[i]))-digamma(phi.par[i]+2) 
lik<-lik+  Sjll2.pareto(y[i], mu.par[i],phi.par[i])
                }
g_beta1 <-  t(X1) %*%((y*s/mu.par )-1)             
W1 <- matrix(rep(0,n^2),ncol=n)
for (i in 1:n)  W1[i,i] <-  - (y[i]*s[i])/mu.par[i]
G_beta1 <- t(X1) %*% W1 %*% X1
beta.new1 <- beta1.old - solve(G_beta1) %*% g_beta1
beta1.old <- beta.new1 
mu.par = exp(X1 %*% beta1.old) 
#print(summary(mu.par))
g_beta2 <-  t(X2) %*%((log(phi.par) + 1 + (1/phi.par) - digamma(phi.par + 1) - s - t)*phi.par  )
W2 <- matrix(rep(0,n^2),ncol=n)
for (i in 1:n)  W2[i,i] <-  phi.par[i] * (log(phi.par[i]) + 1 + (1/phi.par[i]) - digamma(phi.par[i] + 1) - s[i] - t[i]) + ((phi.par[i]^2) * 
                                                                                           ( (1/phi.par[i]) - 1/(phi.par[i]^2) - trigamma(phi.par[i] + 1)))
G_beta2 <- t(X2) %*% W2 %*% X2
beta.new2 <- beta2.old - solve(G_beta2) %*% g_beta2
beta2.old <- beta.new2
phi.par = exp(X2 %*% beta2.old)
#print(summary(phi.par))
if (abs((liknew-lik)/lik) < epsylon) end<-10
if (iter>2000) end<-10
liknew<-lik
print(liknew)                                        
              }
beta1=   beta1.old
beta2=   beta2.old
liknew
df=14
outlist_Pareto = list(Mu_Coefficients=beta1,Phi_coefficients=beta2,
n.iter = iter,  df=14, residual_df=986, likelihood.values = lik, 
Deviance=-2*liknew, AIC=-2*liknew+2*df,SBC=-2*liknew+log(length(y))*df )



mu_hat   =  exp(X1 %*% beta1)
phi_hat  =  exp(X2 %*% beta2)
n <- length(y)
u <- numeric(n)
for(i in 1:n)
{
  u[i] <- 1 - (1 + y[i]/(phi_hat[i]*mu_hat[i]))^(-(phi_hat[i]+1))
}
r <- qnorm(u)
qqnorm(r,
       main="NR EIG",
       pch=19,
       col="blue")

qqline(r,col="red",lwd=2)


