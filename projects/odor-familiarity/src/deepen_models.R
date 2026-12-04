suppressPackageStartupMessages(library(lme4))
suppressPackageStartupMessages(library(jsonlite))
suppressPackageStartupMessages(library(splines))
args <- commandArgs(trailingOnly=TRUE)
work <- args[1]
d <- read.csv(file.path(work,'data.csv'), stringsAsFactors=FALSE)
for (v in c('participant_id','odor_id','odor_set','random_group')) d[[v]] <- factor(d[[v]])
outdir <- file.path(work,'output'); dir.create(outdir,showWarnings=FALSE)
savecsv <- function(x,name) write.csv(x,file.path(outdir,paste0(name,'.csv')),row.names=FALSE)
savejson <- function(x,name) write_json(x,file.path(outdir,paste0(name,'.json')),auto_unbox=TRUE,pretty=TRUE,digits=16,null='null',na='null')
fw <- 'familiarity_within_10'; fb <- 'familiarity_between_10'
iw <- 'intensity_within_10'; ib <- 'intensity_between_10'
context <- 'odor_set + order_c + random_group'
linear <- paste(fw,fb,iw,ib,context,sep=' + ')
spline <- paste('fw_ns1 + fw_ns2 + fw_ns3',fb,iw,ib,context,sep=' + ')
random <- '(1 + familiarity_within_10 | participant_id) + (1 + familiarity_within_10 | odor_id)'
ri <- '(1|participant_id) + (1|odor_id)'
B <- ns(d$familiarity,knots=c(33,67),Boundary.knots=c(1,100))
for (j in 1:3) d[[paste0('fw_ns',j)]] <- B[,j] - ave(B[,j],d$participant_id,FUN=mean)
fits <- list(); diagnostics <- list()
fitone <- function(name,fixed,random_terms=random,data=d) {
  cat('START',name,'n=',nrow(data),'\n'); flush.console()
  msgs <- character(); started <- proc.time()[3]
  m <- withCallingHandlers(lmer(as.formula(paste('pleasantness ~',fixed,'+',random_terms)),
       data=data,REML=FALSE,na.action=na.fail,
       control=lmerControl(optimizer='bobyqa',optCtrl=list(maxfun=200000))),
       warning=function(w) {msgs <<- c(msgs,conditionMessage(w)); invokeRestart('muffleWarning')})
  conv <- m@optinfo$conv
  converged <- is.null(conv$lme4$messages) && (is.null(conv$opt)||all(conv$opt==0))
  if (!is.null(conv$lme4$messages)) msgs <- c(msgs,unlist(conv$lme4$messages))
  vc <- as.matrix(vcov(m)); cf <- fixef(m); se <- sqrt(diag(vc))
  info <- list(name=name,formula=deparse(formula(m)),n=nrow(data),
    participants=length(unique(data$participant_id)),odors=length(unique(data$odor_id)),
    converged=converged,singular=isSingular(m),warnings=unique(msgs),
    fixed_rank=qr(getME(m,'X'))$rank,fixed_columns=ncol(getME(m,'X')),
    log_likelihood=as.numeric(logLik(m)),aic=AIC(m),bic=BIC(m),
    elapsed_seconds=unname(proc.time()[3]-started),coefficient_names=names(cf),
    coefficients=data.frame(term=names(cf),estimate=unname(cf),se=se,
       ci_lower=cf-qnorm(.975)*se,ci_upper=cf+qnorm(.975)*se),
    covariance=unname(vc),variance_components=as.data.frame(VarCorr(m)))
  savejson(info,name); saveRDS(m,file.path(outdir,paste0(name,'.rds')))
  diagnostics[[name]] <<- info[c('name','n','participants','odors','converged','singular','warnings','fixed_rank','fixed_columns','log_likelihood','aic','bic','elapsed_seconds')]
  if (!converged) stop(paste('Model did not converge:',name))
  cat('DONE',name,'singular=',isSingular(m),'elapsed=',info$elapsed_seconds,'\n'); flush.console()
  m
}
lrt <- function(a,b,name) {
  ll0 <- logLik(a); ll1 <- logLik(b)
  k <- attr(ll1,'df')-attr(ll0,'df'); stat <- 2*as.numeric(ll1-ll0)
  stopifnot(nobs(a)==nobs(b),k>0,stat > -1e-5)
  # Verify nesting of fixed-effect design spaces, rather than just counting terms.
  x0 <- getME(a,'X'); x1 <- getME(b,'X')
  nested_error <- max(abs(qr.resid(qr(x1),x0)))
  stopifnot(nested_error<1e-7)
  data.frame(test=name,lr=stat,df=k,p_value=pchisq(stat,k,lower.tail=FALSE),
    aic_reduction=AIC(a)-AIC(b),nesting_max_error=nested_error)
}

m0 <- fitone('D0_linear_random_slopes',linear)
m1 <- fitone('D1_familiarity_spline',spline)
qextra <- 'intensity_sq_within + intensity_sq_between'
m0q <- fitone('D0q_linear_quadratic_intensity',paste(linear,qextra,sep=' + '))
m1q <- fitone('D1q_spline_quadratic_intensity',paste(spline,qextra,sep=' + '))
test_nl <- lrt(m0,m1,'familiarity_nonlinearity')
test_nlq <- lrt(m0q,m1q,'nonlinearity_quadratic_intensity_sensitivity')
cf <- fixef(m1); vc <- as.matrix(vcov(m1)); inds <- match(paste0('fw_ns',1:3),names(cf))
grid <- seq(7,100,by=1)
G <- ns(grid,knots=c(33,67),Boundary.knots=c(1,100))
ref <- as.numeric(ns(50,knots=c(33,67),Boundary.knots=c(1,100)))
delta <- sweep(G,2,ref)
est <- as.numeric(delta %*% cf[inds]); se <- sqrt(rowSums((delta %*% vc[inds,inds]) * delta))
savecsv(data.frame(familiarity=grid,difference_from_50=est,se=se,ci_lower=est-qnorm(.975)*se,ci_upper=est+qnorm(.975)*se),'nonlinear_curve')
intervals <- data.frame(from=c(10,40,80),to=c(20,50,90))
A <- ns(intervals$to,knots=c(33,67),Boundary.knots=c(1,100))-ns(intervals$from,knots=c(33,67),Boundary.knots=c(1,100))
est <- as.numeric(A%*%cf[inds]); se <- sqrt(rowSums((A%*%vc[inds,inds])*A))
savecsv(cbind(intervals,estimate=est,se=se,ci_lower=est-qnorm(.975)*se,ci_upper=est+qnorm(.975)*se),'nonlinear_10point_contrasts')

# Participant-disjoint norm construction; never group a rating using its own outcome.
people <- unique(d[,c('participant_id','odor_set')]); people <- people[order(people$participant_id),]
stopifnot(!anyDuplicated(people$participant_id))
set.seed(20261017); people$norm <- FALSE
for (s in levels(people$odor_set)) {
 idx <- which(people$odor_set==s)
 people$norm[sample(idx,floor(length(idx)/2))] <- TRUE
}
norm_ids <- people$participant_id[people$norm]
normd <- d[d$participant_id %in% norm_ids,]; testd <- droplevels(d[!d$participant_id %in% norm_ids,])
stopifnot(length(intersect(unique(normd$participant_id),unique(testd$participant_id)))==0)
norms <- aggregate(pleasantness~odor_id,normd,function(x)c(n=length(x),mean=mean(x),sd=sd(x)))
norms <- data.frame(odor_id=norms$odor_id,n=norms$pleasantness[,'n'],mean=norms$pleasantness[,'mean'],sd=norms$pleasantness[,'sd'])
stopifnot(min(norms$n)>=10,all(levels(testd$odor_id) %in% norms$odor_id))
testd$valence_z <- (norms$mean[match(testd$odor_id,norms$odor_id)]-50)/20
savecsv(norms,'independent_odor_norms'); savecsv(people,'participant_norm_split')
modfixed <- paste(linear,'odor_id',sep=' + ')
modrandom <- '(1 + familiarity_within_10 | participant_id) + (0 + familiarity_within_10 | odor_id)'
mm0 <- fitone('D2a_norm_no_interaction',modfixed,modrandom,testd)
mm1 <- fitone('D2b_norm_interaction',paste(modfixed,'familiarity_within_10:valence_z',sep=' + '),modrandom,testd)
test_mod <- lrt(mm0,mm1,'independent_norm_moderation')
primary_tests <- rbind(test_nl,test_mod); primary_tests$p_holm <- p.adjust(primary_tests$p_value,'holm')
savecsv(primary_tests,'primary_tests'); savecsv(test_nlq,'nonlinear_sensitivity_test')
cf <- fixef(mm1); vc <- as.matrix(vcov(mm1))
intname <- 'familiarity_within_10:valence_z'
grid <- seq(min(norms$mean),max(norms$mean),length.out=101)
A <- matrix(0,length(grid),length(cf),dimnames=list(NULL,names(cf))); A[,fw] <- 1; A[,intname] <- (grid-50)/20
est <- as.numeric(A%*%cf); se <- sqrt(rowSums((A%*%vc)*A))
savecsv(data.frame(norm_pleasantness=grid,slope_per10=est,se=se,ci_lower=est-qnorm(.975)*se,ci_upper=est+qnorm(.975)*se),'moderation_curve')
savejson(list(norm_participants=length(unique(normd$participant_id)),norm_rows=nrow(normd),
 test_participants=length(unique(testd$participant_id)),test_rows=nrow(testd),
 min_norm_n=min(norms$n),norm_range=range(norms$mean),interaction_coefficient=cf[intname],
 conditional_on_estimated_norms=TRUE),'norm_split_summary')

# Distinguish valence moderation from familiarity's own nonlinearity.
mm2 <- fitone('D2c_spline_norm_no_interaction',paste(spline,'odor_id',sep=' + '),modrandom,testd)
mm3 <- fitone('D2d_spline_norm_interaction',paste(spline,'odor_id + familiarity_within_10:valence_z',sep=' + '),modrandom,testd)
savecsv(lrt(mm2,mm3,'norm_moderation_after_familiarity_nonlinearity'),'moderation_nonlinear_sensitivity_test')
cf <- fixef(mm3); vc <- as.matrix(vcov(mm3))
basecontrast <- as.numeric(ns(50,knots=c(33,67),Boundary.knots=c(1,100))-ns(40,knots=c(33,67),Boundary.knots=c(1,100)))
A <- matrix(0,length(grid),length(cf),dimnames=list(NULL,names(cf)))
for (j in 1:3) A[,paste0('fw_ns',j)] <- basecontrast[j]
A[,intname] <- (grid-50)/20
est <- as.numeric(A%*%cf); se <- sqrt(rowSums((A%*%vc)*A))
savecsv(data.frame(norm_pleasantness=grid,slope_per10=est,se=se,ci_lower=est-qnorm(.975)*se,ci_upper=est+qnorm(.975)*se),'moderation_nonlinear_curve')

# Partial pooling: descriptive conditional estimates, not individual hypothesis tests.
re <- ranef(m0,condVar=TRUE); hetero <- list()
for (group in c('participant_id','odor_id')) {
 r <- re[[group]]; conditional <- attr(r,'postVar')
 hetero[[group]] <- data.frame(group=group,id=rownames(r),slope=fixef(m0)[fw]+r[[fw]],
     conditional_sd=sqrt(conditional[2,2,]))
}
savecsv(do.call(rbind,hetero),'random_slope_shrinkage')

# New participants, familiar stimulus set. No target outcome is used to compute predictors.
set.seed(20261017); people$fold <- NA_integer_
for (s in levels(people$odor_set)) {
 idx <- which(people$odor_set==s)
 people$fold[sample(idx)] <- rep(1:5,length.out=length(idx))
}
savecsv(people[,c('participant_id','odor_set','fold')],'participant_cv_folds')
d$fold <- people$fold[match(d$participant_id,people$participant_id)]
cvfixed <- c(baseline=paste(iw,ib,context,sep=' + '),linear=linear,spline=spline)
predictions <- list(); foldmeta <- list()
for (k in 1:5) {
 train <- droplevels(d[d$fold!=k,]); test <- d[d$fold==k,]
 stopifnot(length(intersect(unique(train$participant_id),unique(test$participant_id)))==0)
 stopifnot(all(unique(test$odor_id) %in% unique(train$odor_id)))
 foldmeta[[k]] <- data.frame(fold=k,train_n=nrow(train),test_n=nrow(test),
     train_people=length(unique(train$participant_id)),test_people=length(unique(test$participant_id)),unseen_test_odors=0)
 for (name in names(cvfixed)) {
   fit <- fitone(paste0('CV',k,'_',name),cvfixed[[name]],ri,train)
   pred <- predict(fit,newdata=test,re.form=~(1|odor_id),allow.new.levels=FALSE)
   predictions[[paste(k,name)]] <- data.frame(source_record_id=test$source_record_id,
      participant_id=test$participant_id,odor_id=test$odor_id,fold=k,model=name,
      observed=test$pleasantness,prediction=unname(pred))
 }
}
savecsv(do.call(rbind,predictions),'cross_validation_predictions')
savecsv(do.call(rbind,foldmeta),'cross_validation_fold_checks')
savejson(diagnostics,'model_diagnostics')
savejson(list(seed=20261017,knots=c(33,67),boundary_knots=c(1,100),
 r_version=R.version.string,lme4=as.character(packageVersion('lme4')),
 inference='Exploratory; model-based Wald and nested fixed-effect ML LRT',
 normative_split='Disjoint participants, half per odor set',
 prediction_target='Unseen participant with measured familiarity/intensity; odors observed in training',
 resampling_unit='participant_id'),'analysis_settings')
cat('ALL COMPLETE\n')
