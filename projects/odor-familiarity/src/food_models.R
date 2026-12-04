suppressPackageStartupMessages(library(lme4))
suppressPackageStartupMessages(library(jsonlite))
suppressPackageStartupMessages(library(splines))
work <- commandArgs(trailingOnly=TRUE)[1]
d <- read.csv(file.path(work,'data.csv'),stringsAsFactors=FALSE)
out <- file.path(work,'output'); dir.create(out,showWarnings=FALSE)
csv <- function(x,name) write.csv(x,file.path(out,paste0(name,'.csv')),row.names=FALSE)
js <- function(x,name) write_json(x,file.path(out,paste0(name,'.json')),auto_unbox=TRUE,pretty=TRUE,digits=16,null='null',na='null')
for (v in c('participant_id','odor_id','odor_set','random_group')) d[[v]] <- factor(d[[v]])
B <- ns(d$familiarity,knots=c(33,67),Boundary.knots=c(1,100))
ref <- as.numeric(ns(50,knots=c(33,67),Boundary.knots=c(1,100)))
betweenwithin <- function(name,x) {
  m <- ave(x,d$participant_id,FUN=mean)
  d[[paste0(name,'_w')]] <<- x-m
  d[[paste0(name,'_b')]] <<- m
}
for (j in 1:3) {
  name <- paste0('b',j)
  d[[name]] <- B[,j]-ref[j]
  d[[paste0('food_',name)]] <- d$food*d[[name]]
  betweenwithin(name,d[[name]])
  betweenwithin(paste0('food_',name),d[[paste0('food_',name)]])
}
d$i10 <- (d$intensity-50)/10
d$i10sq <- d$i10^2
d$f10 <- (d$familiarity-50)/10
betweenwithin('i10',d$i10); betweenwithin('i10sq',d$i10sq)
betweenwithin('food',d$food)
csv(d,'design_data')
grid <- data.frame(familiarity=1:100)
G <- ns(grid$familiarity,knots=c(33,67),Boundary.knots=c(1,100))
for (j in 1:3) grid[[paste0('b',j)]] <- G[,j]-ref[j]
csv(grid,'spline_grid')

base <- 'b1_w+b2_w+b3_w+b1_b+b2_b+b3_b+i10_w+i10_b+i10sq_w+i10sq_b+odor_set+order_c+random_group'
fixed <- c(familiarity=base,food_main=paste0(base,'+food_w+food_b'),
  food_interaction=paste0(base,'+food_w+food_b+food_b1_w+food_b2_w+food_b3_w+food_b1_b+food_b2_b+food_b3_b'))
diagnostics <- list(); predictions <- list(); checks <- list()
for (k in 1:5) {
  tr <- droplevels(d[d$fold!=k,]); te <- d[d$fold==k,]
  stopifnot(length(intersect(unique(tr$participant_id),unique(te$participant_id)))==0)
  stopifnot(all(unique(te$odor_id) %in% unique(tr$odor_id)))
  checks[[k]] <- data.frame(fold=k,train_n=nrow(tr),test_n=nrow(te),
    train_people=length(unique(tr$participant_id)),test_people=length(unique(te$participant_id)),
    participant_overlap=0,unseen_test_odors=0)
  for (name in names(fixed)) {
    id <- paste0('CV',k,'_',name); cat('START',id,'\n'); flush.console()
    warnings <- character(); started <- proc.time()[3]
    m <- withCallingHandlers(lmer(as.formula(paste('pleasantness~',fixed[[name]],'+(1|participant_id)+(1|odor_id)')),
      data=tr,REML=FALSE,na.action=na.fail,
      control=lmerControl(optimizer='bobyqa',optCtrl=list(maxfun=200000))),
      warning=function(w) {warnings <<- c(warnings,conditionMessage(w)); invokeRestart('muffleWarning')})
    conv <- m@optinfo$conv
    ok <- is.null(conv$lme4$messages) && (is.null(conv$opt)||all(conv$opt==0))
    cf <- fixef(m); vc <- as.matrix(vcov(m)); se <- sqrt(diag(vc))
    diagnostics[[id]] <- list(name=id,n=nrow(tr),converged=ok,singular=isSingular(m),warnings=unique(warnings),
      convergence_messages=conv$lme4$messages,fixed_columns=ncol(getME(m,'X')),fixed_rank=qr(getME(m,'X'))$rank,
      formula=paste(deparse(formula(m)),collapse=' '),log_likelihood=as.numeric(logLik(m)),aic=AIC(m),
      elapsed_seconds=unname(proc.time()[3]-started))
    js(list(diagnostics=diagnostics[[id]],coefficients=data.frame(term=names(cf),estimate=unname(cf),se=se),
      variance_components=as.data.frame(VarCorr(m))),id)
    saveRDS(m,file.path(out,paste0(id,'.rds')))
    if (!ok) stop(paste('Convergence failed',id))
    if (ncol(getME(m,'X'))!=length(fixef(m,add.dropped=TRUE))) stop('Rank deficiency')
    pr <- predict(m,newdata=te,re.form=~(1|odor_id),allow.new.levels=FALSE)
    predictions[[id]] <- data.frame(source_record_id=te$source_record_id,participant_id=te$participant_id,
      odor_id=te$odor_id,food=te$food,fold=k,model=name,observed=te$pleasantness,prediction=unname(pr))
    cat('DONE',id,'singular=',isSingular(m),'seconds=',unname(proc.time()[3]-started),'\n'); flush.console()
  }
}
csv(do.call(rbind,predictions),'cross_validation_predictions')
csv(do.call(rbind,checks),'cross_validation_fold_checks')
js(diagnostics,'cv_model_diagnostics')
js(list(r_version=R.version.string,lme4=as.character(packageVersion('lme4')),
  knots=c(33,67),boundary=c(1,100),prediction_random_effects='learned odor intercept only; new person intercept zero',
  basis_decomposition='Each spline, intensity, food and interaction predictor split into person mean and deviation'), 'r_settings')
cat('ALL COMPLETE\n')
