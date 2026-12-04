suppressPackageStartupMessages(library(lme4))
suppressPackageStartupMessages(library(jsonlite))
work <- commandArgs(trailingOnly=TRUE)[1]
d <- read.csv(file.path(work,'data.csv'),stringsAsFactors=FALSE)
for (v in c('participant_id','odor_id','odor_set','random_group')) d[[v]] <- factor(d[[v]])
out <- file.path(work,'output'); dir.create(out,showWarnings=FALSE)
js <- function(x,name) write_json(x,file.path(out,paste0(name,'.json')),auto_unbox=TRUE,pretty=TRUE,digits=16,null='null',na='null')
base <- 'b1_w+b2_w+b3_w+b1_b+b2_b+b3_b+i10_w+i10_b+i10sq_w+i10sq_b+odor_set+order_c+random_group'
fixed <- c(food_main=paste0(base,'+food_w+food_b'),
  food_interaction=paste0(base,'+food_w+food_b+food_b1_w+food_b2_w+food_b3_w+food_b1_b+food_b2_b+food_b3_b'))
predictions <- list(); diagnostics <- list()
for (k in 1:5) {
 tr <- droplevels(d[d$fold!=k,]); te <- d[d$fold==k,]
 stopifnot(length(intersect(unique(tr$participant_id),unique(te$participant_id)))==0)
 stopifnot(all(unique(te$odor_id) %in% unique(tr$odor_id)))
 for (name in names(fixed)) {
  id <- paste0('CV',k,'_',name); cat('START',id,'\n'); flush.console()
  warns <- character(); started <- proc.time()[3]
  m <- withCallingHandlers(lmer(as.formula(paste('pleasantness~',fixed[[name]],'+(1|participant_id)+(1|odor_id)')),
    data=tr,REML=FALSE,na.action=na.fail,
    control=lmerControl(optimizer='bobyqa',optCtrl=list(maxfun=200000))),
    warning=function(w) {warns <<- c(warns,conditionMessage(w)); invokeRestart('muffleWarning')})
  conv <- m@optinfo$conv
  ok <- is.null(conv$lme4$messages) && (is.null(conv$opt)||all(conv$opt==0))
  diagnostics[[id]] <- list(name=id,n=nrow(tr),test_n=nrow(te),converged=ok,singular=isSingular(m),
    warnings=unique(warns),fixed_columns=ncol(getME(m,'X')),fixed_rank=qr(getME(m,'X'))$rank,
    elapsed_seconds=unname(proc.time()[3]-started),formula=paste(deparse(formula(m)),collapse=' '))
  if (!ok) stop(paste('Convergence failed',id))
  stopifnot(length(fixef(m,add.dropped=TRUE))==ncol(getME(m,'X')))
  js(list(diagnostics=diagnostics[[id]],coefficients=data.frame(term=names(fixef(m)),estimate=unname(fixef(m))),
    variance_components=as.data.frame(VarCorr(m))),id)
  saveRDS(m,file.path(out,paste0(id,'.rds')))
  pred <- predict(m,newdata=te,re.form=~(1|odor_id),allow.new.levels=FALSE)
  predictions[[id]] <- data.frame(source_record_id=te$source_record_id,participant_id=te$participant_id,
    odor_id=te$odor_id,food=te$food,fold=k,model=name,observed=te$pleasantness,prediction=unname(pred))
  cat('DONE',id,'seconds=',unname(proc.time()[3]-started),'\n'); flush.console()
 }
}
write.csv(do.call(rbind,predictions),file.path(out,'predictions.csv'),row.names=FALSE)
js(diagnostics,'model_diagnostics')
js(list(r_version=R.version.string,lme4=as.character(packageVersion('lme4')),
  baseline='Reused identical original OOF familiarity predictions; not refitted',
  new_fits=10),'settings')
cat('ALL COMPLETE\n')
