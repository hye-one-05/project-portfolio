# Fit one model from an ASCII staging directory; read-only source data.
suppressPackageStartupMessages(library(lme4))
suppressPackageStartupMessages(library(jsonlite))
root <- commandArgs(trailingOnly=TRUE)[1]
config <- fromJSON(file.path(root, 'config.json'))
d <- read.csv(file.path(root, 'data.csv'), fileEncoding='UTF-8-BOM')
for (v in c('participant_id','odor_id','odor_set','random_group')) d[[v]] <- factor(d[[v]])
random <- if (config$crossed) '(1|participant_id) + (1|odor_id)' else '(1|participant_id)'
if (isTRUE(config$random_slopes)) random <- '(1 + familiarity_within_10 | participant_id) + (1 + familiarity_within_10 | odor_id)'
model_formula <- as.formula(paste(config$formula, '+', random))
messages <- character()
started <- proc.time()[3]
m <- withCallingHandlers(
  lmer(model_formula, data=d, REML=FALSE, na.action=na.fail,
       control=lmerControl(optimizer='bobyqa', optCtrl=list(maxfun=200000))),
  warning=function(w) { messages <<- c(messages, conditionMessage(w)); invokeRestart('muffleWarning') }
)
conv <- m@optinfo$conv
converged <- is.null(conv$lme4$messages) && (is.null(conv$opt) || all(conv$opt==0))
if (!is.null(conv$lme4$messages)) messages <- c(messages, unlist(conv$lme4$messages))
coefficients <- coef(summary(m))
out <- list(engine='lme4', engine_version=as.character(packageVersion('lme4')),
            r_version=R.version.string, converged=converged, warnings=unique(messages),
            singular=isSingular(m), log_likelihood=as.numeric(logLik(m)), aic=AIC(m), bic=BIC(m),
            coefficient_order=rownames(coefficients), estimates=unname(fixef(m)),
            standard_errors=unname(coefficients[,'Std. Error']), covariance=unname(as.matrix(vcov(m))),
            variance_components=as.data.frame(VarCorr(m)),
            fixed_effect_rank=qr(getME(m,'X'))$rank, fixed_effect_columns=ncol(getME(m,'X')),
            elapsed_seconds=unname(proc.time()[3]-started))
write_json(out, file.path(root, 'result.json'), auto_unbox=TRUE, pretty=TRUE, digits=16, null='null')
write.csv(data.frame(source_record_id=d$source_record_id,
                     fixed_prediction=predict(m,re.form=NA), conditional_prediction=predict(m)),
          file.path(root,'predictions.csv'),row.names=FALSE)
writeLines(capture.output(summary(m)),file.path(root,'summary.txt'))
