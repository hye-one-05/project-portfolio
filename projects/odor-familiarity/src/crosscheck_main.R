# Independent implementation check of the prespecified main crossed model.
suppressPackageStartupMessages(library(lme4))
suppressPackageStartupMessages(library(jsonlite))
args <- commandArgs(trailingOnly=TRUE)
if (length(args)) {
  root <- normalizePath(args[1], winslash='/', mustWork=TRUE)
} else {
  script_path <- sub('^--file=', '', grep('^--file=', commandArgs(), value=TRUE)[1])
  root <- normalizePath(file.path(dirname(script_path), '..'), winslash='/', mustWork=TRUE)
}
d <- read.csv(file.path(root, 'data/processed/analysis.csv'), fileEncoding='UTF-8-BOM')
d$participant_id <- factor(d$participant_id)
d$odor_id <- factor(d$odor_id)
d$odor_set <- factor(d$odor_set)
d$random_group <- factor(d$random_group)
d$familiarity_within_10 <- d$familiarity_within / 10
d$familiarity_between_10 <- (d$familiarity_person_mean - 50) / 10
d$intensity_within_10 <- d$intensity_within / 10
d$intensity_between_10 <- (d$intensity_person_mean - 50) / 10
d$order_c <- d$odor_order - 5.5
started <- proc.time()[3]
m <- lmer(pleasantness ~ familiarity_within_10 + familiarity_between_10 +
          intensity_within_10 + intensity_between_10 + odor_set + order_c + random_group +
          (1|participant_id) + (1|odor_id), data=d, REML=FALSE,
          control=lmerControl(optimizer='bobyqa', optCtrl=list(maxfun=200000)), na.action=na.fail)
coef_table <- as.data.frame(coef(summary(m)))
coef_table$term <- rownames(coef_table)
rownames(coef_table) <- NULL
out <- list(engine='lme4', version=as.character(packageVersion('lme4')), r_version=R.version.string,
            formula=deparse(formula(m)), method='ML', n_rows=nrow(d),
            log_likelihood=as.numeric(logLik(m)), coefficients=coef_table,
            variance_components=as.data.frame(VarCorr(m)),
            singular=isSingular(m), convergence=m@optinfo$conv,
            elapsed_seconds=unname(proc.time()[3]-started))
write_json(out, file.path(root, 'results/models/main_lme4_crosscheck.json'),
           pretty=TRUE, auto_unbox=TRUE, digits=16, null='null')
print(coef_table[coef_table$term=='familiarity_within_10',])
cat('logLik:', as.numeric(logLik(m)), 'seconds:', out$elapsed_seconds, '\n')
