# Stage5 isolated R diagnostics bridge (no writes to any historical files)
# Rscript --vanilla imbalancekit_diagnostics_bridge.R METHOD UGO_CLASSIFIER X_IN Y_IN
#    X_OUT Y_OUT X_SYN Y_SYN SEED REPEATS WARMUP OVERRIDES
# OVERRIDES: semicolon-separated key=value, restricted to known, documented parameters.
args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 13L) {
  stop(sprintf('Expected 13 arguments; got %d', length(args)))
}
method <- args[[1]]
ugo_classifier <- args[[2]]
x_in <- args[[3]]
y_in <- args[[4]]
x_out <- args[[5]]
y_out <- args[[6]]
x_syn_out <- args[[7]]
y_syn_out <- args[[8]]
seed <- as.integer(args[[9]])
repeats <- as.integer(args[[10]])
warmup <- as.integer(args[[11]])
settings <- args[[12]]
run_label <- args[[13]]
if (is.na(seed) || is.na(repeats) || is.na(warmup) || repeats < 1L || warmup < 0L) {
  stop('Invalid seed/repeats/warmup')
}
if (!requireNamespace('imbalanceKit', quietly = TRUE)) {
  stop('imbalanceKit must be installed offline before execution')
}
if (as.character(packageVersion('imbalanceKit')) != '0.2.0') {
  stop('Require imbalanceKit 0.2.0 to match Stage3, observed version: ',
       as.character(packageVersion('imbalanceKit')))
}
x_df <- read.csv(x_in, check.names = FALSE)
x <- as.matrix(x_df)
storage.mode(x) <- 'double'
if (any(!is.finite(x))) stop('Nonfinite training features')
y_raw <- as.character(read.csv(y_in, colClasses='character')[[1]])
if (length(y_raw) != nrow(x)) stop('Shape mismatch')
y <- factor(y_raw, levels = sort(unique(y_raw)))
if (nlevels(y) < 2L) stop('At least two classes required')

base <- switch(method,
  MCSMOTE = list(x=x, y=y, thresh_qntl=0.1, ovRate=1, tol=1e-4, max_iter=1000L),
  VSSMOTE = list(x=x, y=y, k=5L, k1=2L, k2=5L, ovRate=1),
  GQEO = list(x=x, y=y, k=5L, check_planarity=TRUE, ovRate=1),
  LEAO = list(x=x, y=y, iters=50L, alpha=1, prob_type='bagging', k=3L,
              stop_prob=0.3, step_max=0.1, ovRate=1),
  UGO = list(x=x, y=y, type='SMOTE', classifier=ugo_classifier,
             prop_generate=0.1, prop_sampling=0.5, k_max=5L,
             k_noise=5L, pen_noise=1, k_after=1L,
             lambda_max=2.5, alpha=0.05),
  stop(paste('Unsupported method', method))
)
if (identical(method, 'UGO') && !(ugo_classifier %in% c('RF','LogReg'))) {
  stop('UGO allowed only with matching LR=LogReg or RF=RF internal classifiers')
}
# Prevent arbitrary R code or unsupported options from the command line.
allowed <- switch(method,
  MCSMOTE=c('thresh_qntl','tol','max_iter'),
  VSSMOTE=c('k','k1','k2'),
  GQEO=c('k','check_planarity'),
  LEAO=c('iters','alpha','prob_type','k','stop_prob','step_max'),
  UGO=c('prop_generate','prop_sampling','k_max','k_noise','pen_noise','k_after','alpha')
)
if (!identical(settings,'-')) {
  pairs <- strsplit(settings, ';', fixed=TRUE)[[1]]
  for (pair in pairs) {
    kv <- strsplit(pair, '=', fixed=TRUE)[[1]]
    if (length(kv) != 2L || !(kv[[1]] %in% allowed)) stop(paste('Bad override:',pair))
    key <- kv[[1]]
    value <- kv[[2]]
    if (key == 'prob_type') {
      if (!(value %in% c('bagging','logistic','knn','nb'))) stop('Invalid prob_type')
      val <- value
    } else if (key == 'check_planarity') {
      if (!(value %in% c('TRUE','FALSE'))) stop('Invalid check_planarity')
      val <- as.logical(value)
    } else {
      val <- suppressWarnings(as.numeric(value))
      if (!is.finite(val)) stop(paste('Invalid numeric override:', key))
      if (key %in% c('k','k1','k2','max_iter','iters','k_max','k_noise','k_after')) {
        if (val < 0 || val != round(val)) stop('Invalid integer override')
        val <- as.integer(val)
      }
    }
    base[[key]] <- val
  }
}
if (identical(method,'VSSMOTE') && (base$k1 > base$k2 || base$k2 > base$k)) {
  stop('Require k1 <= k2 <= k')
}
fun <- getExportedValue('imbalanceKit',method)
run_once <- function() {
  set.seed(seed)
  do.call(fun,base)
}
if (warmup > 0) {
  for (i in seq_len(warmup)) invisible(run_once())
}
elapsed <- numeric(repeats)
m <- NULL
for (i in seq_len(repeats)) {
  gc(verbose=FALSE)
  start <- proc.time()[['elapsed']]
  result <- run_once()
  elapsed[[i]] <- proc.time()[['elapsed']] - start
  if (i == 1L) m <- result
}
if (!is.list(m) || is.null(m$x_new) || is.null(m$y_new)) {
  stop('Unexpected imbalanceKit return: x_new and y_new required')
}
x_new <- as.matrix(m$x_new)
storage.mode(x_new) <- 'double'
y_new <- as.character(m$y_new)
if (ncol(x_new) != ncol(x) || nrow(x_new) != length(y_new)) stop('Resampled shape mismatch')
if (any(!is.finite(x_new))) stop('Nonfinite output')
if (!all(y_new %in% levels(y))) stop('Unexpected class label')
if (nrow(x_new) < nrow(x)) stop('Output is smaller than input')
# Every supported sampler documents x_syn/y_syn separately. Never infer
# synthetic samples by positional slicing of x_new (could be reordered).
if (is.null(m$x_syn) || length(m$x_syn) == 0L) {
  x_syn <- matrix(numeric(),nrow=0,ncol=ncol(x))
  y_syn <- character()
} else {
  x_syn <- as.matrix(m$x_syn)
  storage.mode(x_syn) <- 'double'
  y_syn <- as.character(m$y_syn)
}
if (ncol(x_syn) != ncol(x) || nrow(x_syn) != length(y_syn)) stop('Synthetic output mismatch')
if (any(!is.finite(x_syn))) stop('Nonfinite synthetic features')
if (!all(y_syn %in% levels(y))) stop('Unexpected synthetic class label')
if (nrow(x_new)-nrow(x) != nrow(x_syn)) stop('Synthetic and augmented sizes disagree')
colnames(x_new) <- colnames(x)
colnames(x_syn) <- colnames(x)
write.csv(as.data.frame(x_new), x_out, row.names=FALSE, quote=FALSE, na='')
write.csv(data.frame(label=y_new), y_out, row.names=FALSE)
write.csv(as.data.frame(x_syn), x_syn_out, row.names=FALSE, quote=FALSE, na='')
write.csv(data.frame(label=y_syn), y_syn_out, row.names=FALSE)
cat(sprintf('SAMPLER_ELAPSED_S=%s\n',paste(format(elapsed,digits=14,scientific=FALSE),collapse=',')))
cat(sprintf('PACKAGE_VERSION=%s\n',as.character(packageVersion('imbalanceKit'))))
cat(sprintf('BEFORE_N=%d AFTER_N=%d SYN_N=%d\n',nrow(x),nrow(x_new),nrow(x_syn)))
cat(sprintf('BEFORE_COUNTS=%s\n',paste(names(table(y)),as.integer(table(y)),sep=':',collapse=',')))
cat(sprintf('AFTER_COUNTS=%s\n',paste(names(table(y_new)),as.integer(table(y_new)),sep=':',collapse=',')))
cat(sprintf('RUN_LABEL=%s\n',run_label))
if (method=='UGO') {
  if (!is.null(m$stop_reason)) cat(sprintf('UGO_STOP_REASON=%s\n',m$stop_reason))
  if (!is.null(m$n_iter)) cat(sprintf('UGO_N_ITER=%s\n',m$n_iter))
}
