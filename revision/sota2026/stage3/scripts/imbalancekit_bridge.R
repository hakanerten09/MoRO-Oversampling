# Research adapter: Python -> R imbalanceKit; numeric training folds only.
# Usage: Rscript --vanilla imbalancekit_bridge.R METHOD UGO_CLASSIFIER X_IN Y_IN X_OUT Y_OUT SEED

args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 7L) {
  stop("Expected 7 arguments: METHOD UGO_CLASSIFIER X_IN Y_IN X_OUT Y_OUT SEED")
}
method <- args[[1]]
ugo_classifier <- args[[2]]
x_path <- args[[3]]
y_path <- args[[4]]
x_out <- args[[5]]
y_out <- args[[6]]
seed <- as.integer(args[[7]])
if (is.na(seed)) stop("Invalid seed")
if (!requireNamespace("imbalanceKit", quietly = TRUE)) {
  stop("imbalanceKit is not installed; run install.packages('imbalanceKit')")
}

set.seed(seed)
x_df <- read.csv(x_path, check.names = FALSE)
x <- as.matrix(x_df)
storage.mode(x) <- "double"
if (any(!is.finite(x))) stop("Input features must be finite and numeric")
y_raw <- as.character(read.csv(y_path, colClasses = "character")[[1]])
if (length(y_raw) != nrow(x)) stop("Training labels/features have different lengths")
if (length(unique(y_raw)) < 2L) stop("Need at least two classes")
y <- factor(y_raw, levels = sort(unique(y_raw)))

m <- switch(
  method,
  MCSMOTE = imbalanceKit::MCSMOTE(x = x, y = y, ovRate = 1),
  UGO = imbalanceKit::UGO(x = x, y = y, type = "SMOTE", classifier = ugo_classifier),
  VSSMOTE = imbalanceKit::VSSMOTE(x = x, y = y, k = 5, k1 = 2, k2 = 5, ovRate = 1),
  GQEO = imbalanceKit::GQEO(x = x, y = y, k = 5, check_planarity = TRUE, ovRate = 1),
  LEAO = imbalanceKit::LEAO(x = x, y = y, ovRate = 1),
  stop(paste("Unknown method:", method))
)

if (!is.list(m) || is.null(m$x_new) || is.null(m$y_new)) {
  stop("Unexpected imbalanceKit output; x_new/y_new missing")
}
x_new <- as.matrix(m$x_new)
storage.mode(x_new) <- "double"
y_new <- as.character(m$y_new)
if (ncol(x_new) != ncol(x) || nrow(x_new) != length(y_new)) {
  stop("Returned data dimensions do not match")
}
if (!all(is.finite(x_new))) stop("Generated features contain non-finite values")
if (!all(y_new %in% levels(y))) stop("New, unexpected class label in sampler output")
if (nrow(x_new) < nrow(x)) stop("Sampler unexpectedly reduced training-set size")

colnames(x_new) <- colnames(x)
write.csv(as.data.frame(x_new), file = x_out, row.names = FALSE, quote = FALSE)
write.csv(data.frame(label = y_new), file = y_out, row.names = FALSE, quote = TRUE)
cat(sprintf("CLASSCOUNTS_BEFORE=%s\n", paste(names(table(y)), as.integer(table(y)), sep=":", collapse=",")))
cat(sprintf("CLASSCOUNTS_AFTER=%s\n", paste(names(table(y_new)), as.integer(table(y_new)), sep=":", collapse=",")))
cat(sprintf("OK method=%s ugo_classifier=%s package=%s before=%d after=%d seed=%d\n",
            method, ugo_classifier, as.character(packageVersion("imbalanceKit")),
            nrow(x), nrow(x_new), seed))
if (identical(method, "UGO")) {
  if (!is.null(m$stop_reason)) cat(sprintf("UGO stop_reason=%s\n", m$stop_reason))
  if (!is.null(m$n_iter)) cat(sprintf("UGO n_iter=%s\n", m$n_iter))
}
