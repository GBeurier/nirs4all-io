# SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later
# Smoke test for the R binding. Runs under `R CMD check` (and manually). It
# exercises the offline-built staticlib through the C-ABI JSON surface and the
# idiomatic nio_* layer WITHOUT needing the goldens corpus, so it is CRAN-safe
# (CRAN's farm has no corpus). When N4IO_CORPUS is set (local / CI), it ALSO
# runs the richer corpus-backed checks.
library(nirs4allio)

# --- corpus-free native checks (always run; the real CRAN path) --------------

# ABI version looks like semver — proves the staticlib loaded and resolves.
stopifnot(grepl("^[0-9]+\\.[0-9]+\\.[0-9]+", n4io_abi_version()))

# Build a tiny self-contained dataset (X / Y CSVs) in a temp dir and drive the
# native to_spec / infer / validate surface against it — no external corpus.
tmp <- file.path(tempdir(), "n4io_smoke")
dir.create(tmp, showWarnings = FALSE, recursive = TRUE)
writeLines(c("id,a,b,c", "s1,1,2,3", "s2,4,5,6"), file.path(tmp, "X.csv"))
writeLines(c("id,y", "s1,10", "s2,20"), file.path(tmp, "Y.csv"))
xcsv <- file.path(tmp, "X.csv")
ycsv <- file.path(tmp, "Y.csv")

# n4io_to_spec on a JSON file-list array -> a canonical spec with schema_version.
flist_json <- jsonlite::toJSON(c(xcsv, ycsv))
spec <- n4io_to_spec(flist_json)
stopifnot(is.character(spec), grepl('"schema_version"', spec, fixed = TRUE))
stopifnot(endsWith(spec, "\n"))

# The produced spec validates.
n4io_validate(spec)

# n4io_infer returns a plan with a resolved spec.
plan <- n4io_infer(flist_json)
stopifnot(grepl('"resolved_spec"', plan, fixed = TRUE))

# n4io_load_summary runs the materialize path and returns the assembled summary.
summary_json <- n4io_load_summary(flist_json)
stopifnot(grepl('"blocks"', summary_json, fixed = TRUE), endsWith(summary_json, "\n"))

# A bad spec is rejected (error).
bad <- tryCatch({
  n4io_validate('{"partitions": {"by": "random"}}')
  FALSE
}, error = function(e) TRUE)
stopifnot(bad)

# Idiomatic layer over the same staticlib: native file-list input -> typed plan.
fl_plan <- nio_infer(c(xcsv, ycsv))
stopifnot(inherits(fl_plan, "n4io_plan"))
df <- as.data.frame(fl_plan)
stopifnot(is.data.frame(df))
stopifnot(all(c("decision", "value", "score", "ambiguous") %in% names(df)))
stopifnot(grepl("n4io_plan", format(fl_plan), fixed = TRUE))

# the plan's resolved spec is an n4io_spec that validates.
rs <- nio_resolved_spec(fl_plan)
stopifnot(inherits(rs, "n4io_spec"))
stopifnot(isTRUE(nio_validate(rs)))

summary <- nio_load(c(xcsv, ycsv))
stopifnot(is.list(summary), length(summary$blocks) >= 1L)
stopifnot(identical(summary, nio_load(c(xcsv, ycsv), limits = "unlimited")))
stopifnot(inherits(try(nio_load(c(xcsv, ycsv), limits = list(max_file_bytes = 1)),
                      silent = TRUE), "try-error"))

# The edits of a specification reach the load. Its files are relative to their folder.
owd <- setwd(tmp)
edited <- nio_to_spec(xcsv)
edited$sources[[1]]$params$has_header <- FALSE
n_samples <- function(spec) nio_load(spec)$blocks[[1]]$n_samples
stopifnot(identical(n_samples(edited), n_samples(nio_to_spec(xcsv)) + 1L))
edited$sources <- list()
stopifnot(inherits(try(nio_validate(edited), silent = TRUE), "try-error"))
edited <- nio_to_spec(xcsv)
edited$sources[[1]]$input <- list("a.csv", "b.csv")
stopifnot(grepl("input=a.csv, b.csv", format(edited), fixed = TRUE))
setwd(owd)

# Public R surface parity guard: load_summary is bytes-free JSON, so specs must
# preserve the same loading controls used by the Python and WASM surfaces when
# callers marshal them through nio_*.
policy_spec <- as.list(nio_to_spec(c(xcsv, ycsv)))
policy_spec$params <- list(
  na = list(policy = "replace", fill = list(method = "value", fill_value = 0.0)),
  format = list(columns = c("a", "b"))
)
policy_spec$sources[[1]]$params <- list(
  na = list(policy = "replace", fill = list(method = "value", fill_value = 7.5)),
  format = list(columns = c("a", "b"))
)
policy_roundtrip <- nio_to_spec(policy_spec)
stopifnot(isTRUE(nio_validate(policy_roundtrip)))
policy_list <- as.list(policy_roundtrip)
stopifnot(policy_list$params$na$policy == "replace")
stopifnot(policy_list$sources[[1]]$params$na$fill$fill_value == 7.5)
stopifnot(identical(
  unlist(policy_list$sources[[1]]$params$format$columns, use.names = FALSE),
  c("a", "b")
))

# nio_validate signals an error on a bad spec (list input).
bad2 <- tryCatch({
  nio_validate(list(partitions = list(by = "random")))
  FALSE
}, error = function(e) TRUE)
stopifnot(bad2)

# InferOptions crosses the real C ABI, including a singleton conventions array.
expect_error <- function(expr, text) {
  message <- tryCatch({ force(expr); "" }, error = conditionMessage)
  stopifnot(grepl(text, message, fixed = TRUE))
}
with_conventions <- nio_infer(c(xcsv, ycsv), conventions = "nirs4all-classic")
stopifnot(identical(with_conventions$resolved_spec, fl_plan$resolved_spec))
raw_options <- n4io_infer(flist_json, '{"conventions":["nirs4all-classic"]}')
stopifnot(grepl('"resolved_spec"', raw_options, fixed = TRUE))
expect_error(n4io_infer(flist_json, '["nirs4all-classic"]'), "invalid infer options")

# An unnamed numeric table retains two features plus the existing last-column
# target policy. Explicit file false wins over global true before the first read.
noheader <- file.path(tmp, "noheader.csv")
writeLines(c("0.0465041;0.05;0.06", "0.07;0.08;0.09", "0.10;0.11;0.12"), noheader)
hp <- nio_infer(noheader, params = list(has_header = TRUE),
                file_params = list("noheader.csv" = list(has_header = FALSE)))
hs <- nio_resolved_spec(hp)
stopifnot(identical(hs$sources[[1]]$params$has_header, FALSE))
hb <- nio_load(hs)$blocks$train
stopifnot(hb$n_samples == 3, identical(unlist(hb$x_shapes[[1]]), c(3L, 2L)))
stopifnot(identical(unlist(hb$y_shape), c(3L, 1L)))
# The summary exposes values rounded to four decimals, not full precision.
stopifnot(hb$x[[1]][[1]][[1]] == 0.0465, hb$x[[1]][[3]][[1]] == 0.10,
          hb$y[[1]][[1]] == 0.06, hb$y[[3]][[1]] == 0.12)
auto_header <- nio_infer(noheader)
stopifnot(isTRUE(auto_header$resolved_spec$sources[[1]]$params$has_header))
stopifnot(any(grepl("header_ambiguous", unlist(auto_header$warnings), fixed = TRUE)))
stopifnot(nio_load(nio_resolved_spec(auto_header))$blocks$train$n_samples == 2)
expect_error(nio_infer(noheader, file_params = list("other.csv" = list(has_header = FALSE))),
             "unknown input")
expect_error(nio_infer(noheader, params = list(FALSE)), "named list")
expect_error(nio_infer(noheader, file_params = list(list(has_header = FALSE))), "named list")
expect_error(nio_infer(noheader, conventions = 1), "character vector")

# A missing number arrives as NULL, never as 0, and a text target keeps its labels.
gaps <- file.path(tmp, "gaps.csv")
writeLines(c("id,x1,x2,y,variety", "s0,1,NA,10,wheat", "s1,2,0.25,,barley",
             "s2,3,0.5,30,wheat"), gaps)
gap_spec <- function(na) list(
  params = list(delimiter = ",", na = na),
  sources = list(list(id = "t", input = gaps, columns = list(
    features = c("x1", "x2"), targets = c("y", "variety"), metadata = "id")))
)
gap_block <- nio_load(gap_spec(list(policy = "ignore")))$blocks$train
stopifnot(identical(gap_block$x[[1]], list(list(1, NULL), list(2, 0.25), list(3, 0.5))),
          identical(gap_block$y, list(list(10, 0), list(NULL, 1), list(30, 0))),
          identical(gap_block$y_categorical$variety$categories, list("wheat", "barley")))

# A refusal of IO arrives as an R error with the text of IO.
statistics <- gap_spec(list(policy = "replace", fill = list(method = "mean")))
expect_error(nio_validate(statistics), "na.fill.method: 'mean' is refused")
expect_error(nio_load(statistics), "na.fill.method: 'mean' is refused")
expect_error(nio_load(gap_spec(list(policy = "abort"))), "column 'y' (row: 1)")

# --- corpus-backed checks (only when N4IO_CORPUS is set) ----------------------

corpus <- Sys.getenv("N4IO_CORPUS")
if (nzchar(corpus)) {
  as_json_path <- function(p) paste0('"', p, '"')

  # to_spec on the train_test directory -> a canonical spec.
  cspec <- n4io_to_spec(as_json_path(file.path(corpus, "train_test")))
  stopifnot(grepl('"schema_version"', cspec, fixed = TRUE))
  n4io_validate(cspec)

  cplan <- n4io_infer(as_json_path(file.path(corpus, "single_combined")))
  stopifnot(grepl('"resolved_spec"', cplan, fixed = TRUE))

  # idiomatic layer on a native R path.
  sp <- nio_to_spec(file.path(corpus, "train_test"))
  stopifnot(inherits(sp, "n4io_spec"), sp$schema_version == 1, length(sp$sources) >= 1)
  stopifnot(isTRUE(nio_validate(sp)))
  stopifnot(grepl("n4io_spec", format(sp), fixed = TRUE))

  pl <- nio_infer(file.path(corpus, "single_combined"))
  explicit_pl <- nio_infer(file.path(corpus, "single_combined"),
                           conventions = "nirs4all-classic")
  stopifnot(identical(pl$resolved_spec, explicit_pl$resolved_spec))
  mixed <- nio_load(nio_resolved_spec(explicit_pl))$blocks$train
  stopifnot(mixed$n_samples == 6, identical(unlist(mixed$x_shapes[[1]]), c(6L, 12L)))
  stopifnot(identical(unlist(mixed$feature_headers[[1]]), as.character(seq(1000, 1055, 5))))
  stopifnot(identical(unlist(mixed$y_headers), "protein"))
  stopifnot(identical(unlist(mixed$y), c(12.5, 8.3, 15.1, 9.7, 11.2, 13.8)))
  cdf <- as.data.frame(pl)
  stopifnot("structure" %in% cdf$decision, "task_type" %in% cdf$decision)
}

# Declared numbers keep every bit: jsonlite would write 4 decimals.
fill <- 0.1234567890123456
declared <- nio_to_spec(list(sources = list(list(
  id = "x", role = "features", input = "a.csv",
  params = list(na = list(policy = "replace", fill = list(method = "value", fill_value = fill)))
))))
stopifnot(identical(declared$sources[[1L]]$params$na$fill$fill_value, fill))

cat("R binding smoke OK\n")
