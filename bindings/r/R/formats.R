#' Materialize one rectangular spectral dataset from Formats
#'
#' Requires the optional `nirs4allformats` package (>= 0.5.0). Formats detects and decodes files and provides the rectangular spectral view.
#' This adapter validates sample and axis identity and selects the requested
#' target while preserving source metadata and provenance.
#'
#' @param source A file path or a `nirs4allformats_dataset`.
#' @param target Name of a numeric or categorical target column, or a complete
#'   categorical metadata field. Use `NULL` to omit the target.
#' @param signal Optional signal name when `source` is a file path.
#' @return A list with `X`, optional `y`, sample IDs, spectral axis, source
#'   metadata, formats and provenance.
#' @export
nio_from_formats <- function(source, target = NULL, signal = NULL) {
  if (!requireNamespace("nirs4allformats", quietly = TRUE) ||
      utils::packageVersion("nirs4allformats") < "0.5.0")
    stop("Install the optional 'nirs4allformats' package (>= 0.5.0) first",
         call. = FALSE)
  if (is.character(source) && length(source) == 1L && !is.na(source)) {
    dataset <- nirs4allformats::nirs4allformats_open_dataset(source, signal = signal)
  } else if (inherits(source, "nirs4allformats_dataset")) {
    if (!is.null(signal))
      stop("signal can only be selected while reading a file", call. = FALSE)
    dataset <- source
  } else {
    stop("source must be a file path or nirs4allformats_dataset", call. = FALSE)
  }
  X <- .nio_numbers(as.matrix(dataset), "X")
  ids <- dataset$sample_ids
  wavelengths <- .nio_numbers(dataset$wavelengths, "wavelengths")
  numeric_matrix <- is.matrix(X) && is.numeric(X)

  # Gather both target candidates; the Rust owner decides which one is used.
  name <- .nio_text(target)
  column <- metadata <- NULL
  if (nzchar(name)) {
    if (is.data.frame(dataset$targets) && name %in% names(dataset$targets))
      column <- .nio_numbers(dataset$targets[[name]], paste0("target '", name, "'"))
    metadata <- .nio_metadata_labels(dataset$metadata, name)
  }

  # Numeric values stay in R: only their shape and finiteness are described.
  selection <- .nio_plan_projection(list(
    matrix = list(rows = if (numeric_matrix) nrow(X) else 0L,
                  columns = if (numeric_matrix) ncol(X) else 0L,
                  finite = numeric_matrix && all(is.finite(X))),
    sample_ids = I(if (is.character(ids)) as.character(ids) else character()),
    axis = list(coordinates = length(wavelengths),
                finite = is.numeric(wavelengths) && all(is.finite(wavelengths)),
                kind = if (!is.null(dataset$axis_kind)) .nio_text(dataset$axis_kind),
                unit = .nio_text(dataset$axis_unit)),
    signal_type = .nio_text(dataset$signal_type),
    target = if (!is.null(target))
      list(name = name, column = .nio_column_descriptor(column),
           metadata = metadata)
  ))
  unit <- dataset$axis_unit
  kind <- selection$axis_kind
  signal_type <- dataset$signal_type
  y <- switch(selection$target,
              none = NULL,
              numeric_column = as.numeric(column),
              categorical_column = as.character(column),
              categorical_metadata = as.character(metadata$labels),
              stop("unknown projection target selection", call. = FALSE))
  if (!is.null(y)) y <- stats::setNames(y, ids)
  storage.mode(X) <- "double"
  rownames(X) <- ids
  colnames(X) <- paste0("axis:", signal_type, ":", kind, ":", unit, ":",
                        sprintf("%08d", seq_along(wavelengths)), ":",
                        sprintf("%.17g", wavelengths))
  list(X = X, y = y, sample_ids = ids,
       wavelengths = wavelengths, axis_kind = kind, axis_unit = unit,
       signal_type = signal_type, target_name = target,
       metadata = dataset$metadata, formats = dataset$formats,
       provenance = dataset$provenance)
}

# An integer64 vector stores its 64 bits in a double. Without bit64 loaded, and
# in storage.mode<- even with it, base R reads 5 as 2.5e-323. This reads the bits
# themselves, so bit64 is not needed. Other values are returned unchanged.
.nio_numbers <- function(value, what) {
  if (!inherits(value, "integer64")) return(value)
  words <- readBin(writeBin(as.vector(unclass(value)), raw(), endian = "little"),
                   "integer", n = 2L * length(value), size = 4L, endian = "little")
  words[is.na(words)] <- -2^31
  low <- words[c(TRUE, FALSE)]
  high <- words[c(FALSE, TRUE)]
  number <- high * 2^32 + ifelse(low < 0, low + 2^32, low)
  number[high == -2^31 & low == 0] <- NA_real_
  if (any(abs(number) >= 2^53, na.rm = TRUE))
    stop(what, " contains an integer64 of 2^53 or more, which R doubles round",
         call. = FALSE)
  attributes(number) <- attributes(unclass(value))
  number
}

# One text scalar, or "" for anything else; the owner refuses empty text.
.nio_text <- function(x) {
  if (is.character(x) && length(x) == 1L && !is.na(x)) as.character(x) else ""
}

# Describe a target column. Only categorical labels cross as values.
.nio_column_descriptor <- function(column) {
  if (is.null(column)) return(NULL)
  if (is.numeric(column))
    return(list(type = "numeric", length = length(column),
                complete = !anyNA(column), finite = all(is.finite(column))))
  if (is.character(column) || is.factor(column))
    return(list(type = "categorical", labels = I(as.character(column))))
  list(type = "unsupported", length = length(column), complete = !anyNA(column))
}

# Presence and text of one metadata field per record; NA marks a non-text value.
.nio_metadata_labels <- function(metadata, name) {
  if (!is.list(metadata)) return(NULL)
  present <- vapply(metadata, function(record)
    is.list(record) && name %in% names(record), logical(1), USE.NAMES = FALSE)
  labels <- rep(NA_character_, length(metadata))
  labels[present] <- vapply(metadata[present], function(record) {
    label <- record[[name]]
    if (is.character(label) && length(label) == 1L) as.character(label) else NA_character_
  }, character(1), USE.NAMES = FALSE)
  list(present = I(present), labels = I(labels))
}

.nio_plan_projection <- function(projection) {
  json <- .nio_to_json(projection, na = "null")
  jsonlite::fromJSON(.Call("r_n4io_plan_rectangular_projection", json))
}
