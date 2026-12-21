formats_available <- requireNamespace("nirs4allformats", quietly = TRUE)
if (!formats_available && identical(Sys.getenv("NIRS4ALL_REQUIRE_FORMATS"), "1"))
  stop("strict IO Formats integration requires nirs4allformats")

if (formats_available) {
  library(nirs4allio)

  path <- tempfile(fileext = ".csv")
  writeLines(c("sample_id,protein,1100,1110,1120",
               "S001,2.5,0.12,0.18,0.25",
               "S002,3.5,0.14,0.21,0.27"), path)
  decoded <- nirs4allformats::nirs4allformats_open_dataset(path, signal = "signal")
  from_file <- nio_from_formats(path, target = "protein", signal = "signal")
  unlink(path)
  stopifnot(identical(from_file, nio_from_formats(decoded, "protein")),
            identical(from_file$sample_ids, c("S001", "S002")),
            identical(from_file$wavelengths, c(1100, 1110, 1120)),
            identical(unname(from_file$X), rbind(c(0.12, 0.18, 0.25),
                                               c(0.14, 0.21, 0.27))),
            identical(from_file$y, c(S001 = 2.5, S002 = 3.5)),
            identical(from_file$provenance, decoded$provenance))

  ids <- c("sample-b", "sample-a")
  # Pin adjacent binary64 values: R's decimal reader uses less precision on macOS arm64.
  wavelengths <- c(0x1.1307e6b74dd1cp10, 0x1.1307e6b74dd1dp10)
  spectra <- matrix(c(0.12345678901234567, 2, 3, 4), nrow = 2L)
  records <- list(list(group = "meta-b", details = list(gain = 1.125)),
                  list(group = "meta-a"))
  raw <- structure(list(x = spectra, sample_ids = ids, wavelengths = wavelengths,
                        axis_unit = "nm", signal_type = "absorbance",
                        targets = data.frame(protein = c(2L, 3L),
                                             group = factor(c("b", "a"))),
                        metadata = records, formats = c("csv", "csv"),
                        provenance = list(source = "fixture")),
                   class = "nirs4allformats_dataset")

  numeric <- nio_from_formats(raw, "protein")
  stopifnot(identical(unname(numeric$X), spectra),
            identical(rownames(numeric$X), ids),
            identical(colnames(numeric$X), c(
              "axis:absorbance:unspecified:nm:00000001:1100.1234567890124",
              "axis:absorbance:unspecified:nm:00000002:1100.1234567890126"
            )),
            identical(numeric$y, stats::setNames(c(2, 3), ids)),
            identical(numeric$wavelengths, wavelengths),
            identical(numeric$metadata, records),
            identical(numeric$formats, raw$formats),
            identical(numeric$provenance, raw$provenance),
            identical(numeric$target_name, "protein"),
            is.null(nio_from_formats(raw)$y))
  stopifnot(identical(nio_from_formats(raw, "group")$y,
                      stats::setNames(c("b", "a"), ids)))
  raw$targets$group <- NULL
  stopifnot(identical(nio_from_formats(raw, "group")$y,
                      stats::setNames(c("meta-b", "meta-a"), ids)))

  expect_error <- function(expr, expected) {
    failure <- tryCatch(expr, error = identity)
    stopifnot(identical(class(failure), c("simpleError", "error", "condition")),
              is.null(conditionCall(failure)),
              identical(conditionMessage(failure), expected))
  }
  with_fields <- function(...) utils::modifyList(raw, list(...))
  text_error <- "requested categorical formats target must be non-empty text for every sample"
  complete_error <- "requested formats target must be complete for every sample"
  axis_error <- "formats axis kind, unit and signal type are required"

  # Literal "NA" and padded labels are ordinary text; only a missing value is not.
  labelled <- raw
  labelled$targets$group <- c("NA", " a ")
  stopifnot(identical(nio_from_formats(labelled, "group")$y,
                      stats::setNames(c("NA", " a "), ids)))
  labelled$targets$group <- c("b", NA)
  expect_error(nio_from_formats(labelled, "group"), complete_error)
  labelled$targets$group <- addNA(factor(c("b", NA)))
  stopifnot(!anyNA(labelled$targets$group))
  expect_error(nio_from_formats(labelled, "group"), complete_error)
  labelled$targets$group <- c("b", " \t\r\n")
  expect_error(nio_from_formats(labelled, "group"), text_error)
  labelled$targets$group <- c(TRUE, FALSE)
  expect_error(nio_from_formats(labelled, "group"),
               "requested formats target must be numeric or categorical text")
  labelled$targets$group <- c(1, Inf)
  expect_error(nio_from_formats(labelled, "group"),
               "requested numeric formats target must be finite for every sample")

  labelled <- raw
  labelled$metadata[[2L]]$group <- 2
  expect_error(nio_from_formats(labelled, "group"), text_error)
  expect_error(nio_from_formats(raw, "details"),
               "requested target is not present for every formats sample")
  for (bad_target in list("", NA_character_, 1, c("group", "protein")))
    expect_error(nio_from_formats(raw, bad_target),
                 "target must name one numeric or categorical field")

  expect_error(nio_from_formats(with_fields(x = replace(spectra, 1L, NaN))),
               "X must be a non-empty finite numeric matrix")
  expect_error(nio_from_formats(with_fields(wavelengths = c(1100, NA))),
               "formats spectral axis must contain one finite coordinate per feature")
  expect_error(nio_from_formats(with_fields(axis_unit = "")), axis_error)
  expect_error(nio_from_formats(with_fields(axis_kind = NA_character_)), axis_error)
  stopifnot(identical(nio_from_formats(with_fields(axis_kind = "wavelength"))$axis_kind,
                      "wavelength"))

  # One sample and one feature must still cross as arrays.
  single <- raw
  single$x <- spectra[1L, 1L, drop = FALSE]
  single$sample_ids <- ids[[1L]]
  single$wavelengths <- wavelengths[[1L]]
  single$targets <- NULL
  single$metadata <- records[1L]
  stopifnot(identical(nio_from_formats(single, "group")$y,
                      stats::setNames("meta-b", ids[[1L]])))

  expect_error(nio_from_formats(raw, signal = "signal"),
               "signal can only be selected while reading a file")
  raw$targets$protein[2L] <- NA_integer_
  expect_error(nio_from_formats(raw, "protein"), complete_error)
  raw$sample_ids[2L] <- ids[[1L]]
  expect_error(nio_from_formats(raw), "formats sample IDs must be unique non-empty strings")
  message("Formats file and decoded dataset projection passed")
}
