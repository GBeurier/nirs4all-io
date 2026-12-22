# An integer64 vector keeps its 64 bits in a double. Base R reads 5 as 2.5e-323
# unless 'bit64' is loaded, so every case runs without it and then with it.
if (requireNamespace("nirs4allformats", quietly = TRUE)) {
  library(nirs4allio)

  # The bits are written here, so 'bit64' is not needed to build a value.
  integer64 <- function(x, dim = NULL) {
    high <- floor(x / 2^32)
    low <- x - high * 2^32
    low <- ifelse(low >= 2^31, low - 2^32, low)
    bits <- writeBin(as.integer(rbind(low, high)), raw(), endian = "little")
    structure(readBin(bits, "double", n = length(x), endian = "little"),
              dim = dim, class = "integer64")
  }
  words <- function(low, high)
    structure(readBin(writeBin(c(low, high), raw(), endian = "little"), "double",
                      endian = "little"), class = "integer64")
  missing <- words(0L, NA_integer_)
  above <- words(1L, 2097152L) # 2^53 + 1

  ids <- c("b", "a")
  spectra <- matrix(c(-3, 5000000000, 7, 0), nrow = 2L)
  dataset <- function(x = spectra, wavelengths = c(1100, 1110), protein = c(12, -5000000000))
    structure(list(x = x, sample_ids = ids, wavelengths = wavelengths,
                   axis_unit = "nm", signal_type = "absorbance",
                   targets = data.frame(protein = I(protein)),
                   metadata = list(list(), list()), formats = c("csv", "csv"),
                   provenance = list()), class = "nirs4allformats_dataset")
  plain <- dataset()
  plain$targets <- data.frame(protein = c(12, -5000000000))
  project <- function(...) {
    input <- dataset(...)
    input$targets$protein <- unclass(input$targets$protein)
    if (inherits(list(...)$protein, "integer64")) class(input$targets$protein) <- "integer64"
    nio_from_formats(input, "protein")
  }
  message_of <- function(expr) conditionMessage(tryCatch(expr, error = identity))
  too_large <- "contains an integer64 of 2^53 or more, which R doubles round"

  check <- function() {
    expected <- nio_from_formats(plain, "protein")
    stopifnot(identical(unname(expected$X), spectra),
              identical(expected$y, c(b = 12, a = -5000000000)))
    for (result in list(project(x = integer64(as.vector(spectra), c(2L, 2L))),
                        project(wavelengths = integer64(c(1100, 1110))),
                        project(protein = integer64(c(12, -5000000000)))))
      stopifnot(identical(result, expected))

    stopifnot(
      identical(message_of(project(x = structure(rep(above, 4L), dim = c(2L, 2L),
                                                 class = "integer64"))),
                paste("X", too_large)),
      identical(message_of(project(wavelengths = structure(c(integer64(1), above),
                                                           class = "integer64"))),
                paste("wavelengths", too_large)),
      identical(message_of(project(protein = structure(c(unclass(above), 0),
                                                       class = "integer64"))),
                paste("target 'protein'", too_large)),
      identical(message_of(project(protein = structure(c(unclass(integer64(1)),
                                                         unclass(missing)), class = "integer64"))),
                "requested formats target must be complete for every sample"))
  }

  if (!isNamespaceLoaded("bit64")) {
    check()
    message("integer64 projection passed without bit64")
  }
  if (requireNamespace("bit64", quietly = TRUE)) {
    check()
    message("integer64 projection passed with bit64")
  }
}
