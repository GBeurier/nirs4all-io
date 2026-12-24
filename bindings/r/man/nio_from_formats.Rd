\name{nio_from_formats}
\alias{nio_from_formats}
\title{Materialize one rectangular spectral dataset from Formats}
\usage{
nio_from_formats(source, target = NULL, signal = NULL)
}
\arguments{
\item{source}{A file path or a \code{nirs4allformats_dataset}.}
\item{target}{Name of a numeric or categorical target column, or a complete
categorical metadata field. Use \code{NULL} to omit the target.}
\item{signal}{Optional signal name when \code{source} is a file path.}
}
\description{
Requires the optional \code{nirs4allformats} package (>= 0.6.0). Formats detects and decodes files and provides the rectangular spectral view.
This adapter validates sample and axis identity and selects the requested
target while preserving source metadata and provenance.
}
\value{A list with \code{X}, optional \code{y}, sample IDs, spectral axis,
source metadata, formats and provenance.}
