// SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later
//! Which entry of a ZIP archive a source reads.
//!
//! `params.format.member` names it. Without a name, the archive is read only
//! when one entry can be the data: a table must never be taken from another
//! file of the archive without a message. The Python oracle applies the same
//! rule (`materialize/archive.py`); both run `tests/fixtures/zip_member_vectors.json`.

use std::path::Path;

use nirs4all_io_core::pyfmt::py_repr;
use nirs4all_io_core::spec::SpecError;
use serde_json::Value;

/// Extensions of the catalogue of nirs4all-formats 0.5 (`docs/SUPPORTED_FORMATS.md`).
/// The registry itself has no list: it recognizes a file by its content.
/// Names that end in digits only (`.0`, `.001`) are Bruker OPUS files.
const DATA_EXTENSIONS: &str = "\
    00d abs abs8 adf animl asc asd cal cdf cn csv da dat dpt drk dx eqa fsm h5 hdf5 hdr ill \
    img irr irr8 jaz jazirrad jcamp jcm jdx jws l6m l6s lan lev10 lev15 lev20 mat msa \
    mzml mzmlb nc nir npy npz out parquet pq pri pro procspec raw raw8 rda rdata rds ref \
    rfl8 rir8 rmd8 rmn8 rod roh rwd8 sam sed sig sli sp spa spc spg spt spu srs srsx sur tat \
    tit transmission trm trm8 trt tsv ttt tvf txt wdf wid wip xls xlsm xlsx";

/// Texts, pictures and descriptions that accompany the data. A few spectral
/// formats use `.json` or `.xml`; IO reads neither as a table.
const DOCUMENT_EXTENSIONS: &[&str] = &[
    "doc", "docx", "gif", "htm", "html", "ini", "jpeg", "jpg", "json", "md", "odt", "pdf", "png",
    "rst", "rtf", "svg", "toml", "xml", "yaml", "yml",
];

/// Documentation files that are often written without an extension or in `.txt`.
const DOCUMENT_NAMES: &[&str] = &[
    "authors",
    "changelog",
    "citation",
    "contributors",
    "copying",
    "licence",
    "license",
    "notice",
];

/// Tar archives are not read. Without this message, they are refused as binary
/// content, which does not say what to do.
pub(crate) fn refuse_tar(path: &Path) -> Result<(), SpecError> {
    let name = path.to_string_lossy().to_ascii_lowercase();
    let is_tar = [
        ".tar", ".tar.gz", ".tgz", ".tar.bz2", ".tbz2", ".tar.xz", ".txz",
    ]
    .iter()
    .any(|suffix| name.ends_with(suffix));
    if is_tar {
        return Err(SpecError::new(format!(
            "tar archives are not supported: extract the data file from '{}', or put it in a .zip archive",
            path.display()
        )));
    }
    Ok(())
}

pub(crate) fn is_zip(path: &Path) -> bool {
    path.extension()
        .is_some_and(|ext| ext.eq_ignore_ascii_case("zip"))
}

fn is_directory(name: &str) -> bool {
    name.ends_with(['/', '\\'])
}

fn is_hidden(name: &str) -> bool {
    name.split(['/', '\\'])
        .any(|part| part.starts_with('.') || part == "__MACOSX")
}

/// The extension after the last dot of the file name, in lower case.
fn extension(name: &str) -> String {
    let file = name.rsplit(['/', '\\']).next().unwrap_or(name);
    file.rsplit_once('.')
        .map(|(_, extension)| extension.to_ascii_lowercase())
        .unwrap_or_default()
}

fn is_documentation(name: &str) -> bool {
    let file = name.rsplit(['/', '\\']).next().unwrap_or(name);
    let stem = file.split('.').next().unwrap_or(file).to_ascii_lowercase();
    let words: String = stem.chars().filter(char::is_ascii_alphanumeric).collect();
    words.starts_with("readme")
        || DOCUMENT_NAMES.contains(&words.as_str())
        || DOCUMENT_EXTENSIONS.contains(&extension(name).as_str())
}

fn is_data(name: &str) -> bool {
    let extension = extension(name);
    DATA_EXTENSIONS.split(' ').any(|known| known == extension)
        || (!extension.is_empty() && extension.bytes().all(|byte| byte.is_ascii_digit()))
}

/// The entries that can be the data, by position in the archive.
///
/// The first file that is no documentation always counts: earlier versions read
/// the first entry whatever its extension, so another one must not replace it
/// without a message. The exception is a spectral file in `.json` or `.xml`,
/// whose name does not tell it from a description: the table beside it is read.
/// An archive that holds only documentation keeps its files.
fn candidates(names: &[String]) -> Vec<usize> {
    let files: Vec<usize> = (0..names.len())
        .filter(|&index| !is_directory(&names[index]))
        .collect();
    let mut data: Vec<usize> = files
        .iter()
        .copied()
        .filter(|&index| !is_hidden(&names[index]) && !is_documentation(&names[index]))
        .collect();
    let Some(&first) = data.first() else {
        return files;
    };
    data.retain(|&index| index == first || is_data(&names[index]));
    data
}

fn listed(names: &[String], entries: &[usize]) -> String {
    const SHOWN: usize = 20;
    let mut text = entries
        .iter()
        .take(SHOWN)
        .map(|&index| format!("'{}'", names[index]))
        .collect::<Vec<_>>()
        .join(", ");
    if entries.len() > SHOWN {
        text.push_str(&format!(" and {} more", entries.len() - SHOWN));
    }
    text
}

/// Position of the entry to read: the one that `member` names, by its full name
/// in the archive or by its position, or the only one that can be the data.
pub(crate) fn select_entry(
    path: &Path,
    names: &[String],
    member: Option<&Value>,
) -> Result<usize, SpecError> {
    let archive = path.display();
    let found = match member {
        None | Some(Value::Null) => {
            let entries = candidates(names);
            return match entries.as_slice() {
                [only] => Ok(*only),
                [] => Err(SpecError::new(format!("'{archive}' holds no file"))),
                _ => Err(SpecError::new(format!(
                    "'{archive}' holds {} files that can be the data: {}; name the one to read \
                     with the loading parameter 'member', for example {{\"member\": \"{}\"}}",
                    entries.len(),
                    listed(names, &entries),
                    names[entries[0]]
                ))),
            };
        }
        Some(Value::String(name)) => names.iter().position(|entry| entry == name),
        Some(Value::Number(position)) => position
            .as_u64()
            .and_then(|position| usize::try_from(position).ok()),
        _ => None,
    };
    found
        .filter(|&index| names.get(index).is_some_and(|name| !is_directory(name)))
        .ok_or_else(|| {
            let files: Vec<usize> = (0..names.len())
                .filter(|&index| !is_directory(&names[index]))
                .collect();
            SpecError::new(format!(
                "'{archive}' has no member {}; it holds {}",
                py_repr(member.unwrap_or(&Value::Null)),
                listed(names, &files)
            ))
        })
}
