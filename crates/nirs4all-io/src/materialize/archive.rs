// SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later
//! Which entry of a ZIP or tar archive a source reads.
//!
//! `params.format.member` names it. Without a name, the archive is read only
//! when one entry can be the data: a table must never be taken from another
//! file of the archive without a message. The Python oracle applies the same
//! rule (`materialize/archive.py`); both run `tests/fixtures/zip_member_vectors.json`.

use std::path::Path;

use nirs4all_io_core::pyfmt::py_repr;
use nirs4all_io_core::spec::SpecError;
use serde_json::Value;

/// Extensions of the catalogue of nirs4all-formats 0.6 (`docs/SUPPORTED_FORMATS.md`).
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
const DOCUMENT_EXTENSIONS: &str = "\
    doc docx gif htm html ini jpeg jpg json md odt pdf png rst rtf svg toml xml yaml yml";

/// Documentation files that are often written without an extension or in `.txt`.
const DOCUMENT_NAMES: &str =
    "authors changelog citation contributors copying licence license notice";

fn contains(list: &str, word: &str) -> bool {
    list.split(' ').any(|known| known == word)
}

fn ends_with(path: &Path, endings: &[&str]) -> bool {
    let name = path.to_string_lossy().to_ascii_lowercase();
    endings.iter().any(|ending| name.ends_with(ending))
}

pub(crate) fn is_zip(path: &Path) -> bool {
    ends_with(path, &[".zip"])
}

/// A file that holds others: the source reads one of them.
pub(crate) fn is_archive(path: &Path) -> bool {
    let tar = [
        ".tar", ".tar.gz", ".tgz", ".tar.xz", ".txz", ".tar.bz2", ".tbz2",
    ];
    is_zip(path) || ends_with(path, &tar)
}

pub(crate) fn is_gzip(path: &Path) -> bool {
    ends_with(path, &[".gz", ".tgz"])
}

pub(crate) fn is_xz(path: &Path) -> bool {
    ends_with(path, &[".xz", ".txz"])
}

/// No reader of bzip2 is part of IO.
pub(crate) fn refuse_bzip2(path: &Path) -> Result<(), SpecError> {
    if ends_with(path, &[".bz2", ".tbz2"]) {
        return Err(SpecError::new(format!(
            "bzip2 files are not supported: decompress {} with `bunzip2`, or save it as .gz or .xz",
            path.display()
        )));
    }
    Ok(())
}

/// The names and the contents of the files of a tar archive, in its order. It knows the
/// long names of GNU tar and of POSIX (`path` of a `x` header).
pub(crate) fn tar_files<'a>(
    path: &Path,
    raw: &'a [u8],
) -> Result<Vec<(String, &'a [u8])>, SpecError> {
    const BLOCK: usize = 512;
    let broken =
        |reason: &str| SpecError::new(format!("tar open failed for {}: {reason}", path.display()));
    let text = |field: &[u8]| {
        let end = field.iter().position(|byte| *byte == 0);
        String::from_utf8_lossy(&field[..end.unwrap_or(field.len())]).into_owned()
    };
    let number = |field: &[u8]| {
        // GNU tar writes a size of 8 GiB or more as a binary number.
        if field[0] & 0x80 != 0 {
            let digits = field[1..].iter();
            return digits.fold(Some(usize::from(field[0] & 0x7f)), |number, byte| {
                number?.checked_mul(256)?.checked_add(usize::from(*byte))
            });
        }
        let digits = text(field);
        usize::from_str_radix(digits.trim(), 8).ok()
    };
    let (mut files, mut at, mut long) = (Vec::new(), 0, None);
    while let Some(header) = raw.get(at..at + BLOCK) {
        if header.iter().all(|byte| *byte == 0) {
            break;
        }
        // The checksum counts its own eight bytes as spaces.
        let sum = header.iter().enumerate();
        let sum = sum.map(|(at, byte)| {
            if (148..156).contains(&at) {
                32
            } else {
                usize::from(*byte)
            }
        });
        if number(&header[148..156]) != Some(sum.sum()) {
            return Err(broken("a header is not one of a tar archive"));
        }
        let size = number(&header[124..136]).ok_or_else(|| broken("a file has no size"))?;
        let first = at + BLOCK;
        let content = first.checked_add(size).and_then(|end| raw.get(first..end));
        let content = content.ok_or_else(|| broken("it ends in the middle of a file"))?;
        at = first + size.next_multiple_of(BLOCK);
        match header[156] {
            b'L' => long = Some(text(content)),
            b'x' => long = pax_path(content).or(long),
            // A folder has a name that ends with `/`, as in a ZIP archive.
            b'0' | 0 | b'5' | b'7' => {
                let (name, prefix) = (text(&header[..100]), text(&header[345..500]));
                let posix = &header[257..263] == b"ustar\0" && !prefix.is_empty();
                let name = if posix {
                    format!("{prefix}/{name}")
                } else {
                    name
                };
                let mut name = long.take().unwrap_or(name);
                if header[156] == b'5' && !name.ends_with('/') {
                    name.push('/');
                }
                files.push((name, content));
            }
            b'K' | b'g' => {}
            _ => long = None,
        }
    }
    if files.is_empty() && at == 0 {
        return Err(broken("it is empty"));
    }
    Ok(files)
}

/// The `path` of the records `<length> <key>=<value>\n` of a POSIX header.
fn pax_path(mut records: &[u8]) -> Option<String> {
    let mut path = None;
    while let Some(space) = records.iter().position(|byte| *byte == b' ') {
        let length: usize = std::str::from_utf8(&records[..space]).ok()?.parse().ok()?;
        let record = records.get(space + 1..length.checked_sub(1)?)?;
        if let Some(value) = record.strip_prefix(b"path=") {
            path = Some(String::from_utf8_lossy(value).into_owned());
        }
        records = records.get(length..)?;
    }
    path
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
        || contains(DOCUMENT_NAMES, &words)
        || contains(DOCUMENT_EXTENSIONS, &extension(name))
}

fn is_data(name: &str) -> bool {
    let extension = extension(name);
    contains(DATA_EXTENSIONS, &extension)
        || (!extension.is_empty() && extension.bytes().all(|byte| byte.is_ascii_digit()))
}

/// The `files` that can be the data, by position in the archive.
///
/// The first file that is no documentation always counts: earlier versions read
/// the first entry whatever its extension, so another one must not replace it
/// without a message. The exception is a spectral file in `.json` or `.xml`,
/// whose name does not tell it from a description: the table beside it is read.
/// An archive that holds only documentation keeps its files.
fn candidates(names: &[String], files: &[usize]) -> Vec<usize> {
    let mut data: Vec<usize> = files
        .iter()
        .copied()
        .filter(|&index| !is_hidden(&names[index]) && !is_documentation(&names[index]))
        .collect();
    let Some(&first) = data.first() else {
        return files.to_vec();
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
    let files: Vec<usize> = (0..names.len())
        .filter(|&index| !names[index].ends_with(['/', '\\']))
        .collect();
    let Some(member) = member.filter(|member| !member.is_null()) else {
        let entries = candidates(names, &files);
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
    };
    let index = match member {
        Value::String(name) => names.iter().position(|entry| entry == name),
        _ => member
            .as_u64()
            .and_then(|index| usize::try_from(index).ok()),
    };
    index.filter(|index| files.contains(index)).ok_or_else(|| {
        SpecError::new(format!(
            "'{archive}' has no member {}; it holds {}",
            py_repr(member),
            listed(names, &files)
        ))
    })
}
