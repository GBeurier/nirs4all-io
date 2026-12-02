// SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later
//! Associate detected ENVI Standard headers and payloads in named byte inputs.
//! The caller classifies header bytes and declares companions via Formats.

use std::collections::HashSet;
use std::path::Path;

pub const ENVI_CUBE_FORMAT: &str = "envi-standard-cube";

pub fn envi_table_refusal(name: &str) -> String {
    format!(
        "ENVI Standard cube '{name}' is unsupported as a tabular input; use nirs4all-formats to read the cube"
    )
}

/// Return inputs that belong to an ENVI Standard cube. `probe_header` returns
/// the companion paths declared by Formats when it recognizes a cube header.
pub fn envi_cube_names<'a>(
    files: impl Iterator<Item = (&'a str, &'a [u8])> + Clone,
    probe_header: impl Fn(&Path, &[u8]) -> Option<Vec<String>>,
) -> HashSet<&'a str> {
    let mut cube_paths = HashSet::new();
    for (name, bytes) in files.clone() {
        if !Path::new(name)
            .extension()
            .and_then(|ext| ext.to_str())
            .is_some_and(|ext| ext.eq_ignore_ascii_case("hdr"))
        {
            continue;
        }
        let name = name.replace('\\', "/");
        let header = Path::new(&name);
        let Some(companions) = probe_header(header, bytes) else {
            continue;
        };
        // A payload opened directly pairs with its same-stem header. A
        // header opened directly may name a different companion.
        for ext in ["hdr", "dat", "img"] {
            cube_paths.insert(header.with_extension(ext));
        }
        let parent = header.parent().unwrap_or_else(|| Path::new(""));
        for companion in companions {
            cube_paths.insert(parent.join(companion.replace('\\', "/")));
        }
    }
    if cube_paths.is_empty() {
        return HashSet::new();
    }
    files
        .filter_map(|(name, _)| {
            let normalized = name.replace('\\', "/");
            let path = Path::new(&normalized);
            let matches = cube_paths.contains(path)
                || path
                    .extension()
                    .and_then(|ext| ext.to_str())
                    .is_some_and(|ext| {
                        ["hdr", "dat", "img"].iter().any(|known| {
                            ext.eq_ignore_ascii_case(known)
                                && cube_paths.contains(&path.with_extension(known))
                        })
                    });
            matches.then_some(name)
        })
        .collect()
}
