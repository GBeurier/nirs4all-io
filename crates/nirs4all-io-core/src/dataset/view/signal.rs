// SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later
//! The signal of a source: what the user declared, or what the detector of Methods has to read.
use dag_ml_data_core::Codes;
use serde_json::{json, Value};

use super::message::{counts, Message};
use super::DatasetView;
use crate::dataset::bands::band_positions;
use crate::dataset::types::*;

fn empty_signal() -> Message {
    json!({"signal": "unknown", "detect": false, "confidence": 0.0, "reason": "Empty data"}).into()
}

impl DatasetView {
    /// The signal of a source. With `detect`, nobody declared it: `position` has the training rows
    /// that the detector reads, and `bands` the positions of the columns in `unit`.
    pub(super) fn signal(&self, src: usize, options: &Message) -> Result<Message> {
        let source = self.source(src)?;
        let signal = source.signal.as_deref().unwrap_or("auto");
        let wanted = signal == "auto" || options["detect"] == true;
        if options["redetect"] != true && (self.forced[src] || !wanted) {
            let known = json!({"signal": signal, "detect": false, "confidence": 1.0, "reason": "User-specified"});
            return Ok(known.into());
        }
        let train = Message::from(json!({"selector": {"partition": "train"}}));
        let position = self.positions(&train.selector(), true, false)?;
        if position.is_empty() || source.shape.1 == 0 {
            return Ok(empty_signal());
        }
        let unit = source.unit.as_deref();
        let unit = unit.filter(|unit| matches!(*unit, "nm" | "cm-1"));
        let headers = source.headers.as_deref().unwrap_or_default();
        let bands = unit.and_then(|_| band_positions(headers));
        let unit = unit.filter(|_| bands.is_some()).unwrap_or("nm");
        let info = json!({"detect": true, "unit": unit, "cols": source.shape.1});
        let info = Message::from(info).with("position", counts(position));
        Ok(match bands {
            Some(bands) => info.with("bands", Column::of_numbers(bands)),
            None => info,
        })
    }
}

/// The arguments of the Methods procedure for the training spectra that `info` names, the answer of
/// the question `signal`. The lists `sample_ids` and `axis` are columns.
pub fn signal_request(info: &Message) -> Message {
    if info["cols"] == 0 || info["rows"] == 0 {
        return empty_signal();
    }
    let threshold = info["confidence_threshold"].as_f64().unwrap_or(0.7);
    let request = Message::from(json!({
        "cols": info["cols"],
        "operation": {
            "method_id": "utilities.signal_type_detector",
            "params": {"include_reason": true, "confidence_threshold": threshold, "wavelength_unit": info["unit"]}
        }
    }));
    let position = info.column("position").unwrap_or_else(|| counts([]));
    let ids = Codes::of(position.cells().map(|cell| cell.text()));
    let request = request.with("sample_ids", Column::Text(ids));
    match info.column("bands") {
        Some(bands) => request.with("axis", bands),
        None => request,
    }
}

/// The names of the signals, by their codes in Methods.
const SIGNALS: [&str; 6] = [
    "unknown",
    "absorbance",
    "reflectance",
    "reflectance%",
    "transmittance",
    "transmittance%",
];

/// The signal that the Methods detector found, from the list of its outputs.
///
/// # Errors
/// When an output is missing.
pub fn signal_result(outputs: &Value) -> Result<Value> {
    let field = |key: &str| {
        let mut fields = outputs.as_array().into_iter().flatten();
        let field = fields.find(|field| field["name"] == key);
        field.ok_or_else(|| format!("The signal detector returned no {key}"))
    };
    let code = field("signal_type")?["value"].as_f64();
    let code = code.ok_or("Expected a numeric signal type")? as usize;
    let confidence = field("confidence")?["value"].as_f64();
    let confidence = confidence.ok_or("Expected a numeric confidence")?;
    let reason = &field("reason")?["values"][0];
    // Methods has no code for it, and answers `unknown` with this reason.
    let preprocessed = "Data appears preprocessed";
    let signal = match reason.as_str() {
        Some(reason) if reason.starts_with(preprocessed) => SignalType::Preprocessed.value(),
        _ => *SIGNALS.get(code).ok_or("Unknown signal type")?,
    };
    Ok(json!({"signal": signal, "confidence": confidence, "reason": reason}))
}
