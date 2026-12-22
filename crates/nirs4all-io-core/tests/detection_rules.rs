// SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later
//! Proposed task and signal types over the boundaries of their rules.

use nirs4all_io_core::infer::{detect_signal_type, detect_task_type};

const NAN: f64 = f64::NAN;

fn task(values: &[f64]) -> &'static str {
    detect_task_type(values, 0.05).0
}

#[test]
fn whole_numbers_are_classes_up_to_one_hundred_values() {
    let count = |n: i32| (0..n).map(f64::from).collect::<Vec<_>>();
    assert_eq!(task(&[0., 1., 0., 1., 1., 0.]), "binary");
    assert_eq!(task(&[7., 3., 7.]), "binary");
    assert_eq!(task(&[0., 1., NAN, 0., 1.]), "binary");
    assert_eq!(task(&[0., 1., 2., 0., 1., 2., 3.]), "multiclass");
    assert_eq!(task(&count(100)), "multiclass");
    assert_eq!(task(&count(101)), "regression");
    assert_eq!(task(&[5., 5., 5.]), "regression");
    assert_eq!(detect_task_type(&[NAN, NAN], 0.05), ("regression", 0.0));
}

#[test]
fn decimals_are_classes_only_between_zero_and_one_with_few_values() {
    let tile = |values: &[f64], n| values.iter().copied().cycle().take(n).collect::<Vec<_>>();
    // 3 values in 200 rows are under 5 %; in 10 rows they are not.
    assert_eq!(task(&tile(&[0.2, 0.5, 0.8], 200)), "multiclass");
    assert_eq!(task(&tile(&[0.2, 0.8], 200)), "binary");
    assert_eq!(task(&tile(&[0., 0.5, 1.], 10)), "regression");
    assert_eq!(
        detect_task_type(&tile(&[0.2, 0.5, 0.8], 200), 0.01).0,
        "regression"
    );
    // The same share of values outside [0, 1] stays a measurement.
    assert_eq!(task(&tile(&[0.2, 0.5, 1.8], 200)), "regression");
    assert_eq!(task(&tile(&[-0.2, 0.5, 0.8], 200)), "regression");
    let spread: Vec<f64> = (0..200).map(|i| f64::from(i) / 199.).collect();
    assert_eq!(task(&spread), "regression");
}

/// `n` values evenly spread from `low` to `high`.
fn ramp(low: f64, high: f64, n: usize) -> Vec<f64> {
    (0..n)
        .map(|i| low + (high - low) * i as f64 / (n - 1) as f64)
        .collect()
}

#[test]
fn the_value_range_proposes_a_signal_type() {
    let detect = |values: &[f64], threshold| detect_signal_type(values, 20, None, threshold);
    // [0.3, 1.45] exceeds a fraction and is too low for a percentage.
    let (signal, score, _) = detect(&ramp(0.3, 1.45, 200), 0.7);
    assert_eq!((signal.as_str(), score), ("absorbance", 1.0));
    // [20, 80], mean 50: 1.0 for reflectance against 0.6 for transmittance.
    let (signal, score, _) = detect(&ramp(20., 80., 200), 0.3);
    assert_eq!(signal, "reflectance%");
    assert!((score - 1.0 / 1.6).abs() < 1e-12);
    // [0.2, 0.8] also fits transmittance (0.6) and absorbance (0.9).
    let (signal, score, _) = detect(&ramp(0.2, 0.8, 200), 0.3);
    assert_eq!(signal, "reflectance");
    assert!((score - 1.0 / 2.5).abs() < 1e-12, "{score}");
    assert_eq!(detect(&ramp(0.2, 0.8, 200), 0.7).0, "unknown");
    // Centred values are recognised as processed.
    assert_eq!(detect(&ramp(-1.7, 1.7, 200), 0.7).0, "preprocessed");
    assert_eq!(detect_signal_type(&[], 0, None, 0.7).0, "unknown");
}

/// A dip at the 1450 nm water band speaks for reflectance, a peak for absorbance.
#[test]
fn the_water_band_shifts_the_proposal() {
    let axis = ramp(900., 2400., 151);
    let spectrum = |inside: f64| -> Vec<f64> {
        axis.iter()
            .map(|nm| {
                if (nm - 1450.).abs() < 25. {
                    inside
                } else {
                    0.6
                }
            })
            .collect()
    };
    let score = |values: &[f64], axis| {
        let (signal, score, _) = detect_signal_type(values, 151, axis, 0.0);
        assert_eq!(signal, "reflectance");
        score
    };
    let (dip, peak) = (spectrum(0.4), spectrum(0.8));
    assert!(score(&dip, Some(&axis)) > score(&dip, None));
    assert!(score(&peak, Some(&axis)) < score(&peak, None));
}
