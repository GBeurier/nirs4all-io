// SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later
//! CLI mechanics: every subcommand runs the built binary end-to-end and checks
//! exit status + the shape of the emitted canonical JSON. Content parity is
//! proven by the facade contract goldens; this proves the CLI plumbing.

use std::path::PathBuf;
use std::process::Command;

fn corpus(case: &str) -> String {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(|p| p.parent())
        .expect("repo root")
        .join("tests/goldens/contract/corpus")
        .join(case)
        .to_string_lossy()
        .into_owned()
}

fn run(args: &[&str]) -> (bool, String, String) {
    let out = Command::new(env!("CARGO_BIN_EXE_nirs4all-io"))
        .args(args)
        .output()
        .expect("spawn cli");
    (
        out.status.success(),
        String::from_utf8_lossy(&out.stdout).into_owned(),
        String::from_utf8_lossy(&out.stderr).into_owned(),
    )
}

#[test]
fn to_spec_emits_canonical_spec() {
    let (ok, stdout, stderr) = run(&["to-spec", &corpus("train_test")]);
    assert!(ok, "stderr: {stderr}");
    assert!(stdout.starts_with("{\n"), "pretty JSON");
    assert!(stdout.contains("\"schema_version\""));
    assert!(stdout.ends_with("}\n"), "trailing newline");
}

#[test]
fn infer_emits_plan() {
    let (ok, stdout, stderr) = run(&["infer", &corpus("single_combined")]);
    assert!(ok, "stderr: {stderr}");
    assert!(stdout.contains("\"resolved_spec\""));
}

#[test]
fn load_emits_assembled_summary() {
    let (ok, stdout, stderr) = run(&["load", &corpus("x_y_separate")]);
    assert!(ok, "stderr: {stderr}");
    assert!(stdout.contains("\"blocks\""));
}

#[test]
fn load_refuses_envi_cube_before_tabular_fallback() {
    let dir = std::env::temp_dir().join(format!("n4io-envi-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let header = dir.join("scene.hdr");
    let data = dir.join("scene.dat");
    let config = dir.join("spec.json");
    let write_spec = |input| {
        std::fs::write(
            &config,
            serde_json::json!({"name": "test", "sources": [{
                "id": "x", "role": "features", "input": input,
                "params": {"has_header": false, "delimiter": ","}
            }]})
            .to_string(),
        )
        .unwrap();
    };
    std::fs::write(&header, "ENVI\nfile type = ENVI Standard\nsamples = 2\nlines = 1\nbands = 2\ninterleave = bip\ndata type = 1\nbyte order = 0\n").unwrap();
    std::fs::write(&data, b"1,2\n").unwrap();
    std::fs::write(dir.join("scene.img"), b"1,2\n3,4\n").unwrap();
    for input in ["scene.hdr", "scene.dat", "scene.img"] {
        write_spec(input);
        let (ok, output, error) = run(&["load", config.to_str().unwrap()]);
        assert!(!ok && output.is_empty(), "{input}: {output}");
        assert!(
            error.contains("ENVI Standard cube") && error.contains(input),
            "{error}"
        );
    }

    write_spec("scene.dat");
    let uppercase_header = dir.join("scene.HDR");
    std::fs::rename(&header, &uppercase_header).unwrap();
    let (ok, output, error) = run(&["load", config.to_str().unwrap()]);
    assert!(!ok && output.is_empty(), "{output}");
    assert!(error.contains("ENVI Standard cube"), "{error}");
    std::fs::remove_file(uppercase_header).unwrap();
    std::fs::write(&header, b"columns\n1\n2\n").unwrap();
    let (ok, paired, error) = run(&["load", config.to_str().unwrap()]);
    assert!(ok, "{error}");
    std::fs::remove_file(&header).unwrap();
    let (ok, unpaired, error) = run(&["load", config.to_str().unwrap()]);
    assert!(ok, "{error}");
    assert_eq!(paired, unpaired);
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn load_limits_are_configurable_without_changing_output() {
    let path = corpus("train_test");
    let (ok, expected, error) = run(&["load", &path]);
    assert!(ok, "{error}");
    for policy in ["{}", "\"unlimited\"", "{\"max_rows\":1000000}"] {
        let (ok, output, error) = run(&["load", &path, "--limits", policy]);
        assert!(ok, "{error}");
        assert_eq!(output, expected);
    }
    for policy in ["{\"max_file_bytes\":1}", "{\"max_row\":1}"] {
        let (ok, output, error) = run(&["load", &path, "--limits", policy]);
        assert!(!ok);
        assert!(output.is_empty());
        assert!(error.contains("limit"), "{error}");
    }
}

#[test]
fn to_spec_output_validates() {
    let (ok, spec, _) = run(&["to-spec", &corpus("x_y_separate")]);
    assert!(ok);
    let tmp = std::env::temp_dir().join(format!("n4io_cli_{}.json", std::process::id()));
    std::fs::write(&tmp, &spec).unwrap();
    let (ok, _, stderr) = run(&["validate", tmp.to_str().unwrap()]);
    let _ = std::fs::remove_file(&tmp);
    assert!(ok, "validate failed: {stderr}");
    assert!(stderr.contains("valid"));
}

#[test]
fn validate_rejects_bad_spec() {
    let tmp = std::env::temp_dir().join(format!("n4io_cli_bad_{}.json", std::process::id()));
    std::fs::write(&tmp, r#"{"partitions": {"by": "random"}}"#).unwrap();
    let (ok, _, stderr) = run(&["validate", tmp.to_str().unwrap()]);
    let _ = std::fs::remove_file(&tmp);
    assert!(!ok, "should reject");
    assert!(!stderr.is_empty());
}

#[test]
fn emit_dag_ml_data_points_to_ecosystem_crate() {
    // The emit lives in the `nirs4all-io-dagml` bridge crate; the
    // main CLI subcommand exists for discoverability and points there.
    let (ok, _, stderr) = run(&["emit-dag-ml-data", &corpus("x_y_separate")]);
    assert!(!ok);
    assert!(stderr.contains("nirs4all-io-dagml"));
}

#[test]
fn missing_input_is_a_usage_error() {
    // clap rejects a missing required positional with a non-zero exit
    let (ok, _, _) = run(&["infer"]);
    assert!(!ok);
}

#[test]
fn json_ingress_refuses_out_of_range_integer_tokens_before_schema_use() {
    let tmp = std::env::temp_dir().join(format!(
        "n4io_cli_integer_guard_{}.json",
        std::process::id()
    ));
    std::fs::write(&tmp, r#"{"ignored":18446744073709551616}"#).unwrap();
    let (ok, _, error) = run(&["validate", tmp.to_str().unwrap()]);
    assert!(!ok);
    assert!(
        error.contains("JSON integer token outside i64/u64 range"),
        "{error}"
    );
    let (ok, _, error) = run(&["to-spec", "--spec", tmp.to_str().unwrap()]);
    assert!(!ok);
    assert!(
        error.contains("JSON integer token outside i64/u64 range"),
        "{error}"
    );
    let _ = std::fs::remove_file(tmp);
    let (ok, _, error) = run(&[
        "load",
        &corpus("train_test"),
        "--limits",
        r#"{"max_rows":18446744073709551616}"#,
    ]);
    assert!(!ok);
    assert!(
        error.contains("JSON integer token outside i64/u64 range"),
        "{error}"
    );
}
