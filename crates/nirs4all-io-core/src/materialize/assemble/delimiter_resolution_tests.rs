// SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later
use super::*;
use serde_json::json;

#[test]
fn named_bytes_and_variation_refuse_before_numeric_coercion() {
    for variation in [false, true] {
        let mut value = json!({"sources":[{"id":"train_x","role":"features","input":"Xcal.csv"}]});
        let mut sources = vec![InMemorySource {
            name: "Xcal.csv".into(),
            payload: SourcePayload::Bytes(if variation {
                b"x;y\n1;2\n3;4\n".to_vec()
            } else {
                b"x,y\n1,2\n3,4\n".to_vec()
            }),
        }];
        if variation {
            value["sources"][0]["variations"] =
                json!([{"name":"alternate","input":"alternate.csv"}]);
            sources.push(InMemorySource {
                name: "alternate.csv".into(),
                payload: SourcePayload::Bytes(b"x,y\n1,2\n3,4\n".to_vec()),
            });
        }
        let error = assemble_in_memory(
            &DatasetSpec::from_value(&value).unwrap(),
            &sources,
            &HashMap::new(),
            None,
        )
        .unwrap_err();
        assert!(error.message.contains("train_x"));
        assert!(error.message.contains(if variation {
            "alternate.csv"
        } else {
            "Xcal.csv"
        }));
        assert!(error.message.contains("declare params.delimiter"));
    }
}
