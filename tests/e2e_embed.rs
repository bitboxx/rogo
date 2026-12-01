//! The streaming vector API must work before stdin closes, without a daemon.
mod common;

use serde_json::{Value, json};
use std::io::{BufRead, BufReader, Write};
use std::process::Stdio;

fn receive(reader: &mut impl BufRead) -> Value {
    let mut line = String::new();
    assert!(reader.read_line(&mut line).unwrap() > 0, "unexpected EOF");
    serde_json::from_str(&line).expect("JSONL response")
}

#[test]
#[ignore = "e2e: loads the default embedding model"]
fn streaming_signature_roles_and_eof() {
    let mut child = common::rogo()
        .arg("--embed")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .expect("start rogo");
    let mut input = child.stdin.take().unwrap();
    let mut output = BufReader::new(child.stdout.take().unwrap());
    let header = receive(&mut output);
    let signature = header["signature"].as_str().expect("model signature");
    assert_eq!(signature.len(), 16);
    assert!(signature.bytes().all(|b| b.is_ascii_hexdigit()));
    let dims = header["dims"].as_u64().expect("vector width") as usize;
    assert!(dims > 0);

    let mut vectors = Vec::new();
    for role in ["query", "document"] {
        writeln!(
            input,
            "{}",
            json!({"role": role, "texts": ["Keep coffee beans fresh."]})
        )
        .unwrap();
        input.flush().unwrap();
        let response = receive(&mut output);
        let batch = response["vectors"]
            .as_array()
            .expect("vectors, not an error");
        assert_eq!(batch.len(), 1);
        let vector: Vec<f64> = batch[0]
            .as_array()
            .unwrap()
            .iter()
            .map(|n| n.as_f64().expect("finite vector component"))
            .collect();
        assert_eq!(vector.len(), dims);
        let norm: f64 = vector.iter().map(|x| x * x).sum();
        assert!((norm - 1.0).abs() < 0.001, "unit vector: {norm}");
        vectors.push(vector);
    }
    let distance: f64 = vectors[0]
        .iter()
        .zip(&vectors[1])
        .map(|(q, d)| (q - d).powi(2))
        .sum();
    assert!(distance > 0.0001, "role prompts must change the vector");
    drop(input);
    let mut extra = String::new();
    assert_eq!(output.read_line(&mut extra).unwrap(), 0, "extra stdout");
    assert!(child.wait().unwrap().success(), "EOF must exit 0");
}
