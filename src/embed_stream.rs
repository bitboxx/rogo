//! JSONL vectors for callers that manage their own index. No query daemon.

use crate::embed::{Device, Document, Embedder, LlamaEmbedder};
use crate::models;
use anyhow::Result;
use serde::{Deserialize, Serialize};
use std::io::{BufRead, Write};

#[derive(Deserialize)]
#[serde(rename_all = "lowercase")]
enum Role {
    Query,
    Document,
}

#[derive(Deserialize)]
struct Request {
    role: Role,
    texts: Vec<String>,
}

#[derive(Serialize)]
struct Header<'a> {
    signature: &'a str,
    dims: usize,
}

#[derive(Serialize)]
#[serde(untagged)]
enum Response {
    Vectors { vectors: Vec<Vec<f32>> },
    Error { error: String },
}

pub fn run(alias: Option<&str>) -> Result<()> {
    let spec = models::resolve(alias.unwrap_or(models::DEFAULT_ALIAS))?;
    let mut embedder = LlamaEmbedder::load(spec, Device::Gpu)?;
    // The stream embeds bare text with no title, so its vectors are those of
    // the mode without one, whatever an index would be built with.
    let signature = models::signature_with(spec, crate::passage::TitleMode::Off);
    serve(
        std::io::stdin().lock(),
        std::io::stdout().lock(),
        &signature,
        &mut embedder,
    )
}

fn send(output: &mut impl Write, value: &impl Serialize) -> Result<()> {
    serde_json::to_writer(&mut *output, value)?;
    output.write_all(b"\n")?;
    output.flush()?;
    Ok(())
}

fn serve(
    mut input: impl BufRead,
    mut output: impl Write,
    signature: &str,
    embedder: &mut impl Embedder,
) -> Result<()> {
    send(
        &mut output,
        &Header {
            signature,
            dims: embedder.dims(),
        },
    )?;
    let mut line = Vec::new();
    loop {
        line.clear();
        if input.read_until(b'\n', &mut line)? == 0 {
            return Ok(());
        }
        let result = (|| -> Result<Vec<Vec<f32>>> {
            let request: Request = serde_json::from_slice(&line)?;
            match request.role {
                Role::Query => request
                    .texts
                    .iter()
                    .map(|text| embedder.embed_query(text))
                    .collect(),
                Role::Document => {
                    let docs: Vec<Document<'_>> = request
                        .texts
                        .iter()
                        .map(|text| Document::untitled(text))
                        .collect();
                    embedder.embed_documents(&docs)
                }
            }
        })();
        let response = match result {
            Ok(vectors) => Response::Vectors { vectors },
            Err(error) => Response::Error {
                error: format!("{error:#}"),
            },
        };
        send(&mut output, &response)?;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::{Value, json};

    struct StandIn;

    impl Embedder for StandIn {
        fn dims(&self) -> usize {
            2
        }

        fn embed_query(&mut self, text: &str) -> Result<Vec<f32>> {
            if text == "fail" {
                anyhow::bail!("embedding failed");
            }
            Ok(vec![1.0, text.len() as f32])
        }

        fn embed_documents(&mut self, docs: &[Document<'_>]) -> Result<Vec<Vec<f32>>> {
            Ok(docs
                .iter()
                .map(|doc| vec![2.0, doc.text.len() as f32])
                .collect())
        }
    }

    fn responses(input: &[u8]) -> Vec<Value> {
        let mut output = Vec::new();
        serve(input, &mut output, "model-signature", &mut StandIn).unwrap();
        String::from_utf8(output)
            .unwrap()
            .lines()
            .map(|line| serde_json::from_str(line).unwrap())
            .collect()
    }

    #[test]
    fn header_roles_text_order_and_unterminated_final_line() {
        let output = responses(
            b"{\"role\":\"query\",\"texts\":[\"abc\",\"x\"]}\r\n{\"role\":\"document\",\"texts\":[\"x\",\"abcd\"]}",
        );
        assert_eq!(
            output,
            vec![
                json!({"signature": "model-signature", "dims": 2}),
                json!({"vectors": [[1.0, 3.0], [1.0, 1.0]]}),
                json!({"vectors": [[2.0, 1.0], [2.0, 4.0]]}),
            ]
        );
    }

    #[test]
    fn bad_lines_and_embedding_errors_do_not_end_stream() {
        let output = responses(
            b"\nnot json\n{\"role\":\"other\",\"texts\":[]}\n{\"role\":\"query\"}\n{\"role\":\"query\",\"texts\":[1]}\n\xff\n{\"role\":\"query\",\"texts\":[\"fail\"]}\n{\"role\":\"document\",\"texts\":[\"ok\"]}\n",
        );
        assert_eq!(output.len(), 9);
        for response in &output[1..8] {
            assert!(response["error"].as_str().is_some_and(|s| !s.is_empty()));
            assert!(response.get("vectors").is_none());
        }
        assert_eq!(output[7], json!({"error": "embedding failed"}));
        assert_eq!(output[8], json!({"vectors": [[2.0, 2.0]]}));
    }

    #[test]
    fn eof_and_empty_batches() {
        assert_eq!(responses(b"").len(), 1);
        let output =
            responses(b"{\"role\":\"query\",\"texts\":[]}\n{\"role\":\"document\",\"texts\":[]}\n");
        assert_eq!(
            output[1..],
            [json!({"vectors": []}), json!({"vectors": []})]
        );
    }
}
