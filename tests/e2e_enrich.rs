//! End-to-end tests for enrichment terms: `--enrich-export`, `--enrich-import`
//! and `--enrich-clear`, through the real binary on real files. Indexing
//! embeds, so all but one need the default model. The terms here are written
//! by hand; rogo never asks who wrote them.

mod common;

use common::{Corpus, Hit, run_err, run_ok};
use serde_json::Value;
use serial_test::serial;
use std::io::Write;
use std::process::Stdio;

/// The file a term is written for: Spanish, so its English terms are words the
/// text does not hold.
const ISS: &str = "La ISS pasa sobre Madrid a las nueve. Ana prepara el telescopio.\n";

/// A corpus of the ISS note, a note that says `observatory` itself, and enough
/// other files that one file's term is under the share a column allows.
fn corpus() -> Corpus {
    let corpus = Corpus::new();
    corpus.write("iss.md", ISS);
    corpus.write(
        "parking.md",
        "The garage under the square closes at midnight.\n",
    );
    for (i, subject) in [
        "meteor shower over the ridge",
        "bakery that opens before sunrise",
        "night ferry in the narrow channel",
        "tide chart of the sheltered bay",
        "mushrooms after the autumn rain",
        "lighthouse keeper and the fog horn",
        "orchard pruned in late winter",
        "tram line through the old town",
        "glacier lake above the tree line",
        "printing press in the cellar",
        "beekeeper and the swarm in June",
        "violin maker choosing the spruce",
        "salt pans along the estuary",
        "clock tower that runs four minutes late",
        "kiln fired for two days",
        "chess club on the second floor",
        "weather balloon lost over the moor",
        "aqueduct built from local stone",
        "cable car up the east face",
        "allotment plots behind the depot",
        "paper mill on the fast river",
        "observatory dome that sticks in frost",
    ]
    .iter()
    .enumerate()
    {
        corpus.write(
            &format!("note{i:02}.md"),
            format!("A page about the {subject}.\n"),
        );
    }
    corpus
}

/// The lines of `--enrich-export`, parsed.
fn export(corpus: &Corpus) -> Vec<Value> {
    let out = run_ok(corpus.rogo().args(["--enrich-export", "-q", "."]));
    String::from_utf8(out.stdout)
        .expect("the export is UTF-8")
        .lines()
        .map(|line| serde_json::from_str(line).expect("one JSON object per line"))
        .collect()
}

/// The exported line of the chunk that holds `needle`.
fn exported_chunk<'a>(lines: &'a [Value], needle: &str) -> &'a Value {
    lines
        .iter()
        .find(|l| l["text"].as_str().is_some_and(|t| t.contains(needle)))
        .unwrap_or_else(|| panic!("no exported chunk holds {needle:?}"))
}

/// A file of import rows, outside the corpus so the index never sees it.
fn rows_file(body: &str) -> tempfile::NamedTempFile {
    let mut file = tempfile::NamedTempFile::new().expect("a temp file");
    file.write_all(body.as_bytes()).expect("write the rows");
    file.flush().expect("flush the rows");
    file
}

fn import(corpus: &Corpus, rows: &[Value]) {
    let body: String = rows.iter().map(|r| format!("{r}\n")).collect();
    let file = rows_file(&body);
    run_ok(
        corpus
            .rogo()
            .arg("--enrich-import")
            .arg(file.path())
            .args(["-q", "."]),
    );
}

/// A search that may find nothing: the hits, empty when rogo said so. Any
/// other failure fails the test.
fn search(corpus: &Corpus, args: &[&str]) -> Vec<Hit> {
    let out = corpus
        .rogo()
        .args(args)
        .args(["--jsonl", "-q", "."])
        .output()
        .expect("rogo should start");
    let stderr = String::from_utf8_lossy(&out.stderr);
    match out.status.code() {
        Some(0) => common::parse_jsonl(&out.stdout),
        Some(1) if stderr.contains("No matches found") => Vec::new(),
        code => panic!("rogo {args:?} failed ({code:?}):\n{stderr}"),
    }
}

fn enrichment(corpus: &Corpus) -> (u64, u64) {
    let json = common::status_json(corpus.path());
    (
        json["enrichment"]["chunk_texts"]
            .as_u64()
            .expect("chunk_texts"),
        json["enrichment"]["files"].as_u64().expect("files"),
    )
}

#[test]
#[serial]
#[ignore = "e2e: needs the default model; run with --include-ignored"]
fn terms_go_out_come_back_and_follow_the_file_through_an_edit_and_a_delete() {
    let corpus = corpus();
    corpus.index();
    let chunks = common::status_json(corpus.path())["total_chunks"]
        .as_u64()
        .unwrap() as usize;

    // Everything is exported at first: one line per chunk text.
    let lines = export(&corpus);
    assert_eq!(lines.len(), chunks);
    for line in &lines {
        let hash = line["hash"].as_str().expect("hash");
        assert!(
            hash.len() == 32 && hash.bytes().all(|b| b.is_ascii_hexdigit()),
            "{line}"
        );
        assert!(line["path"].as_str().is_some_and(|p| p.ends_with(".md")));
    }
    let iss = exported_chunk(&lines, "ISS");
    assert_eq!(iss["path"], "iss.md");
    // The published key: BLAKE2b-128 of the chunk text, here as Python's
    // hashlib gives it for the first line of the file without its line end.
    assert_eq!(iss["text"], ISS.trim_end());
    assert_eq!(iss["hash"], "e2b42fc4583124f8bf536116d7a264c1");

    // No file holds the English words yet.
    assert!(search(&corpus, &["--lex", "x", "--term", "space station"]).is_empty());
    assert_eq!(enrichment(&corpus), (0, 0));

    // Terms for the ISS chunk as one string, the way a model writes them, and
    // an empty answer for another chunk.
    let other = exported_chunk(&lines, "meteor");
    import(
        &corpus,
        &[
            serde_json::json!({
                "hash": iss["hash"],
                "terms": "Space Station, observatory; low orbit\nISS, a term of far too many words",
            }),
            serde_json::json!({"hash": other["hash"], "terms": []}),
        ],
    );
    assert_eq!(enrichment(&corpus), (2, 1));

    // The file is found by a term, as a phrase and by its words, in the
    // keyword mode and through fusion.
    let lex = search(&corpus, &["--lex", "x", "--term", "space station"]);
    assert_eq!(common::rank_of(&lex, "iss"), Some(1), "{lex:?}");
    let lex = search(&corpus, &["--lex", "space"]);
    assert_eq!(common::rank_of(&lex, "iss"), Some(1), "{lex:?}");
    let hybrid = search(
        &corpus,
        &["--hybrid", "when does it fly over", "--term", "low orbit"],
    );
    let hit = hybrid
        .iter()
        .find(|h| h.stem() == "iss")
        .expect("iss in the fused list");
    assert_eq!(hit.lex_rank, Some(1), "{hybrid:?}");
    // The long term reached no column, and `iss` is in the text already.
    assert!(search(&corpus, &["--lex", "x", "--term", "far too many"]).is_empty());

    // A word the text of another file holds still ranks that file first: the
    // term counts for a tenth of the text.
    let lex = search(&corpus, &["--lex", "x", "--term", "observatory"]);
    assert_eq!(common::rank_of(&lex, "note21"), Some(1), "{lex:?}");
    assert_eq!(common::rank_of(&lex, "iss"), Some(2), "{lex:?}");

    // Both answered chunks are done; the rest is still to do.
    let left = export(&corpus);
    assert_eq!(left.len(), chunks - 2);
    assert!(left.iter().all(|l| l["path"] != "iss.md"));

    // An edit changes the chunk's text, so its terms no longer apply: the
    // file is found as before the import, and its new text is exported.
    corpus.write(
        "iss.md",
        "La ISS pasa sobre Madrid a las diez. Ana prepara el telescopio.\n",
    );
    corpus.index();
    assert!(search(&corpus, &["--lex", "x", "--term", "space station"]).is_empty());
    let left = export(&corpus);
    assert_eq!(left.len(), chunks - 1);
    let edited = exported_chunk(&left, "diez");
    assert_ne!(edited["hash"], iss["hash"]);

    // New terms come in on stdin.
    let mut child = corpus
        .rogo()
        .args(["--enrich-import", "-", "-q", "."])
        .stdin(Stdio::piped())
        .spawn()
        .expect("rogo should start");
    writeln!(
        child.stdin.take().expect("stdin"),
        "{}",
        serde_json::json!({"hash": edited["hash"], "terms": ["orbital laboratory"]})
    )
    .expect("write the row");
    assert!(child.wait().expect("rogo should exit").success());
    let lex = search(&corpus, &["--lex", "x", "--term", "orbital"]);
    assert_eq!(common::rank_of(&lex, "iss"), Some(1), "{lex:?}");

    // A deleted file takes its column with it. Its terms stay stored: three
    // texts have an answer, and no file carries a term.
    corpus.remove("iss.md");
    corpus.index();
    assert!(search(&corpus, &["--lex", "x", "--term", "orbital"]).is_empty());
    assert_eq!(enrichment(&corpus), (3, 0));
}

#[test]
#[serial]
#[ignore = "e2e: needs the default model; run with --include-ignored"]
fn clearing_the_terms_gives_back_the_results_from_before_the_import() {
    let corpus = corpus();
    corpus.index();
    let queries: [&[&str]; 4] = [
        &["--lex", "x", "--term", "garage", "--term", "ferry channel"],
        &["--lex", "the page about a ferry"],
        &[
            "--hybrid",
            "where does the boat slow down",
            "--term",
            "ferry",
            "--term",
            "garage",
        ],
        &["--hybrid", "a place to leave the car"],
    ];
    let results = |corpus: &Corpus| -> Vec<String> {
        queries
            .iter()
            .map(|args| {
                let out =
                    run_ok(
                        corpus
                            .rogo()
                            .args(*args)
                            .args(["--jsonl", "--no-snippet", "-q", "."]),
                    );
                String::from_utf8(out.stdout).expect("utf-8 results")
            })
            .collect()
    };
    let before = results(&corpus);

    let rows: Vec<Value> = export(&corpus)
        .iter()
        .map(|line| {
            // `garage` and `ferry` are kept by nearly every file, so the
            // corpus-wide rule drops them; `channel` puts iss.md into the
            // first query's list.
            let stem = line["path"].as_str().unwrap().trim_end_matches(".md");
            let mut terms = vec!["garage".to_string(), "ferry".to_string()];
            terms.push(format!("only {stem}"));
            if stem == "iss" {
                terms.push("channel".to_string());
            }
            serde_json::json!({"hash": line["hash"], "terms": terms})
        })
        .collect();
    import(&corpus, &rows);
    assert_ne!(
        results(&corpus),
        before,
        "the terms must move a result, or the comparison below proves nothing"
    );

    let out = run_ok(corpus.rogo().args(["--enrich-clear", "."]));
    assert!(
        String::from_utf8_lossy(&out.stderr).contains("cleared"),
        "the command says what it did"
    );
    // Byte for byte: paths, order, scores, ranks.
    assert_eq!(results(&corpus), before);
    assert_eq!(enrichment(&corpus), (0, 0));
    assert_eq!(export(&corpus).len(), rows.len());
}

#[test]
#[serial]
#[ignore = "e2e: needs the default model; run with --include-ignored"]
fn a_bad_line_fails_the_whole_import_by_number() {
    let corpus = corpus();
    corpus.index();
    let lines = export(&corpus);
    let iss = exported_chunk(&lines, "ISS");
    let file = rows_file(&format!(
        "{}\n{{\"hash\": \"not a hash\", \"terms\": []}}\n",
        serde_json::json!({"hash": iss["hash"], "terms": ["space station"]})
    ));
    let stderr = run_err(
        corpus
            .rogo()
            .arg("--enrich-import")
            .arg(file.path())
            .arg("."),
    );
    assert!(stderr.contains("line 2"), "{stderr}");
    assert!(stderr.contains("32 hex"), "{stderr}");
    // The good first line was not stored either.
    assert_eq!(enrichment(&corpus), (0, 0));
    assert!(search(&corpus, &["--lex", "x", "--term", "space station"]).is_empty());
}

#[test]
#[ignore = "e2e: needs no model, only the real binary"]
fn without_an_index_the_enrichment_commands_say_to_index_first() {
    let corpus = Corpus::new();
    corpus.write("a.md", "text\n");
    let rows = rows_file("");
    for args in [
        vec!["--enrich-export", "."],
        vec!["--enrich-import", rows.path().to_str().unwrap(), "."],
        vec!["--enrich-clear", "."],
    ] {
        let stderr = run_err(corpus.rogo().args(&args));
        assert!(stderr.contains("rogo --index"), "{args:?}: {stderr}");
    }
    assert!(
        !corpus.path().join(".rogo").exists(),
        "a refused command must not leave an index behind"
    );
}
