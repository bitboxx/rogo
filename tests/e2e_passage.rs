//! What a chunk is embedded as, through the real binary and the real model:
//! front matter stays out of the vectors and in the keyword index, a note's
//! title reaches the model, and an index built before either is rebuilt.

mod common;

use common::{Corpus, parse_index_summary, run_err, run_ok};
use serial_test::serial;

const LAMP: &str = "# Lamp room\n\nThe keeper trims the wick at dusk and winds the clockwork that turns the lens.\n";

/// Two notes with the same body, one under a block of properties about
/// something else. The properties must not move the note's vector: both
/// score the same for any query, even one phrased like the properties. The
/// keyword index still finds the note by them.
#[test]
#[serial]
#[ignore = "e2e: needs the default model; run with --include-ignored"]
fn front_matter_is_in_the_keyword_index_and_not_in_the_vectors() {
    let corpus = Corpus::new();
    corpus.write("plain.md", LAMP);
    corpus.write(
        "tagged.md",
        format!(
            "---\ntags: [bakery, sourdough]\nsupplier: Mill Lane flour\noven: 240\n---\n\n{LAMP}"
        ),
    );
    corpus.index();

    for query in [
        "a sourdough bakery and its flour supplier",
        "who looks after the lighthouse lamp",
    ] {
        let hits = corpus.search(&["--sem", query, "--threshold", "0.0"]);
        let score = |stem: &str| {
            hits.iter()
                .find(|h| h.stem() == stem)
                .and_then(|h| h.score)
                .unwrap_or_else(|| panic!("{stem} missing for {query:?}: {hits:?}"))
        };
        assert!(
            (score("plain") - score("tagged")).abs() < 0.005,
            "{query:?}: plain {} against tagged {}",
            score("plain"),
            score("tagged")
        );
    }

    let hits = corpus.search(&["--lex", "sourdough"]);
    let stems: Vec<String> = hits.iter().map(|h| h.stem()).collect();
    assert_eq!(stems, ["tagged"], "the keyword index keeps the properties");
}

/// Two notes with the same text and no heading: only their file names say
/// which is which. Each must come first for the question that names it,
/// which identical vectors cannot do.
#[test]
#[serial]
#[ignore = "e2e: needs the default model; run with --include-ignored"]
fn a_title_sets_apart_notes_with_the_same_text() {
    let corpus = Corpus::new();
    let text = "Feed it every twelve hours and keep the jar at room temperature. Pour off half before each feeding.\n";
    corpus.write("Sourdough starter.md", text);
    corpus.write("Kombucha culture.md", text);
    corpus.index();

    for (query, want) in [
        ("how often do I feed the sourdough", "Sourdough starter"),
        ("how often do I feed the kombucha", "Kombucha culture"),
    ] {
        let hits = corpus.search(&["--sem", query, "--threshold", "0.0"]);
        assert_eq!(
            hits.first().map(|h| h.stem()).as_deref(),
            Some(want),
            "{query:?}: {hits:?}"
        );
    }
}

/// Vectors embedded as raw chunks and vectors embedded as titled passages
/// are not comparable. An index of the first kind is rebuilt whole by the
/// next `--index`, and a search under the other mode is refused, not
/// answered from the wrong vectors.
#[test]
#[serial]
#[ignore = "e2e: needs the default model; run with --include-ignored"]
fn an_index_of_raw_chunks_is_rebuilt_not_mixed() {
    let corpus = Corpus::new();
    corpus.write("lamp.md", LAMP);
    corpus.write("fog.md", "# Fog signal\n\nTwo blasts every minute.\n");
    run_ok(
        corpus
            .rogo()
            .env("ROGO_TITLE_MODE", "off")
            .args(["--index", "-q", "."]),
    );

    let refused =
        run_err(
            corpus
                .rogo()
                .args(["--sem", "the lighthouse lamp", "--jsonl", "-q", "."]),
        );
    assert!(refused.contains("rogo --index"), "{refused}");

    let out = run_ok(corpus.rogo().args(["--index", "."]));
    let summary = parse_index_summary(&String::from_utf8_lossy(&out.stderr));
    assert_eq!(summary.added, 2, "a rebuild starts over: {summary:?}");
    assert_eq!(summary.unchanged, 0, "no old vector may stay: {summary:?}");

    let hits = corpus.search(&["--sem", "the lighthouse lamp", "--threshold", "0.0"]);
    assert_eq!(hits.first().map(|h| h.stem()).as_deref(), Some("lamp"));
}
