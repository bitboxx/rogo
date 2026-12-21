//! `--hints` end to end, through the real binary: the report follows the
//! results without changing them, counts what the index holds, follows the
//! index when a file changes, and says so where it has nothing to report on.

mod common;

use common::{Corpus, parse_jsonl, run_exit, run_ok};
use serde_json::Value;
use serial_test::serial;

fn garden() -> Corpus {
    let corpus = Corpus::new();
    corpus.write(
        "beds.md",
        "# Beds\n\nThe gardens need mulch. Raised beds drain well, and mulch keeps the gardens moist.\n",
    );
    corpus.write(
        "tools.md",
        "# Tools\n\nA gardener sharpens the spade. The spade and the trowel hang in the shed.\n",
    );
    corpus.write(
        "shed.md",
        "# Shed\n\nThe shed roof leaks. Mulch is stored in the shed, the trowel too.\n",
    );
    corpus.write(
        "bread.md",
        "# Bread\n\nKnead the dough and let it rise in a warm kitchen.\n",
    );
    corpus
}

/// The stdout lines of a `--jsonl` run: the result lines, and the hints
/// object when the last line is one.
fn split(stdout: &[u8]) -> (Vec<String>, Option<Value>) {
    let mut lines: Vec<String> = String::from_utf8_lossy(stdout)
        .lines()
        .map(str::to_string)
        .collect();
    let hints = lines
        .last()
        .and_then(|l| serde_json::from_str::<Value>(l).ok())
        .and_then(|v| v.get("hints").cloned());
    if hints.is_some() {
        lines.pop();
    }
    (lines, hints)
}

fn term<'a>(hints: &'a Value, name: &str) -> &'a Value {
    hints["terms"]
        .as_array()
        .expect("terms is an array")
        .iter()
        .find(|t| t["term"] == name)
        .unwrap_or_else(|| panic!("no term {name} in {hints}"))
}

/// The report is one more line after the results, and the results are the
/// ones the same search gives without it, in both modes that have a lexical
/// method. A term no file holds counts 0 and comes with the forms the files
/// do hold.
#[test]
#[serial]
#[ignore = "e2e: needs the default model; run with --include-ignored"]
fn hints_follow_the_results_and_leave_them_as_they_were() {
    let corpus = garden();
    corpus.index();
    for mode in ["--lex", "--hybrid"] {
        let args = [
            mode,
            "how do I look after the garden",
            "--term",
            "garden",
            "--term",
            "spade",
            "--term",
            "raised beds",
            "--jsonl",
            "--no-snippet",
            "-q",
            ".",
        ];
        let plain = run_ok(corpus.rogo().args(args));
        let hinted = run_ok(corpus.rogo().args(args).arg("--hints"));
        let (plain_rows, none) = split(&plain.stdout);
        let (rows, hints) = split(&hinted.stdout);
        assert!(none.is_none(), "{mode}: no report without the flag");
        assert_eq!(rows, plain_rows, "{mode}: the results must not change");
        assert!(!rows.is_empty(), "{mode}");
        let hints = hints.unwrap_or_else(|| panic!("{mode}: the last line is the report"));

        let garden = term(&hints, "garden");
        assert_eq!(garden["docs"], 0, "{mode}: {hints}");
        let related: Vec<&str> = garden["related"]
            .as_array()
            .unwrap()
            .iter()
            .map(|r| r["word"].as_str().unwrap())
            .collect();
        assert!(related.contains(&"gardens"), "{mode}: {hints}");
        assert_eq!(garden["related"][0]["why"], "stem", "{mode}: {hints}");
        assert_eq!(term(&hints, "spade")["docs"], 1, "{mode}: {hints}");
        assert_eq!(term(&hints, "raised beds")["docs"], 1, "{mode}: {hints}");
        assert_eq!(term(&hints, "beds")["docs"], 1, "{mode}: {hints}");

        let top: Vec<&str> = hints["top_hit_words"]
            .as_array()
            .unwrap()
            .iter()
            .map(|w| w["word"].as_str().unwrap())
            .collect();
        assert!(top.contains(&"trowel"), "{mode}: {hints}");
        assert!(
            !top.contains(&"spade"),
            "{mode}: a term is not news: {hints}"
        );
    }
}

/// Text mode prints the report as an indented block under one `hints:` line,
/// after the last result.
#[test]
#[serial]
#[ignore = "e2e: needs the default model; run with --include-ignored"]
fn text_mode_prints_a_block_after_the_results() {
    let corpus = garden();
    corpus.index();
    let out = run_ok(corpus.rogo().args([
        "--lex", "q", "--term", "garden", "--term", "spade", "--hints", "-q", ".",
    ]));
    let stdout = String::from_utf8_lossy(&out.stdout);
    let (results, block) = stdout
        .split_once("\nhints:\n")
        .unwrap_or_else(|| panic!("no hints block in:\n{stdout}"));
    assert!(results.contains("tools.md"), "{stdout}");
    assert!(
        block.contains("  garden: 0 documents; indexed words like it: "),
        "{stdout}"
    );
    assert!(block.contains("  spade: 1 document\n"), "{stdout}");
    assert!(block.contains("  the best hits also use: "), "{stdout}");
    assert!(
        block.lines().all(|l| l.starts_with("  ")),
        "every line of the block is indented:\n{stdout}"
    );
}

/// The counts follow the index: after a file changes and `--index` runs, the
/// report counts the new text, not the copy of the term list an earlier
/// `--index` stored.
#[test]
#[serial]
#[ignore = "e2e: needs the default model; run with --include-ignored"]
fn hints_follow_the_index_after_a_file_changes() {
    let corpus = garden();
    corpus.index();
    let report = |corpus: &Corpus| {
        let out = run_ok(corpus.rogo().args([
            "--lex", "q", "--term", "spade", "--term", "tulips", "--hints", "--jsonl", "-q", ".",
        ]));
        split(&out.stdout).1.expect("a report")
    };
    let before = report(&corpus);
    assert_eq!(term(&before, "spade")["docs"], 1, "{before}");
    assert_eq!(term(&before, "tulips")["docs"], 0, "{before}");

    corpus.write(
        "shed.md",
        "# Shed\n\nTulips in pots, and a second spade by the door.\n",
    );
    corpus.index();
    let after = report(&corpus);
    assert_eq!(term(&after, "spade")["docs"], 2, "{after}");
    assert_eq!(term(&after, "tulips")["docs"], 1, "{after}");

    corpus.remove("shed.md");
    corpus.index();
    let gone = report(&corpus);
    assert_eq!(term(&gone, "spade")["docs"], 1, "{gone}");
    assert_eq!(term(&gone, "tulips")["docs"], 0, "{gone}");
}

/// A search that matches nothing still reports: that every term counts 0 is
/// exactly what the caller needs to hear. The exit code stays 1.
#[test]
#[serial]
#[ignore = "e2e: needs the default model; run with --include-ignored"]
fn a_search_without_matches_still_reports() {
    let corpus = garden();
    corpus.index();
    let (code, stdout, stderr) = run_exit(corpus.rogo().args([
        "--lex",
        "q",
        "--term",
        "xylophone",
        "--hints",
        "--jsonl",
        ".",
    ]));
    assert_eq!(code, Some(1), "{stderr}");
    assert!(stderr.contains("No matches found"), "{stderr}");
    let (rows, hints) = split(stdout.as_bytes());
    assert!(rows.is_empty(), "{stdout}");
    let hints = hints.expect("a report");
    assert_eq!(term(&hints, "xylophone")["docs"], 0, "{hints}");
}

/// `--hints` reports on the lexical method's terms. `--sem` has none: the
/// flag is named as inert, and stdout carries results only.
#[test]
#[serial]
#[ignore = "e2e: needs the default model; run with --include-ignored"]
fn sem_names_hints_as_inert_and_prints_none() {
    let corpus = garden();
    corpus.index();
    let out = run_ok(corpus.rogo().args([
        "--sem",
        "tools for digging",
        "--threshold",
        "0.0",
        "--hints",
        "--jsonl",
        ".",
    ]));
    assert!(
        String::from_utf8_lossy(&out.stderr)
            .contains("rogo: warning: --hints has no effect in --sem mode"),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let (rows, hints) = split(&out.stdout);
    assert!(hints.is_none());
    assert_eq!(parse_jsonl(&out.stdout).len(), rows.len());
}

/// Regex mode has no index to report on, and says so.
#[test]
fn regex_mode_names_hints_as_inert() {
    let corpus = Corpus::new();
    corpus.write("a.md", "needle here\n");
    let out = run_ok(corpus.rogo().args(["--hints", "needle", "."]));
    assert!(
        String::from_utf8_lossy(&out.stderr)
            .contains("rogo: warning: --hints has no effect in regex mode"),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(!String::from_utf8_lossy(&out.stdout).contains("hints"));
}
