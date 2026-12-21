//! Shared helpers for the end-to-end tests.
//!
//! The e2e tests run the real `rogo` binary on real files and, where a test says
//! so, on the real default model. Those tests are `#[ignore]`d with a reason
//! that starts `e2e:`, so a plain `cargo test` stays offline and quick. Run
//! everything with
//!
//! ```text
//! cargo e2e
//! ```
//!
//! CI does, with the model cache restored. A test that needs the model must
//! assert on what the model returns: a test that passes when the search fails
//! proves nothing, and the old semantic tests did exactly that.

#![allow(dead_code)] // each test file uses a different subset

use serde_json::Value;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use tempfile::TempDir;

pub fn rogo_bin() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_rogo"))
}

/// `rogo` with every setting that changes its behaviour cleared, so a test sees
/// the defaults whatever the developer's shell exports.
pub fn rogo() -> Command {
    let mut cmd = Command::new(rogo_bin());
    for var in [
        "ROGO_GGUF_FILE",
        "ROGO_TIMING",
        "ROGO_QUERY_DEVICE",
        "ROGO_IN_PROCESS",
        "ROGO_TITLE_MODE",
        "ROGO_LEX_WEIGHT",
        "ROGO_AGREEMENT_WEIGHT",
    ] {
        cmd.env_remove(var);
    }
    // A short query-daemon idle: every test build is a new executable and so
    // a new daemon, and none of them should hold the model for a quarter of
    // an hour after the run.
    cmd.env("ROGO_DAEMON_IDLE_SECS", "60");
    cmd
}

/// The query daemon's socket path for `alias`, as the binary itself computes
/// it (unix only). Asking the binary is the one way that cannot drift from
/// what it actually uses.
#[cfg(unix)]
pub fn daemon_socket(alias: &str) -> PathBuf {
    let out = run_ok(rogo().args(["--daemon-socket", alias]));
    let path = String::from_utf8(out.stdout).expect("the socket path is utf-8");
    PathBuf::from(path.trim())
}

/// How many daemon socket files for `alias` exist right now: one per daemon,
/// live or dead-but-uncleared.
#[cfg(unix)]
pub fn daemon_socket_count(alias: &str) -> usize {
    let dir = daemon_socket(alias)
        .parent()
        .expect("a socket path has a directory")
        .to_path_buf();
    let prefix = format!("rogo-{alias}-");
    fs::read_dir(&dir)
        .map(|entries| {
            entries
                .flatten()
                .filter(|e| {
                    e.file_name()
                        .to_str()
                        .is_some_and(|n| n.starts_with(&prefix) && n.ends_with(".sock"))
                })
                .count()
        })
        .unwrap_or(0)
}

/// Stop the daemon serving `socket`: signal the exact pid it logged — never a
/// name pattern — and wait until its socket stops answering, so what it left
/// behind is exactly a dead socket. Does nothing when no daemon answers.
#[cfg(unix)]
pub fn kill_daemon(socket: &Path) {
    let mut log = socket.as_os_str().to_os_string();
    log.push(".log");
    let Ok(text) = fs::read_to_string(PathBuf::from(log)) else {
        return;
    };
    let Some(pid) = text.lines().find_map(|l| {
        l.split("pid ")
            .nth(1)?
            .split(' ')
            .next()?
            .parse::<i32>()
            .ok()
    }) else {
        return;
    };
    let _ = std::process::Command::new("kill")
        .arg(pid.to_string())
        .status();
    use std::os::unix::net::UnixStream;
    use std::time::{Duration, Instant};
    let deadline = Instant::now() + Duration::from_secs(10);
    while Instant::now() < deadline {
        if UnixStream::connect(socket).is_err() {
            return;
        }
        std::thread::sleep(Duration::from_millis(50));
    }
    panic!("daemon {pid} still answers on {}", socket.display());
}

/// Run a command and require success, with both streams in the failure message.
pub fn run_ok(cmd: &mut Command) -> Output {
    let out = cmd.output().expect("rogo should start");
    assert!(
        out.status.success(),
        "rogo {:?} exited {}\n--- stdout\n{}\n--- stderr\n{}",
        cmd.get_args().collect::<Vec<_>>(),
        out.status,
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr),
    );
    out
}

/// Run a command and require failure; returns stderr.
pub fn run_err(cmd: &mut Command) -> String {
    let out = cmd.output().expect("rogo should start");
    assert!(
        !out.status.success(),
        "rogo {:?} should have failed\n--- stdout\n{}",
        cmd.get_args().collect::<Vec<_>>(),
        String::from_utf8_lossy(&out.stdout),
    );
    String::from_utf8_lossy(&out.stderr).into_owned()
}

/// A directory of files that lives as long as the test.
pub struct Corpus {
    pub dir: TempDir,
}

impl Corpus {
    pub fn new() -> Self {
        Self {
            dir: TempDir::new().expect("temp dir"),
        }
    }

    pub fn path(&self) -> &Path {
        self.dir.path()
    }

    /// Write a file relative to the corpus root, creating parent directories.
    pub fn write(&self, rel: &str, content: impl AsRef<[u8]>) -> PathBuf {
        let path = self.path().join(rel);
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).expect("create parent");
        }
        fs::write(&path, content).expect("write file");
        path
    }

    pub fn remove(&self, rel: &str) {
        fs::remove_file(self.path().join(rel)).expect("remove file");
    }

    /// `rogo` run from the corpus root.
    pub fn rogo(&self) -> Command {
        let mut cmd = rogo();
        cmd.current_dir(self.path());
        cmd
    }

    /// Build or update the index, and require success.
    pub fn index(&self) -> Output {
        run_ok(self.rogo().args(["--index", "-q", "."]))
    }

    /// Run a search with `--jsonl` appended and parse every result line.
    /// `args` holds the mode, the query and any flags; the path is added.
    pub fn search(&self, args: &[&str]) -> Vec<Hit> {
        let out = run_ok(self.rogo().args(args).args(["--jsonl", "-q", "."]));
        parse_jsonl(&out.stdout)
    }
}

impl Default for Corpus {
    fn default() -> Self {
        Self::new()
    }
}

/// One result line of `--jsonl`.
#[derive(Debug, Clone)]
pub struct Hit {
    pub path: PathBuf,
    pub score: Option<f64>,
    pub lex_rank: Option<u64>,
    pub vec_rank: Option<u64>,
    pub raw: Value,
}

impl Hit {
    /// File name without its extension, which is the document id in the bench.
    pub fn stem(&self) -> String {
        self.path
            .file_stem()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_default()
    }

    pub fn file_name(&self) -> String {
        self.path
            .file_name()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_default()
    }
}

/// Parse `--jsonl` output. Lines that are not JSON objects fail the test,
/// because the format promises one object per line.
pub fn parse_jsonl(stdout: &[u8]) -> Vec<Hit> {
    String::from_utf8_lossy(stdout)
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|line| {
            let raw: Value = serde_json::from_str(line)
                .unwrap_or_else(|e| panic!("not a JSON line ({e}): {line}"));
            let path = raw
                .get("path")
                .or_else(|| raw.get("file"))
                .and_then(Value::as_str)
                .unwrap_or_else(|| panic!("result without a path: {line}"));
            let signals = raw.get("signals");
            Hit {
                path: PathBuf::from(path),
                score: raw.get("score").and_then(Value::as_f64),
                lex_rank: signals
                    .and_then(|s| s.get("lex_rank"))
                    .and_then(Value::as_u64),
                vec_rank: signals
                    .and_then(|s| s.get("vec_rank"))
                    .and_then(Value::as_u64),
                raw,
            }
        })
        .collect()
}

/// 1-based rank of the first result whose file stem is `stem`, counting each
/// file once, as the bench does.
pub fn rank_of(hits: &[Hit], stem: &str) -> Option<usize> {
    let mut seen: Vec<String> = Vec::new();
    for hit in hits {
        let s = hit.stem();
        if !seen.contains(&s) {
            seen.push(s.clone());
            if s == stem {
                return Some(seen.len());
            }
        }
    }
    None
}

pub struct BenchQuery {
    pub q: String,
    pub lang: String,
    pub answer: String,
}

/// The public cross-lingual benchmark in `bench/multilingual`: 40 documents in
/// five languages and 40 queries, each asked in a language other than its
/// answer's. Written out exactly as `run.py` does, so the scores match it.
pub struct Bench {
    pub corpus: Corpus,
    pub queries: Vec<BenchQuery>,
}

pub fn bench() -> Bench {
    let file = Path::new(env!("CARGO_MANIFEST_DIR")).join("bench/multilingual/corpus.json");
    let data: Value =
        serde_json::from_str(&fs::read_to_string(&file).expect("read bench corpus")).unwrap();
    let corpus = Corpus::new();
    for doc in data["documents"].as_array().unwrap() {
        corpus.write(
            &format!("{}.md", doc["id"].as_str().unwrap()),
            format!(
                "# {}\n\n{}\n",
                doc["title"].as_str().unwrap(),
                doc["text"].as_str().unwrap()
            ),
        );
    }
    let queries = data["queries"]
        .as_array()
        .unwrap()
        .iter()
        .map(|q| BenchQuery {
            q: q["q"].as_str().unwrap().to_string(),
            lang: q["lang"].as_str().unwrap().to_string(),
            answer: q["answer"].as_str().unwrap().to_string(),
        })
        .collect();
    Bench { corpus, queries }
}

/// Rank-1 count and MRR@5 of a search mode over the bench.
pub struct BenchScore {
    pub first: usize,
    pub mrr5: f64,
    pub misses: Vec<String>,
}

pub fn score_bench(bench: &Bench, mode: &[&str]) -> BenchScore {
    let mut first = 0;
    let mut rr = 0.0;
    let mut misses = Vec::new();
    for q in &bench.queries {
        let mut args: Vec<&str> = mode.to_vec();
        args.extend([
            q.q.as_str(),
            "--topk",
            "15",
            "--threshold",
            "0.0",
            "--no-snippet",
        ]);
        let hits = bench.corpus.search(&args);
        match rank_of(&hits, &q.answer) {
            Some(1) => {
                first += 1;
                rr += 1.0;
            }
            Some(r) => {
                if r <= 5 {
                    rr += 1.0 / r as f64;
                }
                misses.push(format!("{} -> {} at {r}", q.q, q.answer));
            }
            None => misses.push(format!("{} -> {} not found", q.q, q.answer)),
        }
    }
    BenchScore {
        first,
        mrr5: rr / bench.queries.len() as f64,
        misses,
    }
}

/// The hits with one entry per file, the first hit of each file kept, in
/// order. Search modes that report chunks can repeat a file; rankings and
/// order comparisons want it once.
pub fn uniq_hits(hits: &[Hit]) -> Vec<Hit> {
    let mut seen: Vec<String> = Vec::new();
    let mut out = Vec::new();
    for hit in hits {
        let stem = hit.stem();
        if !seen.contains(&stem) {
            seen.push(stem);
            out.push(hit.clone());
        }
    }
    out
}

/// `--status-json` of the index rooted at `root`, for tests that assert on
/// what the index believes it holds.
pub fn status_json(root: &Path) -> Value {
    let out = run_ok(rogo().current_dir(root).arg("--status-json"));
    serde_json::from_slice(&out.stdout).expect("--status-json prints one JSON object")
}

/// The counts parsed out of `--index`'s one-line summary on stderr, the new
/// engine's observable for what an incremental run actually did.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct IndexSummary {
    pub added: usize,
    pub updated: usize,
    pub removed: usize,
    pub unchanged: usize,
    pub chunks_embedded: usize,
}

pub fn parse_index_summary(stderr: &str) -> IndexSummary {
    let line = stderr
        .lines()
        .find(|l| l.starts_with("indexed: "))
        .unwrap_or_else(|| panic!("no index summary line in:\n{stderr}"));
    let number = |label: &str| -> usize {
        let i = line
            .find(&format!(" {label}"))
            .unwrap_or_else(|| panic!("no '{label}' in {line}"));
        line[..i]
            .rsplit(' ')
            .next()
            .unwrap_or_else(|| panic!("no number before '{label}' in {line}"))
            .parse()
            .unwrap_or_else(|_| panic!("not a number before '{label}' in {line}"))
    };
    IndexSummary {
        added: number("added"),
        updated: number("updated"),
        removed: number("removed"),
        unchanged: number("unchanged"),
        chunks_embedded: number("chunks embedded"),
    }
}

/// Run a command that must fail, and return its exit code with both streams,
/// for tests that pin an exact exit status and message rather than just
/// failure.
pub fn run_exit(cmd: &mut Command) -> (Option<i32>, String, String) {
    let out = cmd.output().expect("rogo should start");
    assert!(
        !out.status.success(),
        "rogo {:?} should have failed\n--- stdout\n{}",
        cmd.get_args().collect::<Vec<_>>(),
        String::from_utf8_lossy(&out.stdout),
    );
    (
        out.status.code(),
        String::from_utf8_lossy(&out.stdout).into_owned(),
        String::from_utf8_lossy(&out.stderr).into_owned(),
    )
}
