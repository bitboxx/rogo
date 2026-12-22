//! rogo: multilingual search over a folder of text.
//!
//! Three ranked methods over one index (`--lex` BM25, `--sem` embeddings,
//! `--hybrid` both fused) and a plain regex mode that needs no index.
//!
//! The invariants this design exists for:
//! 1. A document is its root-relative path (`corpus::RelPath`). Both ranked
//!    methods return it, fusion compares it, output prints it through
//!    `Corpus::display`. The working directory never matters.
//! 2. The model's prompts are applied in `embed` and nowhere else.
//! 3. Search never writes the index. `--index`, `--add` and `--clean` do, and
//!    so do `--enrich-import` and `--enrich-clear`.
//! 4. One store: `.rogo/index.db`.
//! 5. stdout carries results only.
//!
//! The keyword method can also match enrichment terms: search words that a
//! generator outside rogo wrote for a chunk and that `--enrich-import` stored
//! (see `enrich`). They sit in a third keyword column at a tenth of the
//! text's weight, and an index without them ranks as it always did.
//!
//! `--sem` and `--hybrid` embed their query through a resident daemon (unix):
//! the first search starts it, later ones connect, `ROGO_IN_PROCESS=1` embeds
//! in the process instead. Indexing never uses it — it embeds documents in
//! the process that runs `--index`.
//!
//! `--embed` streams JSONL vectors without an index or daemon. It loads one
//! model, emits `{"signature": "...", "dims": N}`, then answers each
//! `{"role": "query" | "document", "texts": [...]}` with `{"vectors": [...]}`
//! or `{"error": "..."}`. Prompts stay in `embed`; each line is flushed,
//! bad requests do not end the stream, and stdin EOF exits successfully.
//!
//! A build with the `embedded-model` feature carries one GGUF inside the
//! binary (build.rs reads `ROGO_EMBED_GGUF` and `ROGO_EMBED_ALIAS`) and that
//! alias becomes the build's default model. `models::gguf_path` then writes
//! the bytes once to `~/.cache/rogo/models/embedded/<blake3>.gguf` — temp
//! file, fsync, atomic rename — and trusts a right-size file thereafter, so
//! the one binary works offline on a fresh machine. A normal build has none
//! of this.
//!
//! Exit codes: 0 when something was found or a command succeeded, 1 for no
//! match ("No matches found" on stderr) and for errors (message on stderr),
//! 2 for a usage error and, in regex mode, for files that could not be read
//! when nothing matched.
mod chunk;
mod corpus;
#[cfg(unix)]
mod daemon;
mod embed;
mod embed_stream;
mod enrich;
mod grep;
mod index;
mod models;
mod output;
mod search;
mod store;
mod walk;

use clap::Parser;
use output::{Format, OutputOptions};
use std::path::PathBuf;
use std::process::ExitCode;

#[derive(Parser, Debug)]
#[command(
    name = "rogo",
    version = version_line(),
    about = "Multilingual search over a folder of text: BM25 and embeddings, fused"
)]
struct Cli {
    /// The query: a regex in regex mode, text for --lex, --sem and --hybrid.
    pattern: Option<String>,
    /// Files or directories to search. Default: the current directory.
    paths: Vec<PathBuf>,

    // Mode
    /// Rank by meaning, with the embedding model.
    #[arg(long, group = "mode")]
    sem: bool,
    /// Rank by BM25 over file text and path.
    #[arg(long, group = "mode")]
    lex: bool,
    /// Both, fused by reciprocal rank, one result per file.
    #[arg(long, group = "mode")]
    hybrid: bool,
    /// Plain regex search (the default).
    #[arg(long, group = "mode")]
    regex: bool,
    /// Stream query and document vectors as JSON lines on stdin/stdout.
    #[arg(long, groups = ["mode", "command"])]
    embed: bool,

    // Ranked search
    /// A keyword for the lexical method, matched as a phrase; repeatable. Replaces the query there.
    #[arg(long = "term", value_name = "TERM")]
    terms: Vec<String>,
    /// Number of results (default 10 for ranked modes).
    #[arg(long, visible_alias = "limit", value_name = "N")]
    topk: Option<usize>,
    /// Minimum semantic score, -1.0 to 1.0 (default: the model's own).
    #[arg(long)]
    threshold: Option<f32>,
    /// Show scores in text output.
    #[arg(long)]
    scores: bool,

    // Regex mode
    /// Print line numbers with regex matches.
    #[arg(short = 'n', long = "line-number")]
    line_number: bool,
    /// Ignore case in regex mode.
    #[arg(short = 'i', long = "ignore-case")]
    ignore_case: bool,
    /// Match whole words only in regex mode.
    #[arg(short = 'w', long = "word-regexp")]
    word_regexp: bool,
    /// Treat the pattern as a literal string, not a regex.
    #[arg(short = 'F', long = "fixed-strings")]
    fixed_strings: bool,
    /// Print only the names of files with matches.
    #[arg(short = 'l', long = "files-with-matches")]
    files_with_matches: bool,
    /// Number of context lines around each regex match.
    #[arg(short = 'C', long = "context", value_name = "N")]
    context: Option<usize>,
    /// Accepted for grep compatibility; directories are always searched recursively.
    #[arg(short = 'r', long = "recursive")]
    recursive: bool,

    // Output
    /// One JSON object per result, the old engine's field names.
    #[arg(long, group = "format")]
    json: bool,
    /// One JSON object per result.
    #[arg(long, group = "format")]
    jsonl: bool,
    /// Leave the snippet out of JSON and JSONL results.
    #[arg(long = "no-snippet")]
    no_snippet: bool,
    /// No progress or banners on stderr.
    #[arg(short = 'q', long)]
    quiet: bool,

    // Which files
    /// Include dot-files and dot-directories.
    #[arg(long)]
    hidden: bool,
    /// Do not read .gitignore files.
    #[arg(long = "no-ignore")]
    no_ignore: bool,
    /// Do not read .rogoignore files.
    #[arg(long = "no-rogoignore")]
    no_rogoignore: bool,

    // Index
    /// Build or update the index of the given directory.
    #[arg(long, group = "command")]
    index: bool,
    /// Index or re-index one file.
    #[arg(long, value_name = "FILE", group = "command")]
    add: Option<PathBuf>,
    /// Remove the index.
    #[arg(long, group = "command")]
    clean: bool,
    /// Accepted for compatibility; the index cannot hold orphans.
    #[arg(long = "clean-orphans", group = "command")]
    clean_orphans: bool,
    /// What is indexed, and with which model (stderr).
    #[arg(long, group = "command")]
    status: bool,
    /// `--status` plus source and index sizes.
    #[arg(long = "status-verbose", group = "command")]
    status_verbose: bool,
    /// `--status` as JSON on stdout.
    #[arg(long = "status-json", group = "command")]
    status_json: bool,
    /// Embedding model alias for --index or --embed (default: gemma-q4, or the index's own).
    #[arg(long, value_name = "ALIAS")]
    model: Option<String>,

    // Enrichment terms
    /// Print the chunks that have no enrichment terms, as JSON lines (hash, path, text).
    #[arg(long = "enrich-export", group = "command")]
    enrich_export: bool,
    /// Store enrichment terms from JSON lines ({"hash": ..., "terms": [...]}; - for stdin).
    #[arg(long = "enrich-import", value_name = "FILE", group = "command")]
    enrich_import: Option<PathBuf>,
    /// Remove all enrichment terms.
    #[arg(long = "enrich-clear", group = "command")]
    enrich_clear: bool,

    // Daemon (unix); hidden: started by rogo itself, not by users
    /// Run as the query daemon for `--sem`/`--hybrid` (started by rogo itself).
    #[cfg(unix)]
    #[arg(long, hide = true, value_name = "ALIAS", group = "command")]
    query_daemon: Option<String>,
    /// Print the query daemon's socket path for ALIAS and exit.
    #[cfg(unix)]
    #[arg(long, hide = true, value_name = "ALIAS", group = "command")]
    daemon_socket: Option<String>,
}

fn main() -> ExitCode {
    // A closed pipe must end us the way it ends grep, not with a panic.
    #[cfg(unix)]
    unsafe {
        libc::signal(libc::SIGPIPE, libc::SIG_DFL);
    }
    let cli = Cli::parse();
    let code = match run(cli) {
        Ok(code) => code,
        Err(e) => {
            eprintln!("Error: {e:#}");
            ExitCode::from(1)
        }
    };
    // Last thing before exit: drop the model in the order ggml requires.
    embed::shutdown();
    code
}

fn run(cli: Cli) -> anyhow::Result<ExitCode> {
    let walk_opts = walk::WalkOptions {
        hidden: cli.hidden,
        no_rogoignore: cli.no_rogoignore,
        no_ignore: cli.no_ignore,
    };

    // NaN parses as f32 and then compares false against everything, so a
    // bogus threshold used to end in a bare "No matches found" (or silently
    // disabled the filter on --lex).
    if cli.threshold.is_some_and(|t| !(-1.0..=1.0).contains(&t)) {
        anyhow::bail!(
            "--threshold must be a number between -1.0 and 1.0 (got {})",
            cli.threshold.unwrap()
        );
    }

    // ---- Daemon ----------------------------------------------------------
    #[cfg(unix)]
    if let Some(alias) = &cli.query_daemon {
        daemon::serve(alias)?;
        return Ok(ExitCode::SUCCESS);
    }
    #[cfg(unix)]
    if let Some(alias) = &cli.daemon_socket {
        println!("{}", daemon::socket_path(alias).display());
        return Ok(ExitCode::SUCCESS);
    }

    if cli.embed {
        embed_stream::run(cli.model.as_deref())?;
        return Ok(ExitCode::SUCCESS);
    }

    // ---- Index commands -------------------------------------------------
    if cli.index {
        let targets = command_targets(&cli);
        for path in &targets {
            let corpus = corpus::Corpus::for_index(path)?;
            let report = index::update(
                &corpus,
                &index::IndexOptions {
                    model: cli.model.clone(),
                    walk: walk_opts.clone(),
                    quiet: cli.quiet,
                },
            )?;
            if !cli.quiet {
                eprintln!("{}", report.summary());
            }
        }
        return Ok(ExitCode::SUCCESS);
    }

    if let Some(file) = &cli.add {
        let corpus = corpus::Corpus::for_command(file)?;
        let Some(rel) = corpus.rel(file) else {
            anyhow::bail!("{} is not under {}", file.display(), corpus.root.display());
        };
        let report = index::add_file(
            &corpus,
            &rel,
            &index::IndexOptions {
                model: cli.model.clone(),
                walk: walk_opts.clone(),
                quiet: cli.quiet,
            },
        )?;
        if !cli.quiet {
            eprintln!("{}", report.summary());
        }
        return Ok(ExitCode::SUCCESS);
    }

    if cli.clean {
        for path in command_targets(&cli) {
            let corpus = corpus::Corpus::for_command(&path)?;
            let legacy_left = index::clean(&corpus)?;
            if !cli.quiet {
                eprintln!("Index cleaned: {}", corpus.index_dir().display());
                for dir in legacy_left {
                    eprintln!(
                        "rogo: note: a legacy {} index was left in place at {}",
                        dir.file_name().unwrap_or_default().to_string_lossy(),
                        dir.display()
                    );
                }
            }
        }
        return Ok(ExitCode::SUCCESS);
    }

    if cli.clean_orphans {
        // The store cannot hold orphans: each file is written and dropped in
        // one transaction. Accepted for compatibility, and it does what it
        // promises anyway by removing index entries for deleted files.
        for path in command_targets(&cli) {
            let corpus = corpus::Corpus::for_command(&path)?;
            if store::Store::open_read(&corpus)?.is_some() {
                let report = index::update(
                    &corpus,
                    &index::IndexOptions {
                        model: cli.model.clone(),
                        walk: walk_opts.clone(),
                        quiet: cli.quiet,
                    },
                )?;
                if !cli.quiet {
                    eprintln!("{}", report.summary());
                }
            }
        }
        return Ok(ExitCode::SUCCESS);
    }

    if cli.status || cli.status_verbose || cli.status_json {
        return status(&cli);
    }

    // ---- Enrichment terms -------------------------------------------------
    if cli.enrich_export {
        use std::io::Write;
        let mut out = std::io::BufWriter::new(std::io::stdout().lock());
        for path in command_targets(&cli) {
            let corpus = corpus::Corpus::for_command(&path)?;
            let report = index::enrich_export(&corpus, &mut out)?;
            if !cli.quiet {
                eprintln!("exported: {} chunks without terms", report.chunks);
                if report.files_skipped > 0 {
                    eprintln!(
                        "rogo: warning: {} files changed since they were indexed and were \
                         left out; run `rogo --index`",
                        report.files_skipped
                    );
                }
            }
        }
        out.flush()?;
        return Ok(ExitCode::SUCCESS);
    }

    if let Some(file) = &cli.enrich_import {
        let name = file.display().to_string();
        let rows = if file.as_os_str() == "-" {
            index::read_terms(std::io::stdin().lock(), "stdin")?
        } else {
            let input =
                std::fs::File::open(file).map_err(|e| anyhow::anyhow!("reading {name}: {e}"))?;
            index::read_terms(std::io::BufReader::new(input), &name)?
        };
        for path in command_targets(&cli) {
            let corpus = corpus::Corpus::for_command(&path)?;
            let fill = index::enrich_import(&corpus, &rows)?;
            if !cli.quiet {
                eprintln!(
                    "imported: terms for {} chunks; {} files carry terms, {} keyword rows rewritten",
                    rows.len(),
                    fill.files_with_terms,
                    fill.rows_rewritten
                );
            }
            warn_deferred(&cli, &fill);
        }
        return Ok(ExitCode::SUCCESS);
    }

    if cli.enrich_clear {
        for path in command_targets(&cli) {
            let corpus = corpus::Corpus::for_command(&path)?;
            let fill = index::enrich_clear(&corpus)?;
            if !cli.quiet {
                eprintln!(
                    "enrichment terms cleared: {} keyword rows rewritten",
                    fill.rows_rewritten
                );
            }
            warn_deferred(&cli, &fill);
        }
        return Ok(ExitCode::SUCCESS);
    }

    // ---- Search ----------------------------------------------------------
    let Some(pattern) = cli.pattern.clone() else {
        anyhow::bail!("a query is required; see rogo --help");
    };
    let paths: Vec<PathBuf> = if cli.paths.is_empty() {
        vec![PathBuf::from(".")]
    } else {
        cli.paths.clone()
    };
    let format = if cli.json {
        Format::Json
    } else if cli.jsonl {
        Format::Jsonl
    } else {
        Format::Text
    };
    let out_opts = OutputOptions {
        format,
        snippet: !cli.no_snippet,
        scores: cli.scores,
        line_numbers: cli.line_number,
        files_only: cli.files_with_matches,
        filenames: false,
    };
    warn_inert_flags(&cli);
    let mut found = 0usize;
    // Regex mode only: files that could not be read (see `grep`).
    let mut read_errors = 0usize;

    for path in &paths {
        let show_filenames = paths.len() > 1 || path.is_dir();
        let out_opts = OutputOptions {
            filenames: show_filenames,
            ..out_opts
        };

        if cli.sem || cli.lex || cli.hybrid {
            let (corpus, scope) = corpus::Corpus::for_search(path)?;
            let Some(store) = store::Store::open_read(&corpus)? else {
                anyhow::bail!(
                    "No rogo index found at {}; run `rogo --index` first",
                    corpus.root.display()
                );
            };
            if !cli.quiet {
                let stale = index::stale_count(&corpus, &walk_opts)?;
                if stale > 0 {
                    eprintln!(
                        "rogo: warning: index is stale ({stale} files added, changed or gone); \
                         run `rogo --index`"
                    );
                }
            }
            let meta = store.meta()?;
            let spec = models::resolve(&meta.model_repo)?;
            // The stored signature says what the index's vectors are; the
            // one this build computes now says what it would embed a query
            // with. They differ when ROGO_GGUF_FILE was repointed (or the
            // file replaced) since indexing, or when the prompts, pooling or
            // chunker changed under the alias: querying across that mixes
            // two models' spaces, so refuse and name the rebuild. --index
            // detects the same mismatch and rebuilds on its own.
            let now = models::signature(spec);
            if now != meta.signature {
                anyhow::bail!(
                    "the index at {} was built with different weights or settings \
                     (signature {} != {}); run `rogo --index` to rebuild it",
                    corpus.index_dir().display(),
                    meta.signature,
                    now
                );
            }
            let query = search::Query {
                text: pattern.clone(),
                terms: cli.terms.clone(),
                topk: cli.topk.unwrap_or(10),
                threshold: cli.threshold,
                scope,
            };
            let hits = if cli.lex {
                search::lexical(&store, &corpus, &query)?
            } else {
                let mut embedder = query_embedder(spec)?;
                if cli.sem {
                    search::semantic(&store, &mut *embedder, &query, spec.threshold)?
                } else {
                    search::hybrid(&store, &corpus, &mut *embedder, &query, spec.threshold)?
                }
            };
            found += output::print_hits(&corpus, &hits, &out_opts)?;
        } else {
            let (corpus, scope) = corpus::Corpus::plain(path)?;
            let opts = grep::GrepOptions {
                pattern: pattern.clone(),
                ignore_case: cli.ignore_case,
                word: cli.word_regexp,
                fixed: cli.fixed_strings,
                context: cli.context.unwrap_or(0),
                files_only: cli.files_with_matches,
                limit: cli.topk,
                walk: walk_opts.clone(),
            };
            let outcome = grep::grep(&corpus, &opts, &scope)?;
            found += output::print_matches(&corpus, &outcome.matches, &out_opts)?;
            read_errors += outcome.read_errors;
        }
    }

    if found == 0 {
        // grep's third exit code: an error occurred and nothing matched.
        // The warnings on stderr said what could not be read.
        if read_errors > 0 {
            return Ok(ExitCode::from(2));
        }
        eprintln!("No matches found");
        return Ok(ExitCode::from(1));
    }
    Ok(ExitCode::SUCCESS)
}

/// The one line an enrichment command prints when it had to leave files as
/// they were: their keyword rows can only be rewritten with the text that
/// was indexed, and the file on disk is no longer that.
fn warn_deferred(cli: &Cli, fill: &store::EnrichFill) {
    if !cli.quiet && fill.files_deferred > 0 {
        eprintln!(
            "rogo: warning: {} files changed since they were indexed and keep their old \
             terms; run `rogo --index`",
            fill.files_deferred
        );
    }
}

/// One stderr line per flag that does nothing in the chosen mode, so a user
/// narrowing a semantic search with `--term` hears that nothing happened.
/// Not an error — grep-style muscle memory keeps working — and `-n` and `-l`
/// are absent because ranked output honours them. A wrapper script that
/// passes only the flags its mode uses never sees a warning.
fn warn_inert_flags(cli: &Cli) {
    if cli.quiet {
        return;
    }
    let ranked = cli.sem || cli.lex || cli.hybrid;
    let mode = if cli.sem {
        "--sem"
    } else if cli.lex {
        "--lex"
    } else if cli.hybrid {
        "--hybrid"
    } else {
        "regex"
    };
    let mut inert: Vec<&str> = Vec::new();
    if ranked {
        if cli.ignore_case {
            inert.push("-i");
        }
        if cli.word_regexp {
            inert.push("-w");
        }
        if cli.fixed_strings {
            inert.push("-F");
        }
        if cli.context.is_some() {
            inert.push("-C");
        }
    }
    // `--term` feeds the lexical method, which --lex and --hybrid have and
    // --sem and regex mode do not.
    if !cli.terms.is_empty() && (cli.sem || !ranked) {
        inert.push("--term");
    }
    for flag in inert {
        eprintln!("rogo: warning: {flag} has no effect in {mode} mode");
    }
}

/// The paths an index command works on: the arguments, or `.` when none.
/// A command takes no query, so a lone positional argument is its path —
/// clap cannot know that and files it under `pattern`.
fn command_targets(cli: &Cli) -> Vec<PathBuf> {
    if !cli.paths.is_empty() {
        cli.paths.clone()
    } else if let Some(path) = &cli.pattern {
        vec![PathBuf::from(path)]
    } else {
        vec![PathBuf::from(".")]
    }
}

/// The `--version` line: the crate version, plus the model a
/// `embedded-model` build carries inside the binary.
#[cfg(feature = "embedded-model")]
fn version_line() -> &'static str {
    concat!(
        env!("CARGO_PKG_VERSION"),
        " (embedded model: ",
        env!("ROGO_EMBED_ALIAS"),
        ")"
    )
}

#[cfg(not(feature = "embedded-model"))]
fn version_line() -> &'static str {
    env!("CARGO_PKG_VERSION")
}

/// `--status`, `--status-verbose` (stderr) and `--status-json` (stdout).
fn status(cli: &Cli) -> anyhow::Result<ExitCode> {
    if let Some(alias) = models::embedded_alias() {
        eprintln!("Embedded model: {alias}");
    }
    for path in command_targets(cli) {
        let corpus = corpus::Corpus::for_command(&path)?;
        let store = store::Store::open_read(&corpus)?;
        let stats = match &store {
            Some(s) => s.stats()?,
            None => Default::default(),
        };
        let meta = match &store {
            Some(s) => Some(s.meta()?),
            None => None,
        };
        // Chunk texts that have enrichment terms stored, and files whose
        // keyword row carries at least one.
        let (enriched_texts, enriched_files) = match &store {
            Some(s) => s.enrichment_counts()?,
            None => (0, 0),
        };
        if cli.status_json {
            let json = serde_json::json!({
                "path": corpus.root.display().to_string(),
                "embedded_model": models::embedded_alias(),
                "index_exists": store.is_some(),
                "total_files": stats.files,
                "total_chunks": stats.chunks,
                "embedded_chunks": stats.embedded_chunks,
                "total_size_bytes": stats.source_bytes,
                "index_size_bytes": stats.db_bytes,
                "enrichment": {
                    "chunk_texts": enriched_texts,
                    "files": enriched_files,
                },
                "model": meta.as_ref().map(|m| serde_json::json!({
                    "name": m.model_repo,
                    "alias": m.model_alias,
                    "dimensions": m.dims,
                })),
            });
            println!("{}", serde_json::to_string_pretty(&json)?);
            continue;
        }
        // An existing index with no files is still an index: report it as
        // one (0 files) rather than claiming there is none.
        if store.is_none() {
            eprintln!("No index found at {}", corpus.root.display());
            eprintln!("Run `rogo --index .` to create an index");
            continue;
        }
        eprintln!("Index location: {}", corpus.index_dir().display());
        eprintln!("Files indexed: {}", stats.files);
        eprintln!("  Total chunks: {}", stats.chunks);
        eprintln!("  Embedded chunks: {}", stats.embedded_chunks);
        if let Some(m) = &meta {
            eprintln!(
                "  Model: {} (alias '{}', {} dims)",
                m.model_repo, m.model_alias, m.dims
            );
        }
        if enriched_texts > 0 {
            eprintln!(
                "  Enrichment terms: for {enriched_texts} chunk texts, in the keyword rows of \
                 {enriched_files} files"
            );
        }
        if cli.status_verbose {
            let source_mb = stats.source_bytes as f64 / (1024.0 * 1024.0);
            let index_mb = stats.db_bytes as f64 / (1024.0 * 1024.0);
            eprintln!("  Source size: {source_mb:.1} MB");
            eprintln!("  Index size: {index_mb:.1} MB");
            if stats.source_bytes > 0 {
                let ratio = stats.db_bytes as f64 / stats.source_bytes as f64;
                eprintln!("  Compression: {:.1}x ({:.1}%)", 1.0 / ratio, ratio * 100.0);
            }
        }
    }
    Ok(ExitCode::SUCCESS)
}

/// The embedder a `--sem`/`--hybrid` search embeds its query with: the query
/// daemon's (unix), which applies the query prompt on its side in `embed`, or
/// the model loaded in this process when there is no daemon to reach or
/// `ROGO_IN_PROCESS=1` asks for none.
#[cfg(unix)]
fn query_embedder(spec: &'static models::ModelSpec) -> anyhow::Result<Box<dyn embed::Embedder>> {
    daemon::embedder(spec)
}

#[cfg(not(unix))]
fn query_embedder(spec: &'static models::ModelSpec) -> anyhow::Result<Box<dyn embed::Embedder>> {
    Ok(Box::new(embed::LlamaEmbedder::load(
        spec,
        embed::query_device(),
    )?))
}
