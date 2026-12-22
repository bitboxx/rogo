//! Building and updating the index. The only code that writes the store.
//!
//! A file is re-read only when its size or mtime changed, and re-embedded
//! only when its blake3 hash changed. Deleted files are removed in the same
//! run. The model comes from `--model`, else from the existing index, else
//! the default; a different model than the index holds means a full rebuild.
//!
//! The enrichment commands live here too (`enrich_export`, `enrich_import`,
//! `enrich_clear`; see `enrich` for what the terms are). The keyword columns
//! are brought in line with the stored terms at the end of every command that
//! writes: `--index` and `--add`, because a file that came, changed or went
//! moves what the corpus-wide rule drops, and the two enrichment commands
//! that change the terms themselves.

use crate::corpus::{Corpus, LEGACY_INDEX_DIR, RENAMED_INDEX_DIR, RelPath};
use crate::embed::{Device, Embedder, LlamaEmbedder};
use crate::enrich::{self, TermsRow};
use crate::models::{self, ModelSpec};
use crate::store::{EnrichFill, FileRecord, IndexMeta, Store, indexed_text};
use crate::walk::WalkOptions;
use anyhow::{Context, Result, anyhow, bail};
use std::path::PathBuf;
use std::time::Instant;

#[derive(Debug, Clone, Default)]
pub struct IndexOptions {
    /// Model alias from `--model`; `None` keeps the index's own.
    pub model: Option<String>,
    pub walk: WalkOptions,
    /// No progress output on stderr.
    pub quiet: bool,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct IndexReport {
    pub added: usize,
    pub updated: usize,
    pub removed: usize,
    pub unchanged: usize,
    /// Files skipped because they could not be read (permissions) or are not
    /// UTF-8 text. They do not fail the run.
    pub skipped: usize,
    pub chunks_embedded: usize,
    /// The BM25 index was rebuilt from the files: its statistics disagreed
    /// with its rows (see `repair_fts_totals`), or the index came from the
    /// previous schema (see `Store::open_write`).
    pub keyword_index_rebuilt: bool,
}

impl IndexReport {
    /// The one-line summary `--index` prints on stderr.
    pub fn summary(&self) -> String {
        let skipped = if self.skipped > 0 {
            format!(", {} skipped", self.skipped)
        } else {
            String::new()
        };
        let rebuilt = if self.keyword_index_rebuilt {
            ", keyword index rebuilt"
        } else {
            ""
        };
        format!(
            "indexed: {} added, {} updated, {} removed, {} unchanged, {} chunks embedded{skipped}{rebuilt}",
            self.added, self.updated, self.removed, self.unchanged, self.chunks_embedded
        )
    }
}

/// Which model this run indexes with, and the meta it implies. `None` keeps
/// the index's own when it has one.
fn resolve_model(corpus: &Corpus, opts: &IndexOptions) -> Result<(&'static ModelSpec, IndexMeta)> {
    if let Some(name) = &opts.model {
        let spec = models::resolve(name)?;
        return Ok((spec, IndexMeta::for_model(spec)));
    }
    if let Some(store) = Store::open_read(corpus)? {
        let meta = store.meta()?;
        let spec = models::resolve(&meta.model_repo)?;
        return Ok((spec, IndexMeta::for_model(spec)));
    }
    let spec = models::resolve(models::DEFAULT_ALIAS)?;
    Ok((spec, IndexMeta::for_model(spec)))
}

/// Bring the index in line with the files on disk.
///
/// With `ROGO_TIMING=1`, print one line to stderr with the time spent walking,
/// reading, chunking, embedding and writing.
pub fn update(corpus: &Corpus, opts: &IndexOptions) -> Result<IndexReport> {
    let timing = std::env::var_os("ROGO_TIMING").is_some();
    let t0 = Instant::now();
    // --no-rogoignore means the run ignores .rogoignore files; writing a
    // default one into a corpus that has none would mutate the very tree
    // the flag asked to leave alone, and later runs would read a file the
    // user never authored.
    if !opts.walk.no_rogoignore {
        crate::walk::ensure_rogoignore(corpus)?;
    }
    let (spec, meta) = resolve_model(corpus, opts)?;
    // A different model than the index holds means a full rebuild: its
    // vectors live in a different space and must not be mixed. A rebuild
    // discards the old stats too, so every file is probed afresh.
    let mut known = std::collections::HashMap::new();
    let mut older_schema = false;
    // Enrichment terms outlive a rebuild: they are keyed by chunk text, not
    // by model, and a generator's hours went into them. Every chunk the new
    // index cuts the same way has its terms back as it is written.
    let mut carried_terms = Vec::new();
    // The read connection must be gone before `clean` removes the store:
    // on Windows a file an open handle holds cannot be deleted, and the
    // sharing violation is the whole difference from unix's unlink.
    let rebuild = match Store::open_read(corpus)? {
        Some(store) => {
            let existing = store.meta()?;
            if existing.signature != meta.signature {
                if !opts.quiet {
                    if existing.model_alias == meta.model_alias {
                        // Same alias, new chunker, prompts, pooling or weights file:
                        // naming the model twice read as a change that did
                        // not happen.
                        eprintln!(
                            "index signature changed for {} (chunker, prompts, pooling or weights); \
                             rebuilding",
                            meta.model_alias
                        );
                    } else {
                        eprintln!(
                            "index model changed from {} to {}; rebuilding",
                            existing.model_alias, meta.model_alias
                        );
                    }
                }
                carried_terms = store.stored_terms().context("stored_terms")?;
                true
            } else {
                known = known_stats(&store)?;
                older_schema = store.schema_is_older();
                false
            }
        }
        None => false,
    };
    if rebuild {
        clean(corpus)?;
    }
    // An index of the previous schema is upgraded before the walk, not by
    // the open further down: the upgrade forgets the stat of a file it
    // cannot read back, and the walk must probe that file like any other the
    // index does not vouch for.
    let mut upgraded = false;
    if older_schema {
        let store = Store::open_write(corpus, &meta).context("open_write")?;
        upgraded = store.keyword_index_upgraded();
        known = known_stats(&store)?;
    }

    // Files whose stat the index vouches for are not opened (see
    // `walk_known`); only new or changed files pay the 8 KiB probe.
    let walked = crate::walk::walk_known(corpus, &opts.walk, &known)?;
    let t_walk = t0.elapsed();

    let mut store = Store::open_write(corpus, &meta).context("open_write")?;
    if !carried_terms.is_empty() {
        store
            .restore_terms(&carried_terms)
            .context("restore_terms")?;
    }
    let indexed = store.files().context("files")?;
    let mut report = IndexReport::default();

    let mut to_embed: Vec<(FileRecord, String, Vec<crate::chunk::Chunk>)> = Vec::new();
    let t_read = Instant::now();
    for file in &walked {
        // Same size and mtime as indexed: trust it without reading. The hook
        // that keeps a corpus current runs this after nearly every write, so
        // reading and hashing every file each time would be the whole cost.
        if indexed
            .get(&file.rel)
            .is_some_and(|p| p.size == file.size && p.mtime_ns == file.mtime_ns)
        {
            report.unchanged += 1;
            continue;
        }
        // A file whose head the walk could not open is skipped, not removed:
        // its rows stay (it is in the live set below), one warning names it,
        // and the next run that can read it embeds it again.
        if file.unreadable {
            report.skipped += 1;
            eprintln!(
                "rogo: warning: cannot read {}; keeping its indexed rows",
                corpus.abs(&file.rel).display()
            );
            continue;
        }
        match std::fs::read(corpus.abs(&file.rel)) {
            Ok(bytes) => {
                let hash = blake3::hash(&bytes).to_hex().to_string();
                let rec = FileRecord {
                    rel: file.rel.clone(),
                    hash: hash.clone(),
                    size: file.size,
                    mtime_ns: file.mtime_ns,
                };
                let prior = indexed.get(&file.rel);
                if prior.is_some_and(|p| p.hash == hash) {
                    if prior.is_some_and(|p| p.size == file.size && p.mtime_ns == file.mtime_ns) {
                        report.unchanged += 1;
                    } else {
                        // Same bytes, new stat: remember the stat, keep the vectors.
                        store.note_stat(&rec).context("note_stat")?;
                        report.unchanged += 1;
                    }
                    continue;
                }
                let text = match String::from_utf8(bytes) {
                    Ok(t) => t,
                    Err(_) => {
                        report.skipped += 1;
                        continue;
                    }
                };
                let chunks = crate::chunk::chunk(&file.rel, &text);
                if prior.is_some() {
                    report.updated += 1;
                } else {
                    report.added += 1;
                }
                to_embed.push((rec, text, chunks));
            }
            Err(e) => {
                report.skipped += 1;
                eprintln!(
                    "rogo: warning: cannot read {}: {e}; keeping its indexed rows",
                    corpus.abs(&file.rel).display()
                );
            }
        }
    }
    let t_readwrite = t_read.elapsed();

    let t_embed = Instant::now();
    let mut embedded = 0usize;
    if !to_embed.is_empty() {
        if !opts.quiet {
            eprintln!(
                "embedding {} files with {}...",
                to_embed.len(),
                meta.model_alias
            );
        }
        let mut embedder = LlamaEmbedder::load(spec, Device::Gpu)?;
        for (rec, text, chunks) in &to_embed {
            let texts: Vec<&str> = chunks
                .iter()
                .map(|c| &text[c.byte_start..c.byte_end])
                .collect();
            let vectors = embedder.embed_documents(&texts)?;
            embedded += vectors.len();
            store
                .put_file(rec, text, chunks, &vectors)
                .context("put_file")?;
        }
    }
    let t_embedding = t_embed.elapsed();

    // What the index holds that the walk no longer sees is gone.
    let live: std::collections::HashSet<&RelPath> = walked.iter().map(|f| &f.rel).collect();
    for rel in indexed.keys() {
        if !live.contains(rel) {
            store.remove_file(rel).context("remove_file")?;
            report.removed += 1;
        }
    }

    report.keyword_index_rebuilt = repair_fts_totals(corpus, &mut store)? || upgraded;

    let t_enrich = Instant::now();
    fill_enrichment(corpus, &mut store)?;
    let t_enrichment = t_enrich.elapsed();

    if timing {
        eprintln!(
            "timing: walk {t_walk:?}, read+chunk {t_readwrite:?}, embed {t_embedding:?}, \
             enrich {t_enrichment:?}"
        );
    }
    report.chunks_embedded = embedded;
    Ok(report)
}

/// What the index knows of each file's stat, for `walk_known`.
fn known_stats(store: &Store) -> Result<std::collections::HashMap<RelPath, (u64, i64)>> {
    Ok(store
        .files()
        .context("files")?
        .into_iter()
        .map(|(rel, rec)| (rel, (rec.size, rec.mtime_ns)))
        .collect())
}

/// Bring the keyword columns in line with the stored terms after files were
/// written or removed. A file this cannot read back was already reported by
/// the run that skipped it, so nothing is said here.
fn fill_enrichment(corpus: &Corpus, store: &mut Store) -> Result<EnrichFill> {
    store
        .fill_enrichment(&|rel, hash| indexed_text(corpus, rel, hash))
        .context("fill_enrichment")
}

/// Rebuild the BM25 index from the files when its averages record disagrees
/// with its rows. A rogo built on SQLite before 3.54.1 never took a replaced
/// or removed file out of that record, so the average length BM25 divides by
/// grew with every re-index and long files stopped paying for their length;
/// the record does not heal on its own. Every indexed file must still hold the
/// bytes it was indexed with, or the rebuild waits for a later run with one
/// warning: chunks, vectors and keyword rows must describe the same text.
fn repair_fts_totals(corpus: &Corpus, store: &mut Store) -> Result<bool> {
    if store.fts_totals_ok().context("fts_totals_ok")? {
        return Ok(false);
    }
    let files = store.files().context("files")?;
    let mut texts = std::collections::HashMap::with_capacity(files.len());
    for (rel, rec) in &files {
        let path = corpus.abs(rel);
        let text = std::fs::read(&path)
            .ok()
            .filter(|bytes| blake3::hash(bytes).to_hex().as_str() == rec.hash)
            .and_then(|bytes| String::from_utf8(bytes).ok());
        let Some(text) = text else {
            eprintln!(
                "rogo: warning: the keyword index statistics are off, but {} changed or \
                 cannot be read since it was indexed; rebuilding them on a later run",
                path.display()
            );
            return Ok(false);
        };
        texts.insert(rel.clone(), text);
    }
    store.rebuild_fts(&texts).context("rebuild_fts")?;
    Ok(true)
}

/// Index or re-index one file (`--add`), leaving the rest as it is.
pub fn add_file(corpus: &Corpus, rel: &RelPath, opts: &IndexOptions) -> Result<IndexReport> {
    // A file the walk filters out would be indexed here and then counted
    // "gone" by every later search -- a permanent staleness warning -- until
    // the next `--index` silently removed it again. Refuse it up front, by
    // the same walk rules an index run applies.
    let walked = crate::walk::walk(corpus, &opts.walk)?;
    if !walked.iter().any(|f| f.rel == *rel) {
        bail!(
            "{} is excluded from the index (ignored, hidden or binary); pass the \
             walk flags (--hidden, --no-ignore, --no-rogoignore) to index it",
            corpus.abs(rel).display()
        );
    }
    let (spec, meta) = resolve_model(corpus, opts)?;
    if let Some(store) = Store::open_read(corpus)? {
        let existing = store.meta()?;
        if existing.signature != meta.signature {
            return Err(anyhow!(
                "the index at {} was built with a different embedding signature; \
                 run `rogo --clean` first",
                corpus.index_dir().display()
            ));
        }
    }
    let mut store = Store::open_write(corpus, &meta).context("open_write")?;
    let upgraded = store.keyword_index_upgraded();
    let path = corpus.abs(rel);
    let bytes = std::fs::read(&path).map_err(|e| anyhow!("reading {}: {e}", path.display()))?;
    let text =
        String::from_utf8(bytes).map_err(|_| anyhow!("{} is not UTF-8 text", path.display()))?;
    let hash = blake3::hash(text.as_bytes()).to_hex().to_string();
    let file_meta = std::fs::metadata(&path)?;
    let rec = FileRecord {
        rel: rel.clone(),
        hash,
        size: file_meta.len(),
        mtime_ns: mtime_ns(&file_meta),
    };
    let chunks = crate::chunk::chunk(rel, &text);
    let mut report = IndexReport::default();
    let prior = store.files()?.contains_key(rel);
    let vectors = if chunks.is_empty() {
        Vec::new()
    } else {
        let mut embedder = LlamaEmbedder::load(spec, Device::Gpu)?;
        let texts: Vec<&str> = chunks
            .iter()
            .map(|c| &text[c.byte_start..c.byte_end])
            .collect();
        let vectors = embedder.embed_documents(&texts)?;
        report.chunks_embedded = vectors.len();
        vectors
    };
    store.put_file(&rec, &text, &chunks, &vectors)?;
    if prior {
        report.updated += 1;
    } else {
        report.added += 1;
    }
    report.keyword_index_rebuilt = repair_fts_totals(corpus, &mut store)? || upgraded;
    fill_enrichment(corpus, &mut store)?;
    Ok(report)
}

/// What `--enrich-export` printed.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ExportReport {
    /// Chunk texts printed: the ones without stored terms, each once.
    pub chunks: usize,
    /// Files left out because their text on disk is no longer the text that
    /// was indexed; `--index` first.
    pub files_skipped: usize,
}

/// `--enrich-export`: every chunk text that has no terms stored, as one JSON
/// line with its hash, the path of the first file that holds it and the text.
/// Files go by path and chunks in order, so two runs over the same index
/// print the same lines. Reads the index and the files, writes neither.
pub fn enrich_export(corpus: &Corpus, out: &mut dyn std::io::Write) -> Result<ExportReport> {
    let store = open_indexed(corpus)?;
    // Stored hashes, then printed ones too: a text many chunks share goes
    // out once.
    let mut seen = store.term_hashes().context("term_hashes")?;
    let mut report = ExportReport::default();
    for file in store.chunk_spans().context("chunk_spans")? {
        let Some(text) = indexed_text(corpus, &file.rel, &file.hash) else {
            report.files_skipped += 1;
            continue;
        };
        for (start, end) in file.spans {
            let Some(chunk) = text.get(start..end) else {
                continue;
            };
            let hash = enrich::chunk_hash(chunk);
            if seen.contains(&hash) {
                continue;
            }
            let line = serde_json::json!({
                "hash": hash,
                "path": file.rel.as_str(),
                "text": chunk,
            });
            writeln!(out, "{line}")?;
            seen.insert(hash);
            report.chunks += 1;
        }
    }
    Ok(report)
}

/// The rows of an `--enrich-import` file: one JSON object per line, blank
/// lines skipped. The first bad line fails the whole file by number, before
/// anything is stored.
pub fn read_terms(input: impl std::io::BufRead, name: &str) -> Result<Vec<TermsRow>> {
    let mut rows = Vec::new();
    for (number, line) in input.lines().enumerate() {
        let line = line.with_context(|| format!("reading {name}"))?;
        if line.trim().is_empty() {
            continue;
        }
        rows.push(
            enrich::parse_row(&line).with_context(|| format!("{name}, line {}", number + 1))?,
        );
    }
    Ok(rows)
}

/// `--enrich-import`: store `rows` and fill the keyword columns from them.
/// Terms for a text no chunk has now are stored all the same; they reach a
/// column when such a chunk is indexed.
pub fn enrich_import(corpus: &Corpus, rows: &[TermsRow]) -> Result<EnrichFill> {
    let meta = open_indexed(corpus)?.meta()?;
    let mut store = Store::open_write(corpus, &meta).context("open_write")?;
    store
        .import_terms(rows, &|rel, hash| indexed_text(corpus, rel, hash))
        .context("import_terms")
}

/// `--enrich-clear`: drop every stored term and empty the keyword columns.
pub fn enrich_clear(corpus: &Corpus) -> Result<EnrichFill> {
    let meta = open_indexed(corpus)?.meta()?;
    let mut store = Store::open_write(corpus, &meta).context("open_write")?;
    store
        .clear_terms(&|rel, hash| indexed_text(corpus, rel, hash))
        .context("clear_terms")
}

/// The index a command that needs one reads, or the error that names
/// `--index`.
fn open_indexed(corpus: &Corpus) -> Result<Store> {
    Store::open_read(corpus)?.ok_or_else(|| {
        anyhow!(
            "No rogo index found at {}; run `rogo --index` first",
            corpus.root.display()
        )
    })
}

fn mtime_ns(meta: &std::fs::Metadata) -> i64 {
    meta.modified()
        .ok()
        .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
        .map(|d| d.as_nanos() as i64)
        .unwrap_or(0)
}

/// Files whose size or mtime differ from the index, plus files on disk the
/// index lacks and files it holds that are gone. Cheap by construction: it
/// stats every file but opens only the new and changed ones — a file whose
/// stat matches the index is never read. A search prints a one-line stderr
/// warning when this is non-zero; it never updates the index itself.
pub fn stale_count(corpus: &Corpus, opts: &WalkOptions) -> Result<usize> {
    let Some(store) = Store::open_read(corpus)? else {
        return Ok(0);
    };
    let indexed = store.files().context("files")?;
    let known: std::collections::HashMap<RelPath, (u64, i64)> = indexed
        .iter()
        .map(|(rel, rec)| (rel.clone(), (rec.size, rec.mtime_ns)))
        .collect();
    let walked = crate::walk::walk_known(corpus, opts, &known)?;
    let mut stale = 0usize;
    for file in &walked {
        match indexed.get(&file.rel) {
            None => stale += 1,
            Some(rec) => {
                if rec.size != file.size || rec.mtime_ns != file.mtime_ns {
                    stale += 1;
                }
            }
        }
    }
    let live: std::collections::HashSet<&RelPath> = walked.iter().map(|f| &f.rel).collect();
    stale += indexed.keys().filter(|rel| !live.contains(*rel)).count();
    Ok(stale)
}

/// Remove the index (`--clean`): the whole `.rogo` directory, nothing else.
/// A `.ckq` left by ckq 2.0 and a legacy `.ck` are deliberately not touched
/// — moving them is the user's `mv`, not ours — so the caller can say they
/// stayed. Returns the leftover legacy directories, in tree order.
pub fn clean(corpus: &Corpus) -> Result<Vec<PathBuf>> {
    let dir = corpus.index_dir();
    if dir.exists() {
        std::fs::remove_dir_all(&dir)?;
    }
    Ok([RENAMED_INDEX_DIR, LEGACY_INDEX_DIR]
        .iter()
        .map(|name| corpus.root.join(name))
        .filter(|dir| dir.exists())
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::corpus::{Corpus, RelPath};
    use crate::store::{FileRecord, IndexMeta, Store};

    fn spec() -> &'static ModelSpec {
        models::resolve(models::DEFAULT_ALIAS).unwrap()
    }

    /// A file that turns unreadable between runs is skipped, not deleted:
    /// its rows survive so a transient permission error does not cost a
    /// re-embed of the whole file. Unix only: the error is modelled with
    /// chmod, and root ignores permissions.
    #[cfg(unix)]
    #[test]
    fn an_unreadable_file_keeps_its_rows_and_counts_skipped() {
        use std::os::unix::fs::PermissionsExt;
        let dir = tempfile::TempDir::new().unwrap();
        let corpus = Corpus::for_index(dir.path()).unwrap();
        std::fs::write(dir.path().join("gone.md"), "needle\n").unwrap();
        std::fs::write(dir.path().join("keep.md"), "safe\n").unwrap();
        let rec = FileRecord {
            rel: RelPath::new(std::path::Path::new("gone.md")).unwrap(),
            hash: "h".to_string(),
            size: 7,
            mtime_ns: 1,
        };
        let chunk = crate::chunk::Chunk {
            byte_start: 0,
            byte_end: 6,
            line_start: 1,
            line_end: 1,
        };
        let mut store = Store::open_write(&corpus, &IndexMeta::for_model(spec())).unwrap();
        store.put_file(&rec, "needle", &[chunk], &[]).unwrap();
        drop(store);

        let locked = dir.path().join("gone.md");
        std::fs::set_permissions(&locked, std::fs::Permissions::from_mode(0o000)).unwrap();
        let report = update(&corpus, &IndexOptions::default()).unwrap();
        std::fs::set_permissions(&locked, std::fs::Permissions::from_mode(0o644)).unwrap();

        assert_eq!(report.removed, 0, "{report:?}");
        assert_eq!(report.skipped, 1, "{report:?}");
        let store = Store::open_read(&corpus).unwrap().unwrap();
        assert!(
            store
                .files()
                .unwrap()
                .contains_key(&RelPath::new(std::path::Path::new("gone.md")).unwrap())
        );
    }

    /// A file whose size and mtime match the index is never opened: its
    /// content here is binary, which a probe would see and drop, yet the
    /// stat is what the index vouches for — so staleness stays 0 and
    /// `--index` counts the file unchanged without reading it.
    #[test]
    fn stale_count_and_update_never_open_a_stat_matching_file() {
        let dir = tempfile::TempDir::new().unwrap();
        let corpus = Corpus::for_index(dir.path()).unwrap();
        let mut bytes = vec![b'x'; 100];
        bytes[50] = 0; // a NUL: any 8 KiB probe would call this binary
        let path = dir.path().join("fake.md");
        std::fs::write(&path, &bytes).unwrap();
        let when = std::time::SystemTime::now() - std::time::Duration::from_secs(3600);
        // write-capable handle: a read-only one cannot set timestamps on
        // Windows (Access denied), and unix does not care either way.
        std::fs::OpenOptions::new()
            .write(true)
            .open(&path)
            .unwrap()
            .set_modified(when)
            .unwrap();
        let mtime_ns = when
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos() as i64;
        let rec = FileRecord {
            rel: RelPath::new(std::path::Path::new("fake.md")).unwrap(),
            hash: "h".to_string(),
            size: bytes.len() as u64,
            mtime_ns,
        };
        let mut store = Store::open_write(&corpus, &IndexMeta::for_model(spec())).unwrap();
        store.put_file(&rec, "indexed text", &[], &[]).unwrap();
        drop(store);

        assert_eq!(
            stale_count(&corpus, &WalkOptions::default()).unwrap(),
            0,
            "a matching stat must not be probed"
        );
        let report = update(&corpus, &IndexOptions::default()).unwrap();
        assert_eq!(report.unchanged, 1, "{report:?}");
        assert_eq!(report.removed, 0, "{report:?}");

        // Touch the file and the mismatch shows up again.
        std::fs::OpenOptions::new()
            .write(true)
            .open(&path)
            .unwrap()
            .set_modified(std::time::SystemTime::now())
            .unwrap();
        assert_eq!(
            stale_count(&corpus, &WalkOptions::default()).unwrap(),
            1,
            "a changed stat must be seen"
        );
    }

    // ---- Enrichment terms ---------------------------------------------------

    /// Index `files` the way `update` would, minus the model: real files, the
    /// real chunker, real stats and hashes, no vectors. `update` then finds
    /// every file unchanged and embeds nothing.
    fn index_without_model(dir: &std::path::Path, files: &[(String, String)]) -> Corpus {
        let corpus = Corpus::for_index(dir).unwrap();
        let mut store = Store::open_write(&corpus, &IndexMeta::for_model(spec())).unwrap();
        for (rel, text) in files {
            let path = dir.join(rel);
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            std::fs::write(&path, text).unwrap();
            let stat = std::fs::metadata(&path).unwrap();
            let rel = RelPath::new(std::path::Path::new(rel)).unwrap();
            let rec = FileRecord {
                rel: rel.clone(),
                hash: blake3::hash(text.as_bytes()).to_hex().to_string(),
                size: stat.len(),
                mtime_ns: mtime_ns(&stat),
            };
            store
                .put_file(&rec, text, &crate::chunk::chunk(&rel, text), &[])
                .unwrap();
        }
        corpus
    }

    fn file(rel: &str, text: &str) -> (String, String) {
        (rel.to_string(), text.to_string())
    }

    fn fillers(n: usize) -> Vec<(String, String)> {
        (0..n)
            .map(|i| {
                file(
                    &format!("filler{i:02}.md"),
                    &format!("lorem ipsum dolor {i}\n"),
                )
            })
            .collect()
    }

    fn exported(corpus: &Corpus) -> (Vec<serde_json::Value>, ExportReport) {
        let mut out = Vec::new();
        let report = enrich_export(corpus, &mut out).unwrap();
        let lines = String::from_utf8(out)
            .unwrap()
            .lines()
            .map(|l| serde_json::from_str(l).unwrap())
            .collect();
        (lines, report)
    }

    fn row(chunk_text: &str, terms: &[&str]) -> TermsRow {
        TermsRow {
            hash: enrich::chunk_hash(chunk_text),
            terms: terms.iter().map(|t| t.to_string()).collect(),
        }
    }

    fn lex(corpus: &Corpus, term: &str) -> Vec<String> {
        let store = Store::open_read(corpus).unwrap().unwrap();
        store
            .bm25(&format!("\"{term}\""), &crate::corpus::Scope::All, 100)
            .unwrap()
            .into_iter()
            .map(|(rel, _)| rel.as_str().to_string())
            .collect()
    }

    #[test]
    fn export_lists_each_chunk_text_without_terms_once() {
        let dir = tempfile::TempDir::new().unwrap();
        let mut files = vec![
            file("b/twin.md", "La ISS pasa a las nueve\n"),
            file("a/first.md", "La ISS pasa a las nueve\n"),
            file(
                "c.md",
                "# One\n\nthe harbour called\n\n# Two\n\ntide tables printed\n",
            ),
        ];
        // Enough files that two of them may keep the same term.
        files.extend(fillers(40));
        let corpus = index_without_model(dir.path(), &files);

        let (lines, report) = exported(&corpus);
        assert_eq!(report.files_skipped, 0);
        assert_eq!(report.chunks, lines.len());
        // The two files with the same text share a line, under the path that
        // sorts first; files go by path.
        let twin: Vec<&serde_json::Value> = lines
            .iter()
            .filter(|l| l["text"] == "La ISS pasa a las nueve")
            .collect();
        assert_eq!(twin.len(), 1, "{lines:?}");
        assert_eq!(twin[0]["path"], "a/first.md");
        assert_eq!(lines[0]["path"], "a/first.md");
        for line in &lines {
            let text = line["text"].as_str().unwrap();
            assert_eq!(line["hash"], enrich::chunk_hash(text), "{line}");
            assert!(!text.is_empty());
        }
        let of_c = lines.iter().filter(|l| l["path"] == "c.md").count();
        assert_eq!(of_c, exported_chunks_of(&corpus, "c.md"));

        // With terms for the shared text stored, it is not exported again;
        // an empty answer counts as an answer.
        let c_text = lines
            .iter()
            .find(|l| l["path"] == "c.md")
            .and_then(|l| l["text"].as_str())
            .unwrap()
            .to_string();
        enrich_import(
            &corpus,
            &[
                row("La ISS pasa a las nueve", &["spacecraft"]),
                row(&c_text, &[]),
            ],
        )
        .unwrap();
        let (after, _) = exported(&corpus);
        assert_eq!(after.len(), lines.len() - 2, "{after:?}");
        assert!(after.iter().all(|l| l["path"] != "a/first.md"));
        // Both files with that text carry the term.
        let mut carrying = lex(&corpus, "spacecraft");
        carrying.sort();
        assert_eq!(carrying, ["a/first.md", "b/twin.md"]);
    }

    fn exported_chunks_of(corpus: &Corpus, rel: &str) -> usize {
        let store = Store::open_read(corpus).unwrap().unwrap();
        store
            .chunks_of(&RelPath::new(std::path::Path::new(rel)).unwrap())
            .unwrap()
            .len()
    }

    #[test]
    fn a_file_edited_since_it_was_indexed_is_left_out_and_reported() {
        let dir = tempfile::TempDir::new().unwrap();
        let mut files = vec![
            file("a.md", "La ISS pasa a las nueve\n"),
            file("b.md", "the harbour called\n"),
        ];
        files.extend(fillers(20));
        let corpus = index_without_model(dir.path(), &files);
        std::fs::write(dir.path().join("a.md"), "something else entirely\n").unwrap();

        // The index knows a.md's chunks by byte spans of the old text: what
        // is on disk now is not what a generator should write terms for.
        let (lines, report) = exported(&corpus);
        assert_eq!(report.files_skipped, 1);
        assert!(lines.iter().all(|l| l["path"] != "a.md"), "{lines:?}");
        assert!(lines.iter().any(|l| l["path"] == "b.md"));

        let fill = enrich_import(
            &corpus,
            &[
                row("La ISS pasa a las nueve", &["spacecraft"]),
                row("the harbour called", &["quayside"]),
            ],
        )
        .unwrap();
        assert_eq!(fill.files_deferred, 1, "{fill:?}");
        assert_eq!(lex(&corpus, "quayside"), ["b.md"]);
        assert!(lex(&corpus, "spacecraft").is_empty());
    }

    #[test]
    fn an_index_run_refills_the_columns_when_the_corpus_shrinks() {
        let dir = tempfile::TempDir::new().unwrap();
        let mut files: Vec<(String, String)> = (0..3)
            .map(|i| file(&format!("s{i}.md"), &format!("subject number {i}\n")))
            .collect();
        files.extend(fillers(57));
        let corpus = index_without_model(dir.path(), &files);
        let rows: Vec<TermsRow> = (0..3)
            .map(|i| row(&format!("subject number {i}"), &["shared", "rare"]))
            .collect();
        // 60 files: three may keep a term.
        enrich_import(&corpus, &rows).unwrap();
        assert_eq!(lex(&corpus, "shared").len(), 3);

        // 20 files go. Nobody touched the three, and `shared` is now kept by
        // more than one file in twenty, so the run that removes the 20 must
        // also take it out of the three columns.
        for i in 0..20 {
            std::fs::remove_file(dir.path().join(format!("filler{i:02}.md"))).unwrap();
        }
        let report = update(&corpus, &IndexOptions::default()).unwrap();
        assert_eq!(report.removed, 20, "{report:?}");
        assert_eq!(report.chunks_embedded, 0, "{report:?}");
        assert!(lex(&corpus, "shared").is_empty());
        // The terms themselves are still stored, for the day the corpus grows.
        let store = Store::open_read(&corpus).unwrap().unwrap();
        assert_eq!(store.enrichment_counts().unwrap().0, 3);
    }

    #[test]
    fn clearing_the_terms_empties_every_column() {
        let dir = tempfile::TempDir::new().unwrap();
        let mut files = vec![file("a.md", "La ISS pasa a las nueve\n")];
        files.extend(fillers(20));
        let corpus = index_without_model(dir.path(), &files);
        enrich_import(&corpus, &[row("La ISS pasa a las nueve", &["spacecraft"])]).unwrap();
        assert_eq!(lex(&corpus, "spacecraft"), ["a.md"]);
        let fill = enrich_clear(&corpus).unwrap();
        assert_eq!(fill.rows_rewritten, 1, "{fill:?}");
        assert!(lex(&corpus, "spacecraft").is_empty());
        assert_eq!(lex(&corpus, "pasa"), ["a.md"]);
        // Everything is exported again.
        assert_eq!(exported(&corpus).0.len(), 21);
    }

    #[test]
    fn the_enrichment_commands_need_an_index() {
        let dir = tempfile::TempDir::new().unwrap();
        let corpus = Corpus::for_index(dir.path()).unwrap();
        for err in [
            enrich_export(&corpus, &mut Vec::new()).unwrap_err(),
            enrich_import(&corpus, &[]).unwrap_err(),
            enrich_clear(&corpus).unwrap_err(),
        ] {
            assert!(err.to_string().contains("rogo --index"), "{err:#}");
        }
        assert!(!corpus.index_dir().exists(), "no index may appear");
    }

    #[test]
    fn a_bad_import_line_fails_by_number_before_anything_is_stored() {
        let input = "{\"hash\":\"00112233445566778899aabbccddeeff\",\"terms\":[\"a\"]}\n\n\
                     {\"hash\":\"nope\",\"terms\":[]}\n";
        let err = read_terms(input.as_bytes(), "terms.jsonl").unwrap_err();
        let message = format!("{err:#}");
        assert!(message.contains("terms.jsonl, line 3"), "{message}");
        assert!(message.contains("32 hex"), "{message}");
        // Blank lines are skipped, not counted as rows.
        let ok = read_terms(input.lines().next().unwrap().as_bytes(), "x").unwrap();
        assert_eq!(ok.len(), 1);
    }

    /// A rebuild (another model, a new chunker) removes the index file. The
    /// terms in it are keyed by chunk text and took a generator a long time,
    /// so they are carried into the new index.
    #[test]
    fn a_rebuild_carries_the_stored_terms_over() {
        let dir = tempfile::TempDir::new().unwrap();
        let corpus = index_without_model(dir.path(), &[]);
        enrich_import(&corpus, &[row("a chunk indexed some day", &["spacecraft"])]).unwrap();
        // What an index built with other weights or settings looks like.
        let conn = rusqlite::Connection::open(corpus.index_dir().join("index.db")).unwrap();
        conn.execute(
            "UPDATE meta SET value = 'another-signature' WHERE key = 'signature'",
            [],
        )
        .unwrap();
        drop(conn);

        let quiet = IndexOptions {
            quiet: true,
            ..IndexOptions::default()
        };
        update(&corpus, &quiet).unwrap();
        let store = Store::open_read(&corpus).unwrap().unwrap();
        assert_eq!(
            store.meta().unwrap().signature,
            IndexMeta::for_model(spec()).signature,
            "the index was rebuilt"
        );
        assert!(
            store
                .term_hashes()
                .unwrap()
                .contains(&enrich::chunk_hash("a chunk indexed some day"))
        );
    }

    /// An index of the previous schema is upgraded by the first `--index`:
    /// the summary says the keyword index was rebuilt, no file is embedded
    /// again, and the next run has nothing left to do.
    /// Turn a fresh index into what the previous schema left on disk.
    fn make_previous_schema(corpus: &Corpus, files: &[(String, String)]) {
        let conn = rusqlite::Connection::open(corpus.index_dir().join("index.db")).unwrap();
        conn.execute_batch(
            "DROP TABLE fts; DROP TABLE enrich_terms; DROP TABLE enrich_files;
             CREATE VIRTUAL TABLE fts USING fts5(path, content, content = '',
                 contentless_delete = 1, tokenize = 'unicode61 remove_diacritics 0');
             UPDATE meta SET value = '1' WHERE key = 'schema_version';",
        )
        .unwrap();
        for (rel, text) in files {
            conn.execute(
                "INSERT INTO fts (rowid, path, content) \
                 VALUES ((SELECT id FROM files WHERE path = ?1), ?1, ?2)",
                rusqlite::params![rel, text],
            )
            .unwrap();
        }
    }

    #[test]
    fn an_index_run_upgrades_an_index_of_the_previous_schema() {
        let dir = tempfile::TempDir::new().unwrap();
        let files = [
            file("a.md", "the river otter\n"),
            file("b.md", "the mill\n"),
        ];
        let corpus = index_without_model(dir.path(), &files);
        make_previous_schema(&corpus, &files);

        let report = update(&corpus, &IndexOptions::default()).unwrap();
        assert!(report.keyword_index_rebuilt, "{report:?}");
        assert_eq!(report.unchanged, 2, "{report:?}");
        assert_eq!(report.chunks_embedded, 0, "{report:?}");
        assert!(report.summary().ends_with("keyword index rebuilt"));
        assert_eq!(lex(&corpus, "otter"), ["a.md"]);
        let again = update(&corpus, &IndexOptions::default()).unwrap();
        assert!(!again.keyword_index_rebuilt, "{again:?}");
    }

    #[test]
    fn terms_imported_into_an_index_of_the_previous_schema_keep_every_file() {
        let dir = tempfile::TempDir::new().unwrap();
        let mut files = vec![
            file("a.md", "the river otter\n"),
            file("b.md", "the mill\n"),
        ];
        files.extend(fillers(40));
        let corpus = index_without_model(dir.path(), &files);
        make_previous_schema(&corpus, &files);
        // Edited after it was indexed, and no index run since.
        std::fs::write(dir.path().join("b.md"), "the mill burned down\n").unwrap();

        // The import is the first command to write this index, so it is the
        // one that upgrades it. The edited file has no keyword row until an
        // index run, and it must still be in the index for that run and for
        // the semantic method.
        let fill = enrich_import(&corpus, &[row("the river otter", &["lutra"])]).unwrap();
        assert_eq!(fill.files_with_terms, 1, "{fill:?}");
        assert_eq!(lex(&corpus, "lutra"), ["a.md"]);
        assert!(lex(&corpus, "mill").is_empty());
        let store = Store::open_read(&corpus).unwrap().unwrap();
        assert_eq!(store.files().unwrap().len(), files.len());
        assert_eq!(store.stats().unwrap().chunks, files.len());
    }
}
