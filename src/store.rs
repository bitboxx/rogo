//! The index: one SQLite file, `.rogo/index.db`, in WAL mode.
//!
//! It replaces the old manifest, per-file sidecars, `vectors.cache` and tantivy
//! directory. Each file is written in one transaction, so a crash or a second
//! process can never see half a file, there are no orphans to clean and no
//! cache to invalidate. Readers never block the writer and the writer never
//! blocks readers; two writers queue on SQLite's own lock (`busy_timeout`).
//!
//! Search opens the store read-only. Only `--index`, `--add`, `--clean` and
//! the `--enrich-import` and `--enrich-clear` commands write it.

use crate::chunk::Chunk;
use crate::corpus::{Corpus, RelPath, Scope};
use crate::enrich;
use anyhow::{Context, Result, anyhow, bail};
use rusqlite::{Connection, OpenFlags, OptionalExtension, TransactionBehavior, params};
use std::collections::{HashMap, HashSet};

pub const DB_FILE: &str = "index.db";
/// 2 added the `enrich` keyword column and the two `enrich_*` tables.
pub const SCHEMA_VERSION: i64 = 2;
/// The oldest schema a search still reads, and the one `open_write` upgrades
/// in place: its keyword table lacks the third column, which changes nothing
/// about how the two it has are ranked.
const OLDEST_READABLE_SCHEMA: i64 = 1;

/// What a match in the enrichment column counts for, next to 1.0 for the text
/// and 0.5 for the path. Low on purpose: the terms are a generator's guess at
/// what a searcher types, so they may lift a file that has no better claim
/// and must not outvote the words a file really holds.
pub const ENRICH_WEIGHT: f64 = 0.1;

const FTS_TABLE: &str = "CREATE VIRTUAL TABLE IF NOT EXISTS fts USING fts5(
    path, content, enrich, content = '', contentless_delete = 1,
    tokenize = 'unicode61 remove_diacritics 0'
);";

/// The schema. `fts` is contentless: it holds the BM25 index but not the text,
/// which stays in the files. Its rowid is `files.id`. Columns are `path`,
/// `content` and `enrich`, and ranking is `bm25(fts, 0.5, 1.0, 0.1)`: the path
/// counts half, as in the old engine, and the enrichment terms a tenth (see
/// [`ENRICH_WEIGHT`]). The tokenizer keeps diacritics, as tantivy's default
/// did, so `cafe` does not match `café` and whole words still do not match
/// compounds.
///
/// `enrich_terms` is a cache keyed by `enrich::chunk_hash`: what a generator
/// wrote for a chunk text, whether or not a chunk with that text exists now.
/// `enrich_files` is per file what its chunks' terms come to: `kept` before
/// the corpus-wide rule, `col` as the keyword column holds it. A contentless
/// table cannot be asked what a column holds, so `col` is the only record of
/// it, and both are written in the transaction that writes the keyword row.
const SCHEMA_TABLES: &str = "
PRAGMA journal_mode = WAL;
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS files (
    id INTEGER PRIMARY KEY,
    path TEXT NOT NULL UNIQUE,
    hash TEXT NOT NULL,
    size INTEGER NOT NULL,
    mtime_ns INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS chunks (
    id INTEGER PRIMARY KEY,
    file_id INTEGER NOT NULL REFERENCES files(id) ON DELETE CASCADE,
    ord INTEGER NOT NULL,
    byte_start INTEGER NOT NULL,
    byte_end INTEGER NOT NULL,
    line_start INTEGER NOT NULL,
    line_end INTEGER NOT NULL,
    vec BLOB
);
CREATE INDEX IF NOT EXISTS chunks_file ON chunks(file_id);
CREATE TABLE IF NOT EXISTS enrich_terms (
    hash TEXT PRIMARY KEY,
    terms TEXT NOT NULL
) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS enrich_files (
    file_id INTEGER PRIMARY KEY REFERENCES files(id) ON DELETE CASCADE,
    kept TEXT NOT NULL,
    col TEXT NOT NULL
);
";

/// Everything `open_write` creates. An index of an older schema keeps the
/// keyword table it has (`IF NOT EXISTS`) until `upgrade_keyword_index`.
fn schema() -> String {
    format!("{SCHEMA_TABLES}{FTS_TABLE}")
}

/// What the index was built with. Stored in `meta`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IndexMeta {
    pub schema_version: i64,
    /// Model alias and repo, from `models::ModelSpec`.
    pub model_alias: String,
    pub model_repo: String,
    pub dims: usize,
    /// `models::signature`; vectors with another signature are not comparable.
    pub signature: String,
}

impl IndexMeta {
    pub fn for_model(spec: &crate::models::ModelSpec) -> Self {
        Self {
            schema_version: SCHEMA_VERSION,
            model_alias: spec.alias.to_string(),
            model_repo: spec.repo.to_string(),
            dims: spec.dims,
            signature: crate::models::signature(spec),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FileRecord {
    pub rel: RelPath,
    /// blake3 of the bytes, hex.
    pub hash: String,
    pub size: u64,
    pub mtime_ns: i64,
}

/// A chunk located in the corpus.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChunkRef {
    pub rel: RelPath,
    pub chunk: Chunk,
}

/// Every chunk vector in a scope, as one contiguous row-major matrix.
#[derive(Debug, Clone)]
pub struct VectorSet {
    pub dims: usize,
    /// `chunks.len() * dims` values, unit rows.
    pub data: Vec<f32>,
    pub chunks: Vec<ChunkRef>,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct IndexStats {
    pub files: usize,
    pub chunks: usize,
    pub embedded_chunks: usize,
    /// Sum of the indexed files' sizes.
    pub source_bytes: u64,
    pub db_bytes: u64,
}

/// What filling the enrichment columns did (see [`Store::fill_enrichment`]).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct EnrichFill {
    /// Files whose keyword column holds at least one term afterwards.
    pub files_with_terms: usize,
    /// Keyword rows written again because their column changed.
    pub rows_rewritten: usize,
    /// Files left as they were because their text on disk is no longer the
    /// text that was indexed. The next `--index` writes them anyway.
    pub files_deferred: usize,
}

/// The indexed text of a file, read back from disk: `None` when the file is
/// gone, unreadable, not UTF-8 or no longer the bytes `hash` names. The
/// keyword table holds no text, so every rewrite of a row goes through here,
/// and a row is only ever rewritten with the text its chunks were cut from.
pub fn indexed_text(corpus: &Corpus, rel: &RelPath, hash: &str) -> Option<String> {
    std::fs::read(corpus.abs(rel))
        .ok()
        .filter(|bytes| blake3::hash(bytes).to_hex().as_str() == hash)
        .and_then(|bytes| String::from_utf8(bytes).ok())
}

#[derive(Debug)]
pub struct Store {
    conn: Connection,
    /// The schema version the file carried when it was opened. A read-only
    /// store of an older schema has no enrichment tables to ask.
    schema_version: i64,
    /// `open_write` found an older schema and rebuilt the keyword table.
    upgraded: bool,
}

impl Store {
    /// Open an existing index read-only. `None` when the corpus has none —
    /// including when a `index.db` exists but carries no schema yet, which is
    /// what another process's first, still-running `--index` looks like.
    pub fn open_read(corpus: &Corpus) -> Result<Option<Store>> {
        let path = corpus.index_dir().join(DB_FILE);
        if !path.is_file() {
            return Ok(None);
        }
        let conn = Connection::open_with_flags(
            path,
            OpenFlags::SQLITE_OPEN_READ_ONLY | OpenFlags::SQLITE_OPEN_NO_MUTEX,
        )?;
        // Before the first index switches the file to WAL, a reader can meet
        // the writer's exclusive journal lock; wait it out instead of failing.
        conn.busy_timeout(std::time::Duration::from_secs(30))?;
        // A scope's LIKE must compare case-sensitively, like `=` and
        // `RelPath::starts_with` do: `notes` must not match `Notes/x.md`.
        conn.pragma_update(None, "case_sensitive_like", true)?;
        // Schema without meta rows is another process's first `--index`
        // still in flight: to every reader that is no index yet. The table
        // check runs first because querying an absent table is an error.
        let table: i64 = conn
            .query_row(
                "SELECT count(*) FROM sqlite_master WHERE type = 'table' AND name = 'meta'",
                [],
                |r| r.get(0),
            )
            .context("ready check")?;
        if table == 0 {
            return Ok(None);
        }
        let rows: i64 = conn
            .query_row("SELECT count(*) FROM meta", [], |r| r.get(0))
            .context("ready check")?;
        if rows == 0 {
            return Ok(None);
        }
        let schema_version = check_schema(&conn, corpus)?.unwrap_or(SCHEMA_VERSION);
        Ok(Some(Store {
            conn,
            schema_version,
            upgraded: false,
        }))
    }

    /// Open for writing, creating the file and schema when absent. A new index
    /// takes `meta`; an existing one must already carry the same signature,
    /// otherwise this fails with a message that names `--clean`. An index of
    /// the previous schema gets its keyword table rebuilt here, once, from the
    /// files (see `upgrade_keyword_index`); chunks and vectors stay.
    pub fn open_write(corpus: &Corpus, meta: &IndexMeta) -> Result<Store> {
        std::fs::create_dir_all(corpus.index_dir())?;
        let path = corpus.index_dir().join(DB_FILE);
        let mut conn = Connection::open(&path)?;
        conn.busy_timeout(std::time::Duration::from_secs(30))?;
        conn.pragma_update(None, "case_sensitive_like", true)?;
        // A journal-mode change wants the file to itself and does not honour
        // busy_timeout, so a second `--index` racing the first one's schema
        // creation sees BUSY from the batch. The batch is idempotent; retry
        // it until the other writer is done. Whether an index was there
        // before is read afterwards, for the same reason.
        schema_with_retry(&conn)?;
        let older = check_schema(&conn, corpus)?.is_some_and(|v| v < SCHEMA_VERSION);
        let stored: Option<String> = conn
            .query_row("SELECT value FROM meta WHERE key = 'signature'", [], |r| {
                r.get(0)
            })
            .ok();
        if let Some(old) = stored.as_ref()
            && *old != meta.signature
        {
            bail!(
                "the index at {} was built with a different embedding signature \
                 ({old} != {}); run `rogo --clean` and index again",
                corpus.index_dir().display(),
                meta.signature
            );
        }
        let upgraded = older
            && upgrade_keyword_index(&mut conn, corpus).context("upgrading the keyword index")?;
        let store = Store {
            conn,
            schema_version: SCHEMA_VERSION,
            upgraded,
        };
        if stored.is_none() {
            // A new index is this build's schema, whatever version the
            // caller's meta was read from.
            let schema_version = SCHEMA_VERSION;
            let IndexMeta {
                schema_version: _,
                model_alias,
                model_repo,
                dims,
                signature,
            } = meta;
            // One statement, so a concurrent reader never meets a half-written
            // meta and mistakes it for an index built by another model.
            // OR IGNORE, because two first `--index` runs can both see an
            // empty meta and both insert; a plain INSERT failed the loser
            // with a raw UNIQUE error after it had already walked the corpus.
            // SQLite serialises the writers, so whichever row lost the race
            // reads back committed after the no-op — and if it is not the
            // signature this run assumed, that is the refusal below.
            store.conn.execute(
                "INSERT OR IGNORE INTO meta (key, value) VALUES \
                 ('schema_version', ?1), ('model_alias', ?2), ('model_repo', ?3), \
                 ('dims', ?4), ('signature', ?5)",
                params![
                    schema_version.to_string(),
                    model_alias.clone(),
                    model_repo.clone(),
                    dims.to_string(),
                    signature.clone()
                ],
            )?;
            let raced: String = store.conn.query_row(
                "SELECT value FROM meta WHERE key = 'signature'",
                [],
                |r| r.get(0),
            )?;
            if raced != *signature {
                bail!(
                    "the index at {} was built with a different embedding signature \
                     ({raced} != {signature}); run `rogo --clean` and index again",
                    corpus.index_dir().display()
                );
            }
        }
        Ok(store)
    }

    /// Whether opening this store rebuilt its keyword table from an older
    /// schema.
    pub fn keyword_index_upgraded(&self) -> bool {
        self.upgraded
    }

    /// Whether the file carries an older schema than this build writes. Only
    /// a read-only store can say yes: `open_write` upgrades.
    pub fn schema_is_older(&self) -> bool {
        self.schema_version < SCHEMA_VERSION
    }

    pub fn meta(&self) -> Result<IndexMeta> {
        let get = |key: &str| -> Result<String> {
            Ok(self
                .conn
                .query_row("SELECT value FROM meta WHERE key = ?1", params![key], |r| {
                    r.get(0)
                })?)
        };
        Ok(IndexMeta {
            schema_version: get("schema_version")?.parse()?,
            model_alias: get("model_alias")?,
            model_repo: get("model_repo")?,
            dims: get("dims")?.parse()?,
            signature: get("signature")?,
        })
    }

    pub fn files(&self) -> Result<HashMap<RelPath, FileRecord>> {
        let mut stmt = self
            .conn
            .prepare("SELECT path, hash, size, mtime_ns FROM files")?;
        let rows = stmt.query_map([], |r| {
            Ok((
                r.get::<_, String>(0)?,
                r.get::<_, String>(1)?,
                r.get::<_, i64>(2)?,
                r.get::<_, i64>(3)?,
            ))
        })?;
        let mut out = HashMap::new();
        for row in rows {
            let (path, hash, size, mtime_ns) = row?;
            let rel = RelPath::new(std::path::Path::new(&path))?;
            out.insert(
                rel.clone(),
                FileRecord {
                    rel,
                    hash,
                    size: size as u64,
                    mtime_ns,
                },
            );
        }
        Ok(out)
    }

    /// Replace everything stored for one file, in one transaction: its row, its
    /// chunks with their vectors (stored as little-endian f16), and its BM25
    /// entry over (path, text). `vectors` is empty or one per chunk.
    pub fn put_file(
        &mut self,
        file: &FileRecord,
        text: &str,
        chunks: &[Chunk],
        vectors: &[Vec<f32>],
    ) -> Result<()> {
        // IMMEDIATE takes the write lock at BEGIN, so a second writer waits
        // on busy_timeout instead of hitting the upgrade deadlock that
        // SQLITE_BUSY reports immediately, without calling the busy handler.
        let tx = self
            .conn
            .transaction_with_behavior(TransactionBehavior::Immediate)?;
        tx.execute(
            "DELETE FROM fts WHERE rowid = (SELECT id FROM files WHERE path = ?1)",
            params![file.rel.as_str()],
        )?;
        tx.execute(
            "DELETE FROM files WHERE path = ?1",
            params![file.rel.as_str()],
        )?;
        tx.execute(
            "INSERT INTO files (path, hash, size, mtime_ns) VALUES (?1, ?2, ?3, ?4)",
            params![
                file.rel.as_str(),
                file.hash,
                file.size as i64,
                file.mtime_ns
            ],
        )?;
        let id: i64 = tx.query_row(
            "SELECT id FROM files WHERE path = ?1",
            params![file.rel.as_str()],
            |r| r.get(0),
        )?;
        for (ord, chunk) in chunks.iter().enumerate() {
            let vec: Option<Vec<u8>> = vectors.get(ord).map(|v| encode_vector(v));
            tx.execute(
                "INSERT INTO chunks (file_id, ord, byte_start, byte_end, line_start, line_end, vec) \
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)",
                params![
                    id,
                    ord as i64,
                    chunk.byte_start as i64,
                    chunk.byte_end as i64,
                    chunk.line_start as i64,
                    chunk.line_end as i64,
                    vec
                ],
            )?;
        }
        // The file's own terms go in with it; the corpus-wide rule waits for
        // `fill_enrichment`, which the caller runs when it is done writing.
        let spans: Vec<(usize, usize)> =
            chunks.iter().map(|c| (c.byte_start, c.byte_end)).collect();
        let kept = file_enrichment(&tx, text, &spans)?.unwrap_or_default();
        tx.execute(
            "INSERT INTO fts (rowid, path, content, enrich) VALUES (?1, ?2, ?3, ?4)",
            params![id, file.rel.as_str(), text, kept],
        )?;
        if !kept.is_empty() {
            tx.execute(
                "INSERT INTO enrich_files (file_id, kept, col) VALUES (?1, ?2, ?2)",
                params![id, kept],
            )?;
        }
        tx.commit()?;
        Ok(())
    }

    /// Refresh the stat columns of a file whose bytes did not change.
    pub fn note_stat(&mut self, file: &FileRecord) -> Result<()> {
        self.conn.execute(
            "UPDATE files SET hash = ?2, size = ?3, mtime_ns = ?4 WHERE path = ?1",
            params![
                file.rel.as_str(),
                file.hash,
                file.size as i64,
                file.mtime_ns
            ],
        )?;
        Ok(())
    }

    /// Whether the FTS5 averages record, which BM25 takes its row count and
    /// average lengths from, agrees with the rows the table holds. SQLite
    /// before 3.54.1 never subtracted a deleted row from it in a
    /// contentless_delete table, so an index that such a build wrote has
    /// counted every replaced file again on each re-index.
    pub fn fts_totals_ok(&self) -> Result<bool> {
        let block: Option<Vec<u8>> = self
            .conn
            .query_row("SELECT block FROM fts_data WHERE id = 1", [], |r| r.get(0))
            .optional()?;
        let mut rows: u64 = 0;
        // One total per column: path, content, enrich.
        let mut sizes = [0u64; 3];
        let mut stmt = self.conn.prepare("SELECT sz FROM fts_docsize")?;
        let mut cursor = stmt.query([])?;
        while let Some(row) = cursor.next()? {
            let sz: Vec<u8> = row.get(0)?;
            rows += 1;
            for (total, n) in sizes.iter_mut().zip(sqlite_varints(&sz)) {
                *total += n;
            }
        }
        let Some(block) = block else {
            return Ok(rows == 0);
        };
        let record = sqlite_varints(&block);
        Ok(record.len() >= 4 && record[0] == rows && record[1..4] == sizes)
    }

    /// Rebuild the BM25 index from `texts`, one per indexed file, in one
    /// transaction: chunks, vectors and each file's enrichment column stay.
    /// Fails, changing nothing, when a file has no text.
    pub fn rebuild_fts(&mut self, texts: &HashMap<RelPath, String>) -> Result<()> {
        let tx = self
            .conn
            .transaction_with_behavior(TransactionBehavior::Immediate)?;
        let files: Vec<(i64, String)> = tx
            .prepare("SELECT id, path FROM files")?
            .query_map([], |r| Ok((r.get(0)?, r.get(1)?)))?
            .collect::<rusqlite::Result<_>>()?;
        let mut rows = Vec::with_capacity(files.len());
        for (id, path) in &files {
            let rel = RelPath::new(std::path::Path::new(path))?;
            let text = texts
                .get(&rel)
                .ok_or_else(|| anyhow!("no text to rebuild the keyword index with for {path}"))?;
            rows.push((id, path, text));
        }
        tx.execute("INSERT INTO fts (fts) VALUES ('delete-all')", [])?;
        {
            let mut insert = tx.prepare(
                "INSERT INTO fts (rowid, path, content, enrich) VALUES (?1, ?2, ?3, \
                 coalesce((SELECT col FROM enrich_files WHERE file_id = ?1), ''))",
            )?;
            for (id, path, text) in rows {
                insert.execute(params![id, path, text])?;
            }
        }
        tx.commit()?;
        Ok(())
    }

    /// Drop a file and everything stored for it, in one transaction.
    pub fn remove_file(&mut self, rel: &RelPath) -> Result<()> {
        let tx = self
            .conn
            .transaction_with_behavior(TransactionBehavior::Immediate)?;
        tx.execute(
            "DELETE FROM fts WHERE rowid = (SELECT id FROM files WHERE path = ?1)",
            params![rel.as_str()],
        )?;
        tx.execute("DELETE FROM files WHERE path = ?1", params![rel.as_str()])?;
        tx.commit()?;
        Ok(())
    }

    /// The hashes of the chunk texts that have terms stored. An empty list of
    /// terms counts: the generator saw that text.
    pub fn term_hashes(&self) -> Result<HashSet<String>> {
        if self.schema_version < SCHEMA_VERSION {
            return Ok(HashSet::new());
        }
        let mut stmt = self.conn.prepare("SELECT hash FROM enrich_terms")?;
        let hashes = stmt
            .query_map([], |r| r.get::<_, String>(0))?
            .collect::<rusqlite::Result<_>>()?;
        Ok(hashes)
    }

    /// Every stored row of terms, as stored: what a rebuild of the index
    /// carries over into the new file (see [`Store::restore_terms`]).
    pub fn stored_terms(&self) -> Result<Vec<(String, String)>> {
        if self.schema_version < SCHEMA_VERSION {
            return Ok(Vec::new());
        }
        let mut stmt = self.conn.prepare("SELECT hash, terms FROM enrich_terms")?;
        let rows = stmt
            .query_map([], |r| Ok((r.get(0)?, r.get(1)?)))?
            .collect::<rusqlite::Result<_>>()?;
        Ok(rows)
    }

    /// Put rows of [`Store::stored_terms`] into an index that has no files
    /// yet. `put_file` then gives each file its terms as it is written.
    pub fn restore_terms(&mut self, rows: &[(String, String)]) -> Result<()> {
        let tx = self
            .conn
            .transaction_with_behavior(TransactionBehavior::Immediate)?;
        {
            let mut put =
                tx.prepare("INSERT OR IGNORE INTO enrich_terms (hash, terms) VALUES (?1, ?2)")?;
            for (hash, terms) in rows {
                put.execute(params![hash, terms])?;
            }
        }
        tx.commit()?;
        Ok(())
    }

    /// How many chunk texts have terms stored, and how many files carry at
    /// least one term in their keyword column.
    pub fn enrichment_counts(&self) -> Result<(usize, usize)> {
        if self.schema_version < SCHEMA_VERSION {
            return Ok((0, 0));
        }
        let texts: i64 = self
            .conn
            .query_row("SELECT count(*) FROM enrich_terms", [], |r| r.get(0))?;
        let files: i64 = self.conn.query_row(
            "SELECT count(*) FROM enrich_files WHERE col != ''",
            [],
            |r| r.get(0),
        )?;
        Ok((texts as usize, files as usize))
    }

    /// Every file that has chunks, with its content hash and the byte spans
    /// of its chunks: files by path, chunks in order.
    pub fn chunk_spans(&self) -> Result<Vec<FileSpans>> {
        let mut stmt = self.conn.prepare(
            "SELECT f.path, f.hash, c.byte_start, c.byte_end \
             FROM chunks c JOIN files f ON f.id = c.file_id ORDER BY f.path, c.ord",
        )?;
        let mut rows = stmt.query([])?;
        let mut out: Vec<FileSpans> = Vec::new();
        while let Some(row) = rows.next()? {
            let path: String = row.get(0)?;
            let span = (
                row.get::<_, i64>(2)? as usize,
                row.get::<_, i64>(3)? as usize,
            );
            match out.last_mut() {
                Some(last) if last.rel.as_str() == path => last.spans.push(span),
                _ => out.push(FileSpans {
                    rel: RelPath::new(std::path::Path::new(&path))?,
                    hash: row.get(1)?,
                    spans: vec![span],
                }),
            }
        }
        Ok(out)
    }

    /// Store `rows` and bring every file's column in line with them, in one
    /// transaction. A hash stored before takes the new terms. `text_of` reads
    /// a file's indexed text back (see [`indexed_text`]).
    pub fn import_terms(
        &mut self,
        rows: &[enrich::TermsRow],
        text_of: &dyn Fn(&RelPath, &str) -> Option<String>,
    ) -> Result<EnrichFill> {
        let tx = self
            .conn
            .transaction_with_behavior(TransactionBehavior::Immediate)?;
        {
            let mut put = tx.prepare(
                "INSERT INTO enrich_terms (hash, terms) VALUES (?1, ?2) \
                 ON CONFLICT (hash) DO UPDATE SET terms = excluded.terms",
            )?;
            for row in rows {
                put.execute(params![row.hash, row.stored()])?;
            }
        }
        let mut deferred = HashSet::new();
        recompute_kept(&tx, text_of, &mut deferred)?;
        let fill = fill_columns(&tx, text_of, &mut deferred)?;
        tx.commit()?;
        Ok(fill)
    }

    /// Drop every stored term and empty every column, in one transaction:
    /// the keyword method then ranks as it does on an index that never had
    /// terms.
    pub fn clear_terms(
        &mut self,
        text_of: &dyn Fn(&RelPath, &str) -> Option<String>,
    ) -> Result<EnrichFill> {
        let tx = self
            .conn
            .transaction_with_behavior(TransactionBehavior::Immediate)?;
        tx.execute("DELETE FROM enrich_terms", [])?;
        tx.execute("UPDATE enrich_files SET kept = ''", [])?;
        let mut deferred = HashSet::new();
        let fill = fill_columns(&tx, text_of, &mut deferred)?;
        tx.commit()?;
        Ok(fill)
    }

    /// Apply the corpus-wide rule: drop from every column the terms that too
    /// large a share of the files keep, and put back the ones that no longer
    /// are. `put_file` writes a file's own terms without looking at the other
    /// files, and a file added, changed or removed moves both the counts and
    /// the number of files the share is taken of, so every command that
    /// writes files runs this once when it is done. Only rows whose column
    /// changes are written, and an index without terms costs one query.
    pub fn fill_enrichment(
        &mut self,
        text_of: &dyn Fn(&RelPath, &str) -> Option<String>,
    ) -> Result<EnrichFill> {
        let any: bool =
            self.conn
                .query_row("SELECT EXISTS (SELECT 1 FROM enrich_files)", [], |r| {
                    r.get(0)
                })?;
        if !any {
            return Ok(EnrichFill::default());
        }
        let tx = self
            .conn
            .transaction_with_behavior(TransactionBehavior::Immediate)?;
        let mut deferred = HashSet::new();
        let fill = fill_columns(&tx, text_of, &mut deferred)?;
        tx.commit()?;
        Ok(fill)
    }

    /// All chunk vectors whose file is in `scope`.
    pub fn vectors(&self, scope: &Scope) -> Result<VectorSet> {
        const COLS: &str = "f.path, c.byte_start, c.byte_end, c.line_start, c.line_end, c.vec, \
                            (SELECT value FROM meta WHERE key = 'dims')";
        let mut stmt = match scope {
            Scope::All => self.conn.prepare(&format!(
                "SELECT {COLS} FROM chunks c JOIN files f ON f.id = c.file_id \
                 WHERE c.vec IS NOT NULL ORDER BY f.path, c.ord"
            ))?,
            Scope::Under(_) => self.conn.prepare(&format!(
                "SELECT {COLS} FROM chunks c JOIN files f ON f.id = c.file_id \
                 WHERE c.vec IS NOT NULL AND (f.path = ?1 OR f.path LIKE ?2 ESCAPE '\\') \
                 ORDER BY f.path, c.ord"
            ))?,
        };
        let mut dims = 0usize;
        let mut chunks = Vec::new();
        let mut data = Vec::new();
        let mut fill = |row: &rusqlite::Row<'_>| -> Result<()> {
            let path: String = row.get(0)?;
            let byte_start: i64 = row.get(1)?;
            let byte_end: i64 = row.get(2)?;
            let line_start: i64 = row.get(3)?;
            let line_end: i64 = row.get(4)?;
            let vec: Vec<u8> = row.get(5)?;
            let d: String = row.get(6)?;
            dims = d.parse()?;
            chunks.push(ChunkRef {
                rel: RelPath::new(std::path::Path::new(&path))?,
                chunk: Chunk {
                    byte_start: byte_start as usize,
                    byte_end: byte_end as usize,
                    line_start: line_start as usize,
                    line_end: line_end as usize,
                },
            });
            decode_vector(&vec, &mut data);
            Ok(())
        };
        let mut rows = match scope {
            Scope::All => stmt.query([])?,
            Scope::Under(prefix) => {
                let like = format!("{}/%", escape_like(prefix.as_str()));
                stmt.query(params![prefix.as_str(), like])?
            }
        };
        while let Some(row) = rows.next()? {
            fill(row)?;
        }
        Ok(VectorSet { dims, data, chunks })
    }

    /// The chunks of one file, in order.
    #[allow(dead_code)] // part of the store's surface; spans live in chunks
    pub fn chunks_of(&self, rel: &RelPath) -> Result<Vec<Chunk>> {
        let mut stmt = self.conn.prepare(
            "SELECT byte_start, byte_end, line_start, line_end FROM chunks \
             WHERE file_id = (SELECT id FROM files WHERE path = ?1) ORDER BY ord",
        )?;
        let rows = stmt.query_map(params![rel.as_str()], |r| {
            Ok(Chunk {
                byte_start: r.get::<_, i64>(0)? as usize,
                byte_end: r.get::<_, i64>(1)? as usize,
                line_start: r.get::<_, i64>(2)? as usize,
                line_end: r.get::<_, i64>(3)? as usize,
            })
        })?;
        let mut out = Vec::new();
        for row in rows {
            out.push(row?);
        }
        Ok(out)
    }

    /// BM25 over files. `match_expr` is an FTS5 MATCH expression built by
    /// `search::fts_query`. Best first, at most `limit`, files in `scope` only.
    /// Scores are positive, higher is better (the negation of FTS5's `bm25()`).
    pub fn bm25(
        &self,
        match_expr: &str,
        scope: &Scope,
        limit: usize,
    ) -> Result<Vec<(RelPath, f32)>> {
        // One more weight than a keyword table of the previous schema has
        // columns is fine: FTS5 ignores the extra one.
        let base = format!(
            "SELECT f.path, bm25(fts, 0.5, 1.0, {ENRICH_WEIGHT}) \
             FROM fts JOIN files f ON f.id = fts.rowid"
        );
        let sql = match scope {
            Scope::All => format!("{base} WHERE fts MATCH ?1 ORDER BY 2 LIMIT ?2"),
            Scope::Under(_) => format!(
                "{base} WHERE fts MATCH ?1 AND (f.path = ?3 OR f.path LIKE ?4 ESCAPE '\\') \
                 ORDER BY 2 LIMIT ?2"
            ),
        };
        let mut stmt = self.conn.prepare(&sql)?;
        let mut rows = match scope {
            Scope::All => stmt.query(params![match_expr, limit as i64])?,
            Scope::Under(prefix) => {
                let like = format!("{}/%", escape_like(prefix.as_str()));
                stmt.query(params![match_expr, limit as i64, prefix.as_str(), like])?
            }
        };
        let mut out = Vec::new();
        while let Some(row) = rows.next()? {
            let path: String = row.get(0)?;
            let score: f32 = row.get(1)?;
            out.push((RelPath::new(std::path::Path::new(&path))?, -score));
        }
        Ok(out)
    }

    pub fn stats(&self) -> Result<IndexStats> {
        let files: i64 = self
            .conn
            .query_row("SELECT count(*) FROM files", [], |r| r.get(0))?;
        let chunks: i64 = self
            .conn
            .query_row("SELECT count(*) FROM chunks", [], |r| r.get(0))?;
        let embedded: i64 = self.conn.query_row(
            "SELECT count(*) FROM chunks WHERE vec IS NOT NULL",
            [],
            |r| r.get(0),
        )?;
        let source: i64 =
            self.conn
                .query_row("SELECT coalesce(sum(size), 0) FROM files", [], |r| r.get(0))?;
        let db = self
            .conn
            .query_row(
                "SELECT page_count * page_size FROM pragma_page_count(), pragma_page_size()",
                [],
                |r| r.get::<_, i64>(0),
            )
            .unwrap_or(0) as u64;
        Ok(IndexStats {
            files: files as usize,
            chunks: chunks as usize,
            embedded_chunks: embedded as usize,
            source_bytes: source as u64,
            db_bytes: db,
        })
    }
}

/// A file that has chunks: where it is, the hash of the bytes that were
/// indexed, and its chunks' byte spans in order.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FileSpans {
    pub rel: RelPath,
    pub hash: String,
    pub spans: Vec<(usize, usize)>,
}

/// What the stored terms of a file's chunks come to before the corpus-wide
/// rule (`enrich::file_terms`), one term per line. Empty, without hashing
/// anything, when no terms are stored at all. `None` when a span does not
/// lie in `text`, which means `text` is not what the chunks were cut from.
fn file_enrichment(
    conn: &Connection,
    text: &str,
    spans: &[(usize, usize)],
) -> Result<Option<String>> {
    let any: bool = conn.query_row("SELECT EXISTS (SELECT 1 FROM enrich_terms)", [], |r| {
        r.get(0)
    })?;
    if !any {
        return Ok(Some(String::new()));
    }
    let mut lookup = conn.prepare_cached("SELECT terms FROM enrich_terms WHERE hash = ?1")?;
    let mut chunks: Vec<(&str, String)> = Vec::with_capacity(spans.len());
    for &(start, end) in spans {
        let Some(chunk) = text.get(start..end) else {
            return Ok(None);
        };
        let terms: Option<String> = lookup
            .query_row(params![enrich::chunk_hash(chunk)], |r| r.get(0))
            .optional()?;
        chunks.push((chunk, terms.unwrap_or_default()));
    }
    let kept = enrich::file_terms(chunks.iter().map(|(chunk, terms)| (*chunk, terms.as_str())));
    Ok(Some(kept.join("\n")))
}

/// Work out again what every file's chunks' terms come to, after the stored
/// terms changed. A file whose indexed text cannot be read back keeps what it
/// has and goes into `deferred`: the next `--index` writes it anyway.
fn recompute_kept(
    tx: &Connection,
    text_of: &dyn Fn(&RelPath, &str) -> Option<String>,
    deferred: &mut HashSet<i64>,
) -> Result<()> {
    let files: Vec<(i64, String, String)> = tx
        .prepare("SELECT id, path, hash FROM files ORDER BY id")?
        .query_map([], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)))?
        .collect::<rusqlite::Result<_>>()?;
    let mut spans_of =
        tx.prepare("SELECT byte_start, byte_end FROM chunks WHERE file_id = ?1 ORDER BY ord")?;
    let mut current = tx.prepare("SELECT kept FROM enrich_files WHERE file_id = ?1")?;
    for (id, path, hash) in files {
        let spans: Vec<(usize, usize)> = spans_of
            .query_map(params![id], |r| {
                Ok((r.get::<_, i64>(0)? as usize, r.get::<_, i64>(1)? as usize))
            })?
            .collect::<rusqlite::Result<_>>()?;
        if spans.is_empty() {
            continue;
        }
        let rel = RelPath::new(std::path::Path::new(&path))?;
        let kept = match text_of(&rel, &hash) {
            Some(text) => file_enrichment(tx, &text, &spans)?,
            None => None,
        };
        let Some(kept) = kept else {
            deferred.insert(id);
            continue;
        };
        let before: Option<String> = current.query_row(params![id], |r| r.get(0)).optional()?;
        match before {
            Some(before) if before == kept => {}
            Some(_) => {
                tx.execute(
                    "UPDATE enrich_files SET kept = ?2 WHERE file_id = ?1",
                    params![id, kept],
                )?;
            }
            None if kept.is_empty() => {}
            None => {
                tx.execute(
                    "INSERT INTO enrich_files (file_id, kept, col) VALUES (?1, ?2, '')",
                    params![id, kept],
                )?;
            }
        }
    }
    Ok(())
}

/// Make every file's keyword column what its kept terms and the corpus-wide
/// rule say it is, writing only the rows that differ. The share is taken of
/// the files that have chunks: a file without text has nothing to write terms
/// for. A row is the whole file to FTS5, so a changed column means reading
/// the file again; when that fails the row stays as it is, in `deferred`.
fn fill_columns(
    tx: &Connection,
    text_of: &dyn Fn(&RelPath, &str) -> Option<String>,
    deferred: &mut HashSet<i64>,
) -> Result<EnrichFill> {
    struct Row {
        id: i64,
        path: String,
        hash: String,
        kept: String,
        col: String,
    }
    let rows: Vec<Row> = tx
        .prepare(
            "SELECT e.file_id, f.path, f.hash, e.kept, e.col \
             FROM enrich_files e JOIN files f ON f.id = e.file_id ORDER BY e.file_id",
        )?
        .query_map([], |r| {
            Ok(Row {
                id: r.get(0)?,
                path: r.get(1)?,
                hash: r.get(2)?,
                kept: r.get(3)?,
                col: r.get(4)?,
            })
        })?
        .collect::<rusqlite::Result<_>>()?;
    let files: i64 = tx.query_row("SELECT count(DISTINCT file_id) FROM chunks", [], |r| {
        r.get(0)
    })?;
    let frequency = enrich::file_frequency(rows.iter().map(|row| row.kept.as_str()));
    let mut fill = EnrichFill::default();
    for row in &rows {
        let want = enrich::column(&row.kept, &frequency, files as usize);
        if want != row.col {
            let rel = RelPath::new(std::path::Path::new(&row.path))?;
            let Some(text) = text_of(&rel, &row.hash) else {
                deferred.insert(row.id);
                if !row.col.is_empty() {
                    fill.files_with_terms += 1;
                }
                continue;
            };
            tx.execute("DELETE FROM fts WHERE rowid = ?1", params![row.id])?;
            tx.execute(
                "INSERT INTO fts (rowid, path, content, enrich) VALUES (?1, ?2, ?3, ?4)",
                params![row.id, row.path, text, want],
            )?;
            tx.execute(
                "UPDATE enrich_files SET col = ?2 WHERE file_id = ?1",
                params![row.id, want],
            )?;
            fill.rows_rewritten += 1;
        }
        if row.kept.is_empty() && !deferred.contains(&row.id) {
            tx.execute(
                "DELETE FROM enrich_files WHERE file_id = ?1",
                params![row.id],
            )?;
        }
        if !want.is_empty() {
            fill.files_with_terms += 1;
        }
    }
    fill.files_deferred = deferred.len();
    Ok(fill)
}

/// Bring an index of the previous schema to this one. The keyword table gets
/// its third column, which FTS5 cannot add to a table that exists, so the
/// table is dropped and written again from the files; chunks and vectors are
/// not touched. A file that cannot be read back as the bytes that were
/// indexed (changed, gone, unreadable) gets no keyword row, because only the
/// indexed bytes can write one. It keeps its chunks and vectors, as any file
/// that waits for an index run does, and loses its hash and stat, so the
/// next `--index` reads it whatever its stat says and writes it whole. One
/// transaction, so a second writer waits and then finds nothing to do, which
/// is the `false`.
fn upgrade_keyword_index(conn: &mut Connection, corpus: &Corpus) -> Result<bool> {
    let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
    let version: Option<i64> = tx
        .query_row(
            "SELECT value FROM meta WHERE key = 'schema_version'",
            [],
            |r| r.get::<_, String>(0),
        )
        .optional()?
        .and_then(|v| v.parse().ok());
    if version.is_none_or(|v| v >= SCHEMA_VERSION) {
        return Ok(false);
    }
    let files: Vec<(i64, String, String)> = tx
        .prepare("SELECT id, path, hash FROM files ORDER BY id")?
        .query_map([], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)))?
        .collect::<rusqlite::Result<_>>()?;
    tx.execute_batch(&format!("DROP TABLE fts; {FTS_TABLE}"))?;
    {
        let mut insert =
            tx.prepare("INSERT INTO fts (rowid, path, content, enrich) VALUES (?1, ?2, ?3, '')")?;
        let mut forget =
            tx.prepare("UPDATE files SET hash = '', size = -1, mtime_ns = -1 WHERE id = ?1")?;
        for (id, path, hash) in &files {
            let rel = RelPath::new(std::path::Path::new(path))?;
            match indexed_text(corpus, &rel, hash) {
                Some(text) => insert.execute(params![id, path, text])?,
                None => forget.execute(params![id])?,
            };
        }
    }
    tx.execute(
        "UPDATE meta SET value = ?1 WHERE key = 'schema_version'",
        params![SCHEMA_VERSION.to_string()],
    )?;
    tx.commit()?;
    Ok(true)
}

/// `%` and `_` escaped for a `LIKE ... ESCAPE '\'` pattern.
fn escape_like(s: &str) -> String {
    s.replace('\\', "\\\\")
        .replace('%', "\\%")
        .replace('_', "\\_")
}

/// Refuse an index written by a schema version this build does not know: its
/// rows mean something else. An empty `meta` table is a first index still in
/// flight, not a foreign one, and gives `None`; otherwise the stored version
/// comes back, which is this build's or the previous one (a search reads
/// that, `open_write` upgrades it). The message names the rebuild, because
/// nothing else can be migrated.
fn check_schema(conn: &Connection, corpus: &Corpus) -> Result<Option<i64>> {
    let rows: i64 = conn
        .query_row("SELECT count(*) FROM meta", [], |r| r.get(0))
        .context("ready check")?;
    if rows == 0 {
        return Ok(None);
    }
    let stored: Option<i64> = conn
        .query_row(
            "SELECT value FROM meta WHERE key = 'schema_version'",
            [],
            |r| r.get::<_, String>(0),
        )
        .ok()
        .and_then(|v| v.parse().ok());
    if stored.is_some_and(|v| (OLDEST_READABLE_SCHEMA..=SCHEMA_VERSION).contains(&v)) {
        return Ok(stored);
    }
    match stored {
        Some(v) => bail!(
            "the index at {} uses schema version {v}, this rogo uses {SCHEMA_VERSION}; \
             run `rogo --clean` and `rogo --index` to rebuild it",
            corpus.index_dir().display()
        ),
        None => bail!(
            "the index at {} carries no readable schema version; \
             run `rogo --clean` and `rogo --index` to rebuild it",
            corpus.index_dir().display()
        ),
    }
}

fn schema_with_retry(conn: &Connection) -> Result<()> {
    let mut last: Option<rusqlite::Error> = None;
    for _ in 0..30 {
        match conn.execute_batch(&schema()) {
            Ok(()) => return Ok(()),
            Err(e) if is_busy(&e) => {
                last = Some(e);
                std::thread::sleep(std::time::Duration::from_secs(1));
            }
            Err(e) => return Err(e.into()),
        }
    }
    Err(anyhow!(
        "the index stayed locked by another rogo for 30 s: {}",
        last.expect("a busy error")
    ))
}

fn is_busy(e: &rusqlite::Error) -> bool {
    matches!(
        e.sqlite_error_code(),
        Some(rusqlite::ErrorCode::DatabaseBusy)
    ) || e.to_string().contains("database is locked")
}

/// f32 to little-endian f16 bytes, and back.
/// SQLite's varints, as FTS5 writes its averages and size records: big-endian
/// groups of 7 bits with the high bit set on all but the last, and a ninth
/// byte that carries 8. A truncated tail is dropped.
fn sqlite_varints(mut bytes: &[u8]) -> Vec<u64> {
    let mut out = Vec::new();
    while !bytes.is_empty() {
        let mut value: u64 = 0;
        let mut used = 0;
        loop {
            let Some(&byte) = bytes.get(used) else {
                return out;
            };
            used += 1;
            if used == 9 {
                value = (value << 8) | u64::from(byte);
                break;
            }
            value = (value << 7) | u64::from(byte & 0x7f);
            if byte & 0x80 == 0 {
                break;
            }
        }
        out.push(value);
        bytes = &bytes[used..];
    }
    out
}

pub fn encode_vector(v: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(v.len() * 2);
    for x in v {
        let bits = half::f16::from_f32(*x).to_le_bytes();
        out.extend_from_slice(&bits);
    }
    out
}

pub fn decode_vector(bytes: &[u8], out: &mut Vec<f32>) {
    let (pairs, _) = bytes.as_chunks::<2>();
    out.extend(pairs.iter().map(|p| half::f16::from_le_bytes(*p).to_f32()));
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::corpus::Corpus;
    use tempfile::TempDir;

    fn corpus() -> (TempDir, Corpus) {
        let dir = TempDir::new().unwrap();
        let c = Corpus::for_index(dir.path()).unwrap();
        (dir, c)
    }

    fn meta() -> IndexMeta {
        IndexMeta::for_model(crate::models::resolve(crate::models::DEFAULT_ALIAS).unwrap())
    }

    fn rec(rel: &str, hash: &str) -> FileRecord {
        FileRecord {
            rel: RelPath::new(std::path::Path::new(rel)).unwrap(),
            hash: hash.to_string(),
            size: 10,
            mtime_ns: 1,
        }
    }

    #[test]
    fn open_read_is_none_without_an_index() {
        let (_dir, c) = corpus();
        assert!(Store::open_read(&c).unwrap().is_none());
    }

    #[test]
    fn put_file_round_trips_text_chunks_and_vectors() {
        let (_dir, c) = corpus();
        let mut store = Store::open_write(&c, &meta()).unwrap();
        let chunk = Chunk {
            byte_start: 0,
            byte_end: 5,
            line_start: 1,
            line_end: 1,
        };
        store
            .put_file(
                &rec("a.md", "h1"),
                "hello quokka",
                &[chunk],
                &[vec![0.5; 768]],
            )
            .unwrap();
        let files = store.files().unwrap();
        assert!(files.contains_key(&RelPath::new(std::path::Path::new("a.md")).unwrap()));
        let vs = store.vectors(&Scope::All).unwrap();
        assert_eq!(vs.dims, 768);
        assert_eq!(vs.chunks.len(), 1);
        assert_eq!(vs.data.len(), 768);
        let stats = store.stats().unwrap();
        assert_eq!(stats.files, 1);
        assert_eq!(stats.embedded_chunks, 1);
        let hits = store.bm25("quokka", &Scope::All, 10).unwrap();
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].0.as_str(), "a.md");
        assert!(hits[0].1 > 0.0);
    }

    #[test]
    fn put_file_replaces_what_was_there() {
        let (_dir, c) = corpus();
        let mut store = Store::open_write(&c, &meta()).unwrap();
        let one = Chunk {
            byte_start: 0,
            byte_end: 5,
            line_start: 1,
            line_end: 1,
        };
        let two = [Chunk {
            byte_start: 0,
            byte_end: 4,
            line_start: 1,
            line_end: 1,
        }; 2];
        store
            .put_file(
                &rec("a.md", "h1"),
                "old text about otters",
                &[one],
                &[vec![0.1; 768]],
            )
            .unwrap();
        store
            .put_file(&rec("a.md", "h2"), "new text about newts", &two, &[])
            .unwrap();
        assert!(store.bm25("otters", &Scope::All, 10).unwrap().is_empty());
        assert_eq!(store.bm25("newts", &Scope::All, 10).unwrap().len(), 1);
        assert_eq!(store.vectors(&Scope::All).unwrap().chunks.len(), 0);
        assert_eq!(store.chunks_of(&rec("a.md", "h2").rel).unwrap().len(), 2);
    }

    #[test]
    fn remove_file_takes_everything_with_it() {
        let (_dir, c) = corpus();
        let mut store = Store::open_write(&c, &meta()).unwrap();
        let chunk = Chunk {
            byte_start: 0,
            byte_end: 5,
            line_start: 1,
            line_end: 1,
        };
        store
            .put_file(&rec("a.md", "h1"), "needle", &[chunk], &[vec![0.5; 768]])
            .unwrap();
        store.remove_file(&rec("a.md", "h1").rel).unwrap();
        assert!(store.files().unwrap().is_empty());
        assert!(store.bm25("needle", &Scope::All, 10).unwrap().is_empty());
        assert_eq!(store.stats().unwrap().chunks, 0);
    }

    #[test]
    fn a_different_signature_is_refused_by_name() {
        let (_dir, c) = corpus();
        let m = meta();
        drop(Store::open_write(&c, &m).unwrap());
        let mut other = m.clone();
        other.signature = "tampered-signature".to_string();
        let err = Store::open_write(&c, &other).unwrap_err().to_string();
        assert!(err.contains("different embedding signature"), "{err}");
        assert!(err.contains("--clean"), "{err}");
    }

    /// Two first writes race the meta insert: both see an empty table and
    /// both insert. The loser used to die on a raw UNIQUE constraint error;
    /// now the winner's row stands and a same-signature loser proceeds.
    /// The schema is pre-created so the race is exactly the insert; through
    /// `open_write` the WAL pragma would serialise the threads instead and
    /// drown the round in busy retries.
    #[test]
    fn concurrent_first_writes_initialize_meta_once() {
        for _ in 0..200 {
            let dir = TempDir::new().unwrap();
            let c = Corpus::for_index(dir.path()).unwrap();
            std::fs::create_dir_all(c.index_dir()).unwrap();
            let setup = Connection::open(c.index_dir().join(DB_FILE)).unwrap();
            setup.execute_batch(&schema()).unwrap();
            drop(setup);
            let barrier = std::sync::Barrier::new(2);
            let (a, b) = std::thread::scope(|s| {
                let a = s.spawn(|| {
                    barrier.wait();
                    Store::open_write(&c, &meta())
                });
                let b = s.spawn(|| {
                    barrier.wait();
                    Store::open_write(&c, &meta())
                });
                (a.join().unwrap(), b.join().unwrap())
            });
            assert!(a.is_ok() && b.is_ok(), "{a:?} {b:?}");
        }
    }

    /// The same race between two different models must not let the loser
    /// index into a store whose meta names the winner's model: exactly one
    /// side wins, and the loser is refused by name, not by SQLite.
    #[test]
    fn a_concurrent_first_write_of_another_signature_is_refused_by_name() {
        for _ in 0..20 {
            let dir = TempDir::new().unwrap();
            let c = Corpus::for_index(dir.path()).unwrap();
            std::fs::create_dir_all(c.index_dir()).unwrap();
            let setup = Connection::open(c.index_dir().join(DB_FILE)).unwrap();
            setup.execute_batch(&schema()).unwrap();
            drop(setup);
            let m = meta();
            let mut other = m.clone();
            other.signature = "tampered-signature".to_string();
            let barrier = std::sync::Barrier::new(2);
            let (a, b) = std::thread::scope(|s| {
                let a = s.spawn(|| {
                    barrier.wait();
                    Store::open_write(&c, &m)
                });
                let b = s.spawn(|| {
                    barrier.wait();
                    Store::open_write(&c, &other)
                });
                (a.join().unwrap(), b.join().unwrap())
            });
            assert!(a.is_ok() ^ b.is_ok(), "both: {a:?} {b:?}");
            let err = [a.err(), b.err()].into_iter().flatten().next().unwrap();
            assert!(
                err.to_string().contains("different embedding signature"),
                "{err:#}"
            );
        }
    }

    #[test]
    fn a_future_schema_version_is_refused_by_name() {
        let (_dir, c) = corpus();
        drop(Store::open_write(&c, &meta()).unwrap());
        // What an index written by a later rogo looks like to this one.
        let conn = Connection::open(c.index_dir().join(DB_FILE)).unwrap();
        conn.execute(
            "UPDATE meta SET value = '99' WHERE key = 'schema_version'",
            [],
        )
        .unwrap();
        drop(conn);
        let err = Store::open_read(&c).unwrap_err().to_string();
        assert!(err.contains("schema version 99"), "{err}");
        assert!(err.contains("--clean"), "{err}");
        assert!(err.contains("--index"), "{err}");
        let err = Store::open_write(&c, &meta()).unwrap_err().to_string();
        assert!(err.contains("schema version 99"), "{err}");
    }

    #[test]
    fn scope_limits_vectors_and_bm25() {
        let (_dir, c) = corpus();
        let mut store = Store::open_write(&c, &meta()).unwrap();
        let chunk = Chunk {
            byte_start: 0,
            byte_end: 5,
            line_start: 1,
            line_end: 1,
        };
        store
            .put_file(
                &rec("sub/needle.md", "h1"),
                "needle",
                &[chunk],
                &[vec![0.9; 768]],
            )
            .unwrap();
        store
            .put_file(&rec("top.md", "h2"), "needle", &[chunk], &[vec![0.1; 768]])
            .unwrap();
        let sub = Scope::Under(RelPath::new(std::path::Path::new("sub")).unwrap());
        let vs = store.vectors(&sub).unwrap();
        assert_eq!(vs.chunks.len(), 1);
        assert_eq!(vs.chunks[0].rel.as_str(), "sub/needle.md");
        let hits = store.bm25("needle", &sub, 10).unwrap();
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].0.as_str(), "sub/needle.md");
    }

    #[test]
    fn scope_under_matches_the_prefix_and_its_children_only() {
        // `LIKE 'notes%'` would also return the siblings `notes2.md` and
        // `notes-old.md`, and ASCII-case-insensitive LIKE would return
        // `Notes/up.md`; `RelPath::starts_with` allows none of them.
        let (_dir, c) = corpus();
        let mut store = Store::open_write(&c, &meta()).unwrap();
        let chunk = Chunk {
            byte_start: 0,
            byte_end: 6,
            line_start: 1,
            line_end: 1,
        };
        for rel in [
            "notes/in.md",
            "notes",
            "notes2.md",
            "notes-old.md",
            "Notes/up.md",
        ] {
            store
                .put_file(&rec(rel, "h"), "needle", &[chunk], &[vec![0.5; 768]])
                .unwrap();
        }
        let sub = Scope::Under(RelPath::new(std::path::Path::new("notes")).unwrap());
        let want = vec!["notes".to_string(), "notes/in.md".to_string()];
        let mut paths: Vec<String> = store
            .vectors(&sub)
            .unwrap()
            .chunks
            .iter()
            .map(|c| c.rel.as_str().to_string())
            .collect();
        paths.sort();
        assert_eq!(paths, want, "vectors");
        let mut paths: Vec<String> = store
            .bm25("needle", &sub, 10)
            .unwrap()
            .into_iter()
            .map(|(rel, _)| rel.as_str().to_string())
            .collect();
        paths.sort();
        assert_eq!(paths, want, "bm25");
    }

    /// A small corpus where one long file and one short file share a rare
    /// word, so BM25's length normalisation decides their order.
    fn length_corpus(store: &mut Store, fillers: usize) -> String {
        let long = format!("{} river", "otter ".repeat(300));
        store
            .put_file(&rec("long.md", "l0"), &long, &[], &[])
            .unwrap();
        store
            .put_file(&rec("short.md", "s0"), "the river otter", &[], &[])
            .unwrap();
        for i in 0..fillers {
            store
                .put_file(
                    &rec(&format!("filler{i}.md"), "f"),
                    "lorem ipsum dolor",
                    &[],
                    &[],
                )
                .unwrap();
        }
        long
    }

    fn scores(store: &Store) -> Vec<(String, f32)> {
        store
            .bm25("\"river\"", &Scope::All, 10)
            .unwrap()
            .into_iter()
            .map(|(rel, s)| (rel.as_str().to_string(), s))
            .collect()
    }

    fn assert_same_scores(got: &[(String, f32)], want: &[(String, f32)]) {
        assert_eq!(got.len(), want.len(), "{got:?} vs {want:?}");
        for (g, w) in got.iter().zip(want) {
            assert_eq!(g.0, w.0, "{got:?} vs {want:?}");
            assert!(
                ((g.1 - w.1) / w.1).abs() < 1e-4,
                "BM25 differs from a fresh index: {got:?} vs {want:?}"
            );
        }
    }

    /// SQLite before 3.54.1 left a deleted row's count and token sizes in a
    /// contentless_delete FTS5 table's averages record. Every re-indexed file
    /// then inflated the average length BM25 normalises by, so long files
    /// stopped paying for their length: on one vault the record said 8,357
    /// rows and 175M tokens for 1,941 rows and 4.4M tokens. A replace must
    /// leave scores exactly as a fresh index gives them.
    #[test]
    fn bm25_after_replacing_a_file_equals_a_fresh_index() {
        let (_d1, c1) = corpus();
        let mut churned = Store::open_write(&c1, &meta()).unwrap();
        let long = length_corpus(&mut churned, 6);
        for i in 1..=20 {
            churned
                .put_file(&rec("long.md", &format!("l{i}")), &long, &[], &[])
                .unwrap();
        }
        churned
            .remove_file(&RelPath::new(std::path::Path::new("filler5.md")).unwrap())
            .unwrap();
        let (_d2, c2) = corpus();
        let mut fresh = Store::open_write(&c2, &meta()).unwrap();
        length_corpus(&mut fresh, 5);
        assert_same_scores(&scores(&churned), &scores(&fresh));
    }

    /// SQLite's varint, the inverse of `sqlite_varints`, for values below 2^56.
    fn put_varint(out: &mut Vec<u8>, v: u64) {
        let mut groups = Vec::new();
        let mut x = v;
        loop {
            groups.push((x & 0x7f) as u8);
            x >>= 7;
            if x == 0 {
                break;
            }
        }
        groups.reverse();
        let last = groups.len() - 1;
        for (i, g) in groups.iter_mut().enumerate() {
            if i < last {
                *g |= 0x80;
            }
        }
        out.extend(groups);
    }

    /// An index written by a rogo on SQLite before 3.54.1 keeps its inflated
    /// averages until its BM25 index is rebuilt: the record does not heal on
    /// its own. `fts_totals_ok` must see it, and `rebuild_fts` from the files'
    /// texts must give the scores of a fresh index.
    #[test]
    fn stale_fts_totals_are_detected_and_rebuilt() {
        let (_d1, c1) = corpus();
        let mut store = Store::open_write(&c1, &meta()).unwrap();
        let long = length_corpus(&mut store, 5);
        assert!(
            store.fts_totals_ok().unwrap(),
            "a fresh index is consistent"
        );
        let block: Vec<u8> = store
            .conn
            .query_row("SELECT block FROM fts_data WHERE id = 1", [], |r| r.get(0))
            .unwrap();
        let mut stale = Vec::new();
        for (i, v) in sqlite_varints(&block).into_iter().enumerate() {
            put_varint(&mut stale, if i == 0 { v * 4 } else { v * 40 });
        }
        store
            .conn
            .execute(
                "UPDATE fts_data SET block = ?1 WHERE id = 1",
                params![stale],
            )
            .unwrap();
        assert!(
            !store.fts_totals_ok().unwrap(),
            "inflated averages must be seen"
        );

        let mut texts: HashMap<RelPath, String> = HashMap::new();
        texts.insert(RelPath::new(std::path::Path::new("long.md")).unwrap(), long);
        texts.insert(
            RelPath::new(std::path::Path::new("short.md")).unwrap(),
            "the river otter".to_string(),
        );
        for i in 0..5 {
            texts.insert(
                RelPath::new(std::path::Path::new(&format!("filler{i}.md"))).unwrap(),
                "lorem ipsum dolor".to_string(),
            );
        }
        store.rebuild_fts(&texts).unwrap();
        assert!(store.fts_totals_ok().unwrap());

        let (_d2, c2) = corpus();
        let mut fresh = Store::open_write(&c2, &meta()).unwrap();
        length_corpus(&mut fresh, 5);
        assert_same_scores(&scores(&store), &scores(&fresh));
        // The rows still join to their files: a rebuilt index finds by path too.
        assert_eq!(store.bm25("filler3", &Scope::All, 10).unwrap().len(), 1);
    }

    #[test]
    fn rebuild_fts_refuses_without_a_text_for_every_file() {
        let (_d, c) = corpus();
        let mut store = Store::open_write(&c, &meta()).unwrap();
        length_corpus(&mut store, 2);
        let before = scores(&store);
        assert!(store.rebuild_fts(&HashMap::new()).is_err());
        assert_same_scores(&scores(&store), &before);
    }

    #[test]
    fn f16_round_trip() {
        let v = vec![0.0, 1.0, -0.5, 0.6875];
        let bytes = encode_vector(&v);
        let mut out = Vec::new();
        decode_vector(&bytes, &mut out);
        assert_eq!(out.len(), 4);
        assert!((out[3] - 0.6875).abs() < 1e-3);
    }

    // ---- Enrichment terms ---------------------------------------------------

    /// The texts of an enrichment test's files, by path: what `indexed_text`
    /// reads from disk in a real run.
    type Texts = std::cell::RefCell<HashMap<String, String>>;

    fn text_of(texts: &Texts) -> impl Fn(&RelPath, &str) -> Option<String> + '_ {
        |rel, _hash| texts.borrow().get(rel.as_str()).cloned()
    }

    /// Index `text` as one file whose paragraphs (split at a blank line) are
    /// its chunks, and remember the text for the column rewrites.
    fn put(store: &mut Store, texts: &Texts, rel: &str, text: &str) {
        let mut chunks = Vec::new();
        let mut start = 0;
        for part in text.split("\n\n") {
            chunks.push(Chunk {
                byte_start: start,
                byte_end: start + part.len(),
                line_start: 1,
                line_end: 1,
            });
            start += part.len() + 2;
        }
        store.put_file(&rec(rel, text), text, &chunks, &[]).unwrap();
        texts.borrow_mut().insert(rel.to_string(), text.to_string());
    }

    fn terms(chunk_text: &str, terms: &[&str]) -> enrich::TermsRow {
        enrich::TermsRow {
            hash: enrich::chunk_hash(chunk_text),
            terms: terms.iter().map(|t| t.to_string()).collect(),
        }
    }

    /// What a file's keyword column holds, as the store records it.
    fn column(store: &Store, rel: &str) -> String {
        store
            .conn
            .query_row(
                "SELECT e.col FROM enrich_files e JOIN files f ON f.id = e.file_id \
                 WHERE f.path = ?1",
                params![rel],
                |r| r.get(0),
            )
            .optional()
            .unwrap()
            .unwrap_or_default()
    }

    fn found(store: &Store, phrase: &str) -> Vec<String> {
        store
            .bm25(&format!("\"{phrase}\""), &Scope::All, 100)
            .unwrap()
            .into_iter()
            .map(|(rel, _)| rel.as_str().to_string())
            .collect()
    }

    fn ranked(store: &Store, expr: &str) -> Vec<(String, f32)> {
        store
            .bm25(expr, &Scope::All, 100)
            .unwrap()
            .into_iter()
            .map(|(rel, s)| (rel.as_str().to_string(), s))
            .collect()
    }

    /// Filler files, so a term kept by one file is under the share that the
    /// corpus-wide rule allows.
    fn fillers(store: &mut Store, texts: &Texts, n: usize) {
        for i in 0..n {
            put(
                store,
                texts,
                &format!("filler{i:02}.md"),
                &format!("lorem ipsum dolor {i}"),
            );
        }
    }

    #[test]
    fn imported_terms_find_the_file_whose_chunk_they_were_written_for() {
        let (_d, c) = corpus();
        let mut store = Store::open_write(&c, &meta()).unwrap();
        let texts = Texts::default();
        put(&mut store, &texts, "iss.md", "La ISS pasa a las nueve");
        put(&mut store, &texts, "other.md", "a walk along the river");
        fillers(&mut store, &texts, 20);
        assert!(found(&store, "station").is_empty());

        let fill = store
            .import_terms(
                &[terms(
                    "La ISS pasa a las nueve",
                    &["space station", "harbour"],
                )],
                &text_of(&texts),
            )
            .unwrap();
        assert_eq!(fill.rows_rewritten, 1, "{fill:?}");
        assert_eq!(fill.files_with_terms, 1, "{fill:?}");
        assert_eq!(fill.files_deferred, 0, "{fill:?}");
        assert_eq!(column(&store, "iss.md"), "space station\nharbour");
        assert_eq!(found(&store, "station"), ["iss.md"]);
        assert_eq!(found(&store, "space station"), ["iss.md"]);
        // The text and the path still match as before.
        assert_eq!(found(&store, "pasa"), ["iss.md"]);
        assert_eq!(found(&store, "river"), ["other.md"]);
        assert_eq!(store.enrichment_counts().unwrap(), (1, 1));
        assert!(store.fts_totals_ok().unwrap());
    }

    #[test]
    fn a_match_in_the_terms_counts_less_than_one_in_the_text() {
        let (_d, c) = corpus();
        let mut store = Store::open_write(&c, &meta()).unwrap();
        let texts = Texts::default();
        // Same length, so only the column the word sits in separates them.
        put(&mut store, &texts, "says.md", "the harbour called back");
        put(&mut store, &texts, "means.md", "the quayside called back");
        fillers(&mut store, &texts, 20);
        store
            .import_terms(
                &[terms("the quayside called back", &["harbour"])],
                &text_of(&texts),
            )
            .unwrap();
        let hits = ranked(&store, "\"harbour\"");
        assert_eq!(hits.len(), 2, "{hits:?}");
        assert_eq!(hits[0].0, "says.md", "{hits:?}");
        assert!(hits[0].1 > 2.0 * hits[1].1, "{hits:?}");
    }

    #[test]
    fn the_filter_keeps_long_terms_and_the_chunks_own_words_out_of_the_column() {
        let (_d, c) = corpus();
        let mut store = Store::open_write(&c, &meta()).unwrap();
        let texts = Texts::default();
        put(
            &mut store,
            &texts,
            "a.md",
            "tide tables printed\n\nthe harbour called",
        );
        fillers(&mut store, &texts, 20);
        store
            .import_terms(
                &[
                    terms(
                        "tide tables printed",
                        &[
                            "tide tables",
                            "harbour",
                            "one two three four",
                            "tabla mareas",
                        ],
                    ),
                    terms(
                        "the harbour called",
                        &["harbour", "quayside", "tide tables"],
                    ),
                ],
                &text_of(&texts),
            )
            .unwrap();
        // `tide tables` is a phrase of the first chunk and `harbour` a word of
        // the second: each is dropped for its own chunk only, and a term two
        // chunks give is there once.
        assert_eq!(
            column(&store, "a.md"),
            "harbour\ntabla mareas\nquayside\ntide tables"
        );
    }

    #[test]
    fn a_term_too_many_files_keep_is_dropped_until_the_corpus_grows() {
        let (_d, c) = corpus();
        let mut store = Store::open_write(&c, &meta()).unwrap();
        let texts = Texts::default();
        let mut rows = Vec::new();
        for i in 0..3 {
            let text = format!("subject number {i}");
            put(&mut store, &texts, &format!("s{i}.md"), &text);
            rows.push(enrich::TermsRow {
                hash: enrich::chunk_hash(&text),
                terms: vec!["shared".to_string(), format!("rare{i}")],
            });
        }
        fillers(&mut store, &texts, 37);
        // 40 files: a term may be kept by two of them, and three keep `shared`.
        store.import_terms(&rows, &text_of(&texts)).unwrap();
        assert_eq!(column(&store, "s0.md"), "rare0");
        assert_eq!(column(&store, "s2.md"), "rare2");
        assert!(found(&store, "shared").is_empty());
        assert_eq!(found(&store, "rare1"), ["s1.md"]);

        // 60 files: three of them is one in twenty, which is allowed. Nothing
        // about the three files changed, and their columns do.
        for i in 0..20 {
            put(
                &mut store,
                &texts,
                &format!("more{i:02}.md"),
                "sit amet consectetur",
            );
        }
        let fill = store.fill_enrichment(&text_of(&texts)).unwrap();
        assert_eq!(fill.rows_rewritten, 3, "{fill:?}");
        assert_eq!(column(&store, "s0.md"), "shared\nrare0");
        assert_eq!(found(&store, "shared"), ["s0.md", "s1.md", "s2.md"]);

        // And back: with a file gone the three are over the share again.
        store
            .remove_file(&RelPath::new(std::path::Path::new("more00.md")).unwrap())
            .unwrap();
        let fill = store.fill_enrichment(&text_of(&texts)).unwrap();
        assert_eq!(fill.rows_rewritten, 3, "{fill:?}");
        assert!(found(&store, "shared").is_empty());
        // A second pass finds nothing to do.
        let fill = store.fill_enrichment(&text_of(&texts)).unwrap();
        assert_eq!(fill.rows_rewritten, 0, "{fill:?}");
        assert!(store.fts_totals_ok().unwrap());
    }

    #[test]
    fn an_edited_chunk_loses_its_terms_and_an_unchanged_one_keeps_them() {
        let (_d, c) = corpus();
        let mut store = Store::open_write(&c, &meta()).unwrap();
        let texts = Texts::default();
        put(
            &mut store,
            &texts,
            "a.md",
            "La ISS pasa a las nueve\n\nthe second part",
        );
        fillers(&mut store, &texts, 20);
        let rows = [
            terms("La ISS pasa a las nueve", &["spacecraft"]),
            terms("the second part", &["sequel"]),
        ];
        store.import_terms(&rows, &text_of(&texts)).unwrap();
        assert_eq!(column(&store, "a.md"), "spacecraft\nsequel");

        // The first chunk is edited: its hash is new, so its terms no longer
        // apply. The second chunk's text is the same and keeps its term.
        put(
            &mut store,
            &texts,
            "a.md",
            "La ISS pasa a las diez\n\nthe second part",
        );
        store.fill_enrichment(&text_of(&texts)).unwrap();
        assert_eq!(column(&store, "a.md"), "sequel");
        assert!(found(&store, "spacecraft").is_empty());
        assert_eq!(found(&store, "sequel"), ["a.md"]);
        // The old terms stay stored, and come back with the old text, here
        // under another path.
        assert_eq!(store.enrichment_counts().unwrap().0, 2);
        put(&mut store, &texts, "moved/b.md", "La ISS pasa a las nueve");
        store.fill_enrichment(&text_of(&texts)).unwrap();
        assert_eq!(found(&store, "spacecraft"), ["moved/b.md"]);
        // Terms for the edited text arrive later and reach the file then.
        store
            .import_terms(
                &[terms("La ISS pasa a las diez", &["orbital"])],
                &text_of(&texts),
            )
            .unwrap();
        assert_eq!(column(&store, "a.md"), "orbital\nsequel");
    }

    #[test]
    fn a_removed_file_takes_its_column_and_leaves_its_terms_stored() {
        let (_d, c) = corpus();
        let mut store = Store::open_write(&c, &meta()).unwrap();
        let texts = Texts::default();
        put(&mut store, &texts, "gone.md", "La ISS pasa a las nueve");
        fillers(&mut store, &texts, 20);
        store
            .import_terms(
                &[terms("La ISS pasa a las nueve", &["spacecraft"])],
                &text_of(&texts),
            )
            .unwrap();
        assert_eq!(found(&store, "spacecraft"), ["gone.md"]);

        store
            .remove_file(&RelPath::new(std::path::Path::new("gone.md")).unwrap())
            .unwrap();
        let fill = store.fill_enrichment(&text_of(&texts)).unwrap();
        assert_eq!(fill.files_with_terms, 0, "{fill:?}");
        assert!(found(&store, "spacecraft").is_empty());
        // No chunk has that text now: the terms are a cache entry, in no column.
        assert_eq!(store.enrichment_counts().unwrap(), (1, 0));
        assert!(
            store
                .term_hashes()
                .unwrap()
                .contains(&enrich::chunk_hash("La ISS pasa a las nueve"))
        );
        assert!(store.fts_totals_ok().unwrap());
    }

    #[test]
    fn terms_for_a_text_no_chunk_has_reach_no_column() {
        let (_d, c) = corpus();
        let mut store = Store::open_write(&c, &meta()).unwrap();
        let texts = Texts::default();
        put(&mut store, &texts, "a.md", "plain text");
        let fill = store
            .import_terms(
                &[terms("a text that is nowhere", &["phantom"])],
                &text_of(&texts),
            )
            .unwrap();
        assert_eq!(fill.rows_rewritten, 0, "{fill:?}");
        assert!(found(&store, "phantom").is_empty());
        assert_eq!(store.enrichment_counts().unwrap(), (1, 0));
    }

    /// The same files and queries in an index that never had terms, one whose
    /// terms were imported and cleared, and a keyword table laid out and
    /// ranked the way the previous schema did it: the lists and the scores
    /// must be the same, so an index without terms ranks as it always has.
    #[test]
    fn without_terms_the_ranking_is_what_it_was_before_the_column_existed() {
        let docs: Vec<(String, String)> = (0..30)
            .map(|i| {
                let body = match i % 4 {
                    0 => "the river otter swims upstream past the mill",
                    1 => {
                        "otter otter otter and a long tail of other words in a longer file \
                          that goes on about the river bank and the weir"
                    }
                    2 => "a short note on the mill",
                    _ => "nothing of interest here at all",
                };
                (format!("notes/river{i:02}.md"), format!("{body} {i}"))
            })
            .collect();
        let queries = [
            "\"otter\"",
            "\"river\" OR \"mill\"",
            "\"river otter\" OR \"river\" OR \"otter\"",
            "\"notes\" OR \"weir\"",
            "\"river07\"",
        ];

        let (_d1, c1) = corpus();
        let mut never = Store::open_write(&c1, &meta()).unwrap();
        let texts = Texts::default();
        for (rel, text) in &docs {
            put(&mut never, &texts, rel, text);
        }

        let (_d2, c2) = corpus();
        let mut cleared = Store::open_write(&c2, &meta()).unwrap();
        for (rel, text) in &docs {
            put(&mut cleared, &texts, rel, text);
        }
        let rows: Vec<enrich::TermsRow> = docs
            .iter()
            .map(|(rel, text)| terms(text, &["waterway", "stream", &rel[6..13]]))
            .collect();
        cleared.import_terms(&rows, &text_of(&texts)).unwrap();
        assert_ne!(
            ranked(&cleared, "\"river07\" OR \"mill\""),
            ranked(&never, "\"river07\" OR \"mill\""),
            "the terms must have moved something, or this proves nothing"
        );
        let fill = cleared.clear_terms(&text_of(&texts)).unwrap();
        assert_eq!(fill.files_with_terms, 0, "{fill:?}");
        assert_eq!(cleared.enrichment_counts().unwrap(), (0, 0));

        // The previous schema's table and ranking, built by hand.
        let old = Connection::open_in_memory().unwrap();
        old.execute_batch(
            "CREATE VIRTUAL TABLE fts USING fts5(path, content, content = '', \
             contentless_delete = 1, tokenize = 'unicode61 remove_diacritics 0');",
        )
        .unwrap();
        for (i, (rel, text)) in docs.iter().enumerate() {
            old.execute(
                "INSERT INTO fts (rowid, path, content) VALUES (?1, ?2, ?3)",
                params![i as i64 + 1, rel, text],
            )
            .unwrap();
        }
        let old_ranked = |expr: &str| -> Vec<(String, f32)> {
            old.prepare(
                "SELECT rowid, bm25(fts, 0.5, 1.0) FROM fts WHERE fts MATCH ?1 ORDER BY 2 LIMIT 100",
            )
            .unwrap()
            .query_map(params![expr], |r| {
                Ok((
                    docs[r.get::<_, i64>(0)? as usize - 1].0.clone(),
                    -r.get::<_, f32>(1)?,
                ))
            })
            .unwrap()
            .collect::<rusqlite::Result<_>>()
            .unwrap()
        };

        for q in queries {
            let want = old_ranked(q);
            assert!(!want.is_empty(), "{q} must match something");
            assert_eq!(ranked(&never, q), want, "never had terms: {q}");
            assert_eq!(ranked(&cleared, q), want, "terms cleared: {q}");
        }
    }

    /// The 2.3.0 schema, as that release created it.
    const SCHEMA_V1: &str = "
PRAGMA journal_mode = WAL;
CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE files (
    id INTEGER PRIMARY KEY,
    path TEXT NOT NULL UNIQUE,
    hash TEXT NOT NULL,
    size INTEGER NOT NULL,
    mtime_ns INTEGER NOT NULL
);
CREATE TABLE chunks (
    id INTEGER PRIMARY KEY,
    file_id INTEGER NOT NULL REFERENCES files(id) ON DELETE CASCADE,
    ord INTEGER NOT NULL,
    byte_start INTEGER NOT NULL,
    byte_end INTEGER NOT NULL,
    line_start INTEGER NOT NULL,
    line_end INTEGER NOT NULL,
    vec BLOB
);
CREATE INDEX chunks_file ON chunks(file_id);
CREATE VIRTUAL TABLE fts USING fts5(
    path, content, content = '', contentless_delete = 1,
    tokenize = 'unicode61 remove_diacritics 0'
);
";

    /// An index as the previous schema wrote it, over real files in `dir`:
    /// one chunk and one vector per file.
    fn index_of_the_previous_schema(dir: &std::path::Path, c: &Corpus, files: &[(&str, &str)]) {
        std::fs::create_dir_all(c.index_dir()).unwrap();
        let conn = Connection::open(c.index_dir().join(DB_FILE)).unwrap();
        conn.execute_batch(SCHEMA_V1).unwrap();
        let m = meta();
        conn.execute(
            "INSERT INTO meta (key, value) VALUES ('schema_version', '1'), \
             ('model_alias', ?1), ('model_repo', ?2), ('dims', ?3), ('signature', ?4)",
            params![m.model_alias, m.model_repo, m.dims.to_string(), m.signature],
        )
        .unwrap();
        for (i, (rel, text)) in files.iter().enumerate() {
            std::fs::write(dir.join(rel), text).unwrap();
            let id = i as i64 + 1;
            conn.execute(
                "INSERT INTO files (id, path, hash, size, mtime_ns) VALUES (?1, ?2, ?3, ?4, 1)",
                params![
                    id,
                    rel,
                    blake3::hash(text.as_bytes()).to_hex().to_string(),
                    text.len() as i64
                ],
            )
            .unwrap();
            conn.execute(
                "INSERT INTO chunks (file_id, ord, byte_start, byte_end, line_start, line_end, vec) \
                 VALUES (?1, 0, 0, ?2, 1, 1, ?3)",
                params![id, text.len() as i64, encode_vector(&vec![0.25 + i as f32; 768])],
            )
            .unwrap();
            conn.execute(
                "INSERT INTO fts (rowid, path, content) VALUES (?1, ?2, ?3)",
                params![id, rel, text],
            )
            .unwrap();
        }
    }

    #[test]
    fn an_index_of_the_previous_schema_is_searched_as_it_is() {
        let (dir, c) = corpus();
        index_of_the_previous_schema(
            dir.path(),
            &c,
            &[
                ("a.md", "the river otter"),
                ("b.md", "the mill by the river"),
            ],
        );
        // A search never writes, so it must read the two-column table.
        let store = Store::open_read(&c).unwrap().unwrap();
        assert!(store.schema_is_older());
        let hits = ranked(&store, "\"river\" OR \"otter\"");
        assert_eq!(hits.len(), 2, "{hits:?}");
        assert_eq!(hits[0].0, "a.md");
        assert!(store.term_hashes().unwrap().is_empty());
        assert_eq!(store.enrichment_counts().unwrap(), (0, 0));
        assert_eq!(store.meta().unwrap().schema_version, 1);
    }

    #[test]
    fn opening_for_writing_upgrades_the_keyword_table_and_keeps_the_vectors() {
        let (dir, c) = corpus();
        // Enough files that one of them may keep a term of its own.
        let names: Vec<String> = (0..20).map(|i| format!("filler{i:02}.md")).collect();
        let mut files = vec![
            ("a.md", "the river otter"),
            ("b.md", "the mill by the river"),
            ("c.md", "an unrelated page"),
        ];
        files.extend(
            names
                .iter()
                .map(|name| (name.as_str(), "lorem ipsum dolor")),
        );
        index_of_the_previous_schema(dir.path(), &c, &files);
        let before = {
            let store = Store::open_read(&c).unwrap().unwrap();
            (
                ranked(&store, "\"river\" OR \"otter\" OR \"page\""),
                store.vectors(&Scope::All).unwrap().data,
            )
        };

        let mut store = Store::open_write(&c, &meta()).unwrap();
        assert!(store.keyword_index_upgraded());
        assert_eq!(store.meta().unwrap().schema_version, SCHEMA_VERSION);
        assert_eq!(store.files().unwrap().len(), files.len());
        // Same ranking and scores, and not one vector touched.
        assert_eq!(
            ranked(&store, "\"river\" OR \"otter\" OR \"page\""),
            before.0
        );
        assert_eq!(store.vectors(&Scope::All).unwrap().data, before.1);
        assert!(store.fts_totals_ok().unwrap());
        // The upgraded table takes terms.
        store
            .import_terms(&[terms("an unrelated page", &["leaflet"])], &|rel, hash| {
                indexed_text(&c, rel, hash)
            })
            .unwrap();
        assert_eq!(found(&store, "leaflet"), ["c.md"]);
        drop(store);
        // Once: the next open has nothing to upgrade.
        assert!(
            !Store::open_write(&c, &meta())
                .unwrap()
                .keyword_index_upgraded()
        );
    }

    #[test]
    fn the_upgrade_leaves_a_file_it_cannot_read_back_for_the_next_index_run() {
        let (dir, c) = corpus();
        index_of_the_previous_schema(
            dir.path(),
            &c,
            &[
                ("same.md", "the river otter"),
                ("edited.md", "the mill by the river"),
                ("gone.md", "an unrelated page"),
            ],
        );
        std::fs::write(dir.path().join("edited.md"), "something else now").unwrap();
        std::fs::remove_file(dir.path().join("gone.md")).unwrap();

        let store = Store::open_write(&c, &meta()).unwrap();
        assert!(store.keyword_index_upgraded());
        // A keyword row can only be written from the indexed bytes, so the
        // two files without them have none. Their chunks and vectors stay,
        // as they do for any file that waits for an index run, and neither
        // the hash nor the stat can match a file again: the next `--index`
        // reads them whatever the stat says.
        let files = store.files().unwrap();
        assert_eq!(files.len(), 3);
        assert_eq!(store.stats().unwrap().chunks, 3);
        assert_eq!(found(&store, "river"), ["same.md"]);
        assert!(found(&store, "unrelated").is_empty());
        for (rel, rec) in &files {
            let waits = rel.as_str() != "same.md";
            assert_eq!(rec.hash.is_empty(), waits, "{rel:?}");
            assert_eq!(rec.size == u64::MAX && rec.mtime_ns == -1, waits, "{rel:?}");
        }
    }

    #[test]
    fn a_file_that_changed_on_disk_keeps_its_column_until_it_is_indexed_again() {
        let (_d, c) = corpus();
        let mut store = Store::open_write(&c, &meta()).unwrap();
        let texts = Texts::default();
        put(&mut store, &texts, "a.md", "La ISS pasa a las nueve");
        put(&mut store, &texts, "b.md", "the harbour called");
        fillers(&mut store, &texts, 20);
        store
            .import_terms(
                &[terms("La ISS pasa a las nueve", &["spacecraft"])],
                &text_of(&texts),
            )
            .unwrap();
        // a.md is edited on disk and not indexed yet: its indexed text is
        // gone, so its keyword row cannot be written again.
        texts.borrow_mut().remove("a.md");
        let fill = store
            .import_terms(
                &[
                    terms("La ISS pasa a las nueve", &["orbital"]),
                    terms("the harbour called", &["quayside"]),
                ],
                &text_of(&texts),
            )
            .unwrap();
        assert_eq!(fill.files_deferred, 1, "{fill:?}");
        assert_eq!(column(&store, "a.md"), "spacecraft");
        assert_eq!(found(&store, "quayside"), ["b.md"]);
        // Indexing it again is what brings it in line.
        put(&mut store, &texts, "a.md", "La ISS pasa a las nueve");
        store.fill_enrichment(&text_of(&texts)).unwrap();
        assert_eq!(column(&store, "a.md"), "orbital");
    }

    #[test]
    fn rebuilding_the_keyword_index_keeps_the_columns() {
        let (_d, c) = corpus();
        let mut store = Store::open_write(&c, &meta()).unwrap();
        let texts = Texts::default();
        put(&mut store, &texts, "a.md", "La ISS pasa a las nueve");
        fillers(&mut store, &texts, 20);
        store
            .import_terms(
                &[terms("La ISS pasa a las nueve", &["spacecraft"])],
                &text_of(&texts),
            )
            .unwrap();
        let before = ranked(&store, "\"spacecraft\" OR \"lorem\"");
        let all: HashMap<RelPath, String> = texts
            .borrow()
            .iter()
            .map(|(rel, text)| {
                (
                    RelPath::new(std::path::Path::new(rel)).unwrap(),
                    text.clone(),
                )
            })
            .collect();
        store.rebuild_fts(&all).unwrap();
        assert_eq!(ranked(&store, "\"spacecraft\" OR \"lorem\""), before);
        assert_eq!(found(&store, "spacecraft"), ["a.md"]);
    }

    #[test]
    fn stored_terms_survive_into_a_new_index() {
        let (_d1, c1) = corpus();
        let mut old = Store::open_write(&c1, &meta()).unwrap();
        let texts = Texts::default();
        put(&mut old, &texts, "a.md", "La ISS pasa a las nueve");
        old.import_terms(
            &[terms("La ISS pasa a las nueve", &["spacecraft", "harbour"])],
            &text_of(&texts),
        )
        .unwrap();
        let carried = old.stored_terms().unwrap();
        assert_eq!(carried.len(), 1);

        let (_d2, c2) = corpus();
        let mut new = Store::open_write(&c2, &meta()).unwrap();
        new.restore_terms(&carried).unwrap();
        // A file written after the restore has its terms at once.
        put(&mut new, &texts, "a.md", "La ISS pasa a las nueve");
        assert_eq!(found(&new, "spacecraft"), ["a.md"]);
    }
}
