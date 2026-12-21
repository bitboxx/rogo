//! The index: one SQLite file, `.rogo/index.db`, in WAL mode.
//!
//! It replaces the old manifest, per-file sidecars, `vectors.cache` and tantivy
//! directory. Each file is written in one transaction, so a crash or a second
//! process can never see half a file, there are no orphans to clean and no
//! cache to invalidate. Readers never block the writer and the writer never
//! blocks readers; two writers queue on SQLite's own lock (`busy_timeout`).
//!
//! Search opens the store read-only. Only `--index`, `--add` and `--clean`
//! write it.

use crate::chunk::Chunk;
use crate::corpus::{Corpus, RelPath, Scope};
use anyhow::{Context, Result, anyhow, bail};
use rusqlite::{Connection, OpenFlags, OptionalExtension, TransactionBehavior, params};
use std::collections::HashMap;

pub const DB_FILE: &str = "index.db";
pub const SCHEMA_VERSION: i64 = 1;

/// The schema. `vocab` holds at most one row: the keyword index's term list
/// as `hints::Vocabulary` lays it out, and a stamp of the keyword index it was
/// read from. An index written before the table existed gains it, empty, the
/// next time it is opened for writing. `fts` is contentless: it holds the BM25 index but not the text,
/// which stays in the files. Its rowid is `files.id`. Columns are `path` then
/// `content`, and ranking is `bm25(fts, 0.5, 1.0)`: the path counts half, as in
/// the old engine. The tokenizer keeps diacritics, as tantivy's default did, so
// `cafe` does not match `café` and whole words still do not match compounds.
pub const SCHEMA: &str = "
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
CREATE VIRTUAL TABLE IF NOT EXISTS fts USING fts5(
    path, content, content = '', contentless_delete = 1,
    tokenize = 'unicode61 remove_diacritics 0'
);
CREATE TABLE IF NOT EXISTS vocab (
    id INTEGER PRIMARY KEY CHECK (id = 1),
    stamp BLOB NOT NULL,
    terms BLOB NOT NULL
);
";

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

#[derive(Debug)]
pub struct Store {
    conn: Connection,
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
        check_schema(&conn, corpus)?;
        Ok(Some(Store { conn }))
    }

    /// Open for writing, creating the file and schema when absent. A new index
    /// takes `meta`; an existing one must already carry the same signature,
    /// otherwise this fails with a message that names `--clean`.
    pub fn open_write(corpus: &Corpus, meta: &IndexMeta) -> Result<Store> {
        std::fs::create_dir_all(corpus.index_dir())?;
        let path = corpus.index_dir().join(DB_FILE);
        let conn = Connection::open(&path)?;
        conn.busy_timeout(std::time::Duration::from_secs(30))?;
        conn.pragma_update(None, "case_sensitive_like", true)?;
        // A journal-mode change wants the file to itself and does not honour
        // busy_timeout, so a second `--index` racing the first one's schema
        // creation sees BUSY from the batch. The batch is idempotent; retry
        // it until the other writer is done. Whether an index was there
        // before is read afterwards, for the same reason.
        schema_with_retry(&conn)?;
        check_schema(&conn, corpus)?;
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
        let store = Store { conn };
        if stored.is_none() {
            let IndexMeta {
                schema_version,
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
        tx.execute(
            "INSERT INTO fts (rowid, path, content) VALUES (?1, ?2, ?3)",
            params![id, file.rel.as_str(), text],
        )?;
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
        let mut sizes = [0u64; 2];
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
        Ok(record.len() >= 3 && record[0] == rows && record[1..3] == sizes)
    }

    /// Rebuild the BM25 index from `texts`, one per indexed file, in one
    /// transaction: chunks and vectors stay. Fails, changing nothing, when a
    /// file has no text.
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
            let mut insert =
                tx.prepare("INSERT INTO fts (rowid, path, content) VALUES (?1, ?2, ?3)")?;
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
        let base = "SELECT f.path, bm25(fts, 0.5, 1.0) FROM fts JOIN files f ON f.id = fts.rowid";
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

    /// How many files the index holds.
    pub fn file_count(&self) -> Result<usize> {
        let files: i64 = self
            .conn
            .query_row("SELECT count(*) FROM files", [], |r| r.get(0))?;
        Ok(files as usize)
    }

    /// How many files match one FTS5 MATCH expression.
    pub fn phrase_docs(&self, match_expr: &str) -> Result<u32> {
        let docs: i64 = self.conn.query_row(
            "SELECT count(*) FROM fts WHERE fts MATCH ?1",
            params![match_expr],
            |r| r.get(0),
        )?;
        Ok(docs as u32)
    }

    /// Every term of the keyword index with the number of files that hold it,
    /// read from the index itself. Slower than a search: FTS5 walks every
    /// term's whole posting list to count.
    pub fn vocabulary_rows(&self) -> Result<Vec<(String, u32)>> {
        vocabulary_rows(&self.conn)
    }

    /// The vocabulary `--index` stored, when it was made from the keyword
    /// index as it is now. `None` otherwise, and for an index written before
    /// one was kept.
    pub fn stored_vocabulary(&self) -> Result<Option<Vec<u8>>> {
        let table: i64 = self.conn.query_row(
            "SELECT count(*) FROM sqlite_master WHERE type = 'table' AND name = 'vocab'",
            [],
            |r| r.get(0),
        )?;
        if table == 0 {
            return Ok(None);
        }
        let row: Option<(Vec<u8>, Vec<u8>)> = self
            .conn
            .query_row("SELECT stamp, terms FROM vocab WHERE id = 1", [], |r| {
                Ok((r.get(0)?, r.get(1)?))
            })
            .optional()?;
        let Some((stamp, terms)) = row else {
            return Ok(None);
        };
        Ok((stamp == fts_stamp(&self.conn)?).then_some(terms))
    }

    /// Store the vocabulary again when the keyword index moved since the last
    /// copy, or there is none: `build` turns the index's terms into the bytes
    /// to keep. One transaction reads the stamp, the terms and writes both,
    /// so a copy can never carry the stamp of another state. Returns whether
    /// it wrote.
    pub fn refresh_vocabulary(
        &mut self,
        build: impl FnOnce(Vec<(String, u32)>) -> Vec<u8>,
    ) -> Result<bool> {
        let tx = self
            .conn
            .transaction_with_behavior(TransactionBehavior::Immediate)?;
        let stamp = fts_stamp(&tx)?;
        let stored: Option<Vec<u8>> = tx
            .query_row("SELECT stamp FROM vocab WHERE id = 1", [], |r| r.get(0))
            .optional()?;
        if stored.as_deref() == Some(stamp.as_slice()) {
            return Ok(false);
        }
        let terms = build(vocabulary_rows(&tx)?);
        tx.execute(
            "INSERT OR REPLACE INTO vocab (id, stamp, terms) VALUES (1, ?1, ?2)",
            params![stamp, terms],
        )?;
        tx.commit()?;
        Ok(true)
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

/// The keyword index's terms and document counts, through an `fts5vocab`
/// table. It lives in the temp schema, so a read-only connection can make it
/// and the index file is not touched.
fn vocabulary_rows(conn: &Connection) -> Result<Vec<(String, u32)>> {
    conn.execute_batch(
        "CREATE VIRTUAL TABLE IF NOT EXISTS temp.rogo_vocab USING fts5vocab(main, fts, row)",
    )?;
    let mut stmt = conn.prepare("SELECT term, doc FROM temp.rogo_vocab")?;
    let rows = stmt.query_map([], |r| Ok((r.get::<_, String>(0)?, r.get::<_, i64>(1)?)))?;
    let mut out = Vec::new();
    for row in rows {
        let (term, docs) = row?;
        out.push((term, docs as u32));
    }
    Ok(out)
}

/// What state the keyword index is in, as far as its terms go: a hash of the
/// two FTS5 records every write to it rewrites, the averages (row and token
/// totals) and the structure (which segments exist, with their write and
/// delete counters), and of the vocabulary's own format version.
fn fts_stamp(conn: &Connection) -> Result<Vec<u8>> {
    let mut hasher = blake3::Hasher::new();
    hasher.update(&crate::hints::VOCAB_FORMAT.to_le_bytes());
    let mut stmt =
        conn.prepare("SELECT id, block FROM fts_data WHERE id IN (1, 10) ORDER BY id")?;
    let mut rows = stmt.query([])?;
    while let Some(row) = rows.next()? {
        let id: i64 = row.get(0)?;
        let block: Vec<u8> = row.get(1)?;
        hasher.update(&id.to_le_bytes());
        hasher.update(&(block.len() as u64).to_le_bytes());
        hasher.update(&block);
    }
    Ok(hasher.finalize().as_bytes().to_vec())
}

/// `%` and `_` escaped for a `LIKE ... ESCAPE '\'` pattern.
fn escape_like(s: &str) -> String {
    s.replace('\\', "\\\\")
        .replace('%', "\\%")
        .replace('_', "\\_")
}

/// Refuse an index written by another schema version: its rows mean
/// something this build cannot know. An empty `meta` table is a first index
/// still in flight, not a foreign one. The message names the rebuild,
/// because there is no migration path.
fn check_schema(conn: &Connection, corpus: &Corpus) -> Result<()> {
    let rows: i64 = conn
        .query_row("SELECT count(*) FROM meta", [], |r| r.get(0))
        .context("ready check")?;
    if rows == 0 {
        return Ok(());
    }
    let stored: Option<i64> = conn
        .query_row(
            "SELECT value FROM meta WHERE key = 'schema_version'",
            [],
            |r| r.get::<_, String>(0),
        )
        .ok()
        .and_then(|v| v.parse().ok());
    if stored == Some(SCHEMA_VERSION) {
        return Ok(());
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
        match conn.execute_batch(SCHEMA) {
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
            setup.execute_batch(SCHEMA).unwrap();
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
            setup.execute_batch(SCHEMA).unwrap();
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
}
