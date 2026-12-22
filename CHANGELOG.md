# Changelog

All notable changes to this project will be documented in this file.

## Unreleased

### Added

- Enrichment terms for the keyword method. `--enrich-export` prints the chunks
  that have no terms as JSON lines (hash, path, text). A generator that you
  run yourself, for example a language model, writes search words for each:
  synonyms, translations, written-out abbreviations. `--enrich-import FILE`
  stores them by a hash of the chunk text, and `--enrich-clear` removes them.
  The terms go into a third keyword column that counts for a tenth of the
  text, after a filter: at most three words, not a phrase of the term's own
  chunk, and not carried by more than 5% of the files. `--lex` and `--hybrid`
  then find a file by a word it does not hold. rogo contains no generator and
  calls none, and an index without terms ranks exactly as before. See
  "Enrichment terms" in the README.
- `--status` and `--status-json` say for how many chunk texts terms are stored
  and how many files carry some (`enrichment.chunk_texts`, `enrichment.files`).

### Changed

- The index schema is version 2: the keyword table has a third column. The
  first `--index`, `--add` or `--enrich-import` on an index from 2.3.1 or
  earlier writes the keyword table again from the files, which takes seconds;
  chunks and vectors are kept and nothing is embedded again. The `--index`
  summary then ends in "keyword index rebuilt". A file that changed on disk
  since it was indexed has no keyword entry until an `--index` run, which
  reads it again whatever its size and time say; the semantic method finds
  it meanwhile. Searches read an index that is not upgraded yet. rogo 2.3.1
  and earlier refuse an upgraded index and name `--clean`, which would embed
  everything again: do not go back to an older rogo on an upgraded index
  without a copy of `.rogo/index.db`.

## 2.3.1 - 2026-12-22

### Fixed

- Embedding on the CPU ran on every logical core, efficiency cores included,
  and so did a single query. A decode waits at each step for its slowest
  thread, so on an Apple M1 Ultra (16 performance and 4 efficiency cores) a
  search with `ROGO_QUERY_DEVICE=cpu` took a median of 11.7 s instead of
  50 ms while other jobs ran. A query now decodes on at most 8 threads, and
  indexing uses the performance cores where the system names them (macOS on
  Apple silicon) and every logical core elsewhere. A 6-core, 12-thread Ryzen
  without a GPU indexes at the same rate as before and answers a search in
  21 ms instead of 24.
- `granite-gguf` and `bge-m3-gguf` pooled their vectors by the mean of all
  tokens. Both models pool by their first ([CLS]) token, as their model cards
  and GGUF files say. On `bench/multilingual`, rank 1 goes from 24/40 to 28/40
  for granite and from 31/40 to 34/40 for bge-m3, the numbers the README
  gives. An index built with either model before this fix has another
  signature: a search refuses it and names `rogo --index`, which rebuilds it.
  A model is now refused at load when its GGUF declares a pooling other than
  the one in rogo's registry.

### Documentation

- The README has a "System requirements" section: what the release binaries
  need to start, how much memory and disk rogo takes, and what indexing and
  search cost with and without a GPU, measured.

## 2.3.0 - 2026-12-22

### Added

- `--embed [--model ALIAS]`: in-process JSONL query/document vectors for
  external indexes. Emits a model signature and vector width first, applies
  role prompts in rogo, flushes each response, and continues after bad lines.
  Loads the model once, uses no index or query daemon, and exits 0 on stdin EOF.

### Fixed

- Keyword ranking decayed as files were re-indexed. The bundled SQLite (3.53.2)
  never took a replaced or removed file out of the FTS5 averages record of a
  contentless_delete table, so the row count and average length that BM25
  divides by grew with every re-index and long files stopped paying for their
  length. On one corpus of 1,941 files the record said 8,357 rows and 175M
  tokens instead of 4.4M, and the right file came first for 21 of 36 test
  questions instead of 27. rusqlite 0.44 bundles SQLite 3.55.0, which keeps the
  record right. `--index` and `--add` check the record against the rows and,
  when they disagree, rebuild the keyword index from the files once (about 2 s
  for 1,941 files, nothing re-embedded); the summary then ends in "keyword index
  rebuilt".
- Embedding no longer reserves logits for the whole vocabulary. llama.cpp
  allocated an output buffer the size of the vocabulary for every pooled
  embedding batch, so an embed process held 9.4 GB of physical memory after a
  full batch; it now holds 0.8 GB, with bit-identical vectors. The fix is in
  the llama.cpp bindings, which rogo takes from their repository until a
  release with it reaches crates.io: the release binaries and builds from a
  checkout have it, `cargo install rogo` does not yet.

### Changed

- Minimum supported Rust is 1.89 (rusqlite 0.44).
- Building from a checkout on Windows needs `git config --global core.longpaths true`
  once: a path in the llama.cpp sources is longer than 260 characters.

## 2.2.0 - 2026-11-03

### Changed

- The default `.rogoignore` that the first `--index` writes now also lists
  dependency directories: `node_modules/`, `bower_components/`,
  `jspm_packages/`, `.venv/`, `venv/`, `site-packages/`, `__pycache__/`,
  `.tox/` and `.nox/`. An existing `.rogoignore` is never rewritten; add the
  lines to it by hand.
- The chunker's token estimate counts digits, punctuation, whitespace runs
  and line breaks the way the tokenizer spends tokens on them, instead of a
  flat ~4.8 characters per token for Latin text. Tables, version lists,
  changelogs and data files tokenized at ~1-2 characters per token, so 11%
  of a notes vault's chunks and 3-6% of a node_modules tree and a
  virtualenv passed the model's 2,048-token context, and embed truncated
  them (the `truncated N of M inputs` warning). On the same corpora no chunk
  of the vault passes it now, and 5 of ~207,000 in the two dependency trees
  still do (tables of rare Unicode letters). Chunks get smaller in real
  tokens (the vault's average went from ~1,290 to ~860, about 1.5 times as
  many chunks for about the same tokens embedded).
- `CHUNKER_VERSION` is 3, so the next `--index` of an existing corpus
  rebuilds it once.

## 2.1.0 - 2026-10-20

ckq is now **rogo** (Latin "I ask"). Same engine, same index format, new
name everywhere: the package and binary, the on-disk names, the environment
variables, the URLs (`bitboxx/rogo`; the old ones redirect).

### Distribution

- On crates.io as `rogo` (with the helper crate `rogo-gpu`):
  `cargo install --locked rogo`.
- A Homebrew tap over the release binaries: `brew install bitboxx/tap/rogo`.
- Every release archive carries signed build provenance;
  `gh attestation verify <archive> --repo bitboxx/rogo` checks it.

### Renamed

- The package and binary `ckq` → `rogo`, the helper crate `ckq-gpu` → `rogo-gpu`.
- The index directory `.ckq` → `.rogo`, the ignore file `.ckqignore` →
  `.rogoignore` (flag `--no-rogoignore`), the cache `~/.cache/ckq` →
  `~/.cache/rogo` (models and daemon sockets, `rogo-<alias>-…`), the model
  check marker `<file>.ckq-verified` → `<file>.rogo-verified`.
- Every environment variable `CKQ_*` → `ROGO_*` (including the build-time
  `ROGO_EMBED_GGUF`, `ROGO_EMBED_ALIAS`).
- Release archives are `rogo-<version>-<target>`.

### Migration

1. `mv .ckq .rogo` in every directory you indexed.
2. `mv .ckqignore .rogoignore` wherever you have one.
3. `mv ~/.cache/ckq ~/.cache/rogo`.
4. Rename any `CKQ_*` variable you set to `ROGO_*` (`ROGO_IN_PROCESS`,
   `ROGO_DAEMON_IDLE_SECS`, `ROGO_DAEMON_TIMEOUT_SECS`,
   `ROGO_QUERY_DEVICE`, `ROGO_GGUF_FILE`, `ROGO_TIMING`).

An index moved this way needs no rebuild: the index signature does not
contain the name, and nothing else in the store ever did.

### Legacy handling

A command that finds no `.rogo` index but a `.ckq/index.db` fails with one
message naming the `mv` above; it never moves or writes anything itself.
Until `.ckqignore` is renamed, rogo keeps reading it — so results do not
change silently — and warns once on stderr; `--index` writes a default
`.rogoignore` only when neither file exists. A leftover `.ckq` directory is
skipped by the walker and left alone by `--clean`, exactly like a legacy
`.ck`. A model download that starts while `~/.cache/ckq/models` still
exists says once which `mv` would have skipped it.

## 2.0.0 - 2026-10-18

The rewrite, as one crate: a single `ckq` crate at the repository root replaces
the eight-crate ck workspace. Ten modules, one binary, the same CLI surface
(`--sem`, `--lex`, `--hybrid`, regex mode, `--json`/`--jsonl`).

### Added
- **One store: `.ckq/index.db`.** SQLite with WAL, a contentless FTS5 table
  for BM25 over file text and path, and f16 vectors in the same database. It
  replaces the old manifest plus per-file sidecars plus `vectors.cache` plus
  the tantivy index, one file to copy, back up or delete.
- **A query daemon.** `--sem` and `--hybrid` embed their query through a
  resident daemon (unix) instead of loading the model in every search process.
  The first search starts it (the same executable, hidden `--query-daemon`
  flag), it binds its socket before it loads the model, so two clients
  starting at once load it once, and it exits after `CKQ_DAEMON_IDLE_SECS`
  without a request (default 900) removing its socket. The socket is
  `~/.cache/ckq/sockets/ckq-<alias>-<16 hex of blake3 over the binary's path,
  size, mtime>.sock`, so a rebuilt binary never talks to a daemon running the
  code it replaced. The client sends the bare query text and the daemon calls
  `embed_query`, so the query prompt is still applied in exactly one place;
  the daemon's stderr goes to a log beside its socket. Indexing never uses
  the daemon, `CKQ_IN_PROCESS=1` skips it, and an unreachable or failing
  daemon falls back to in-process embedding with one warning. A warm
  `--hybrid` search over a 1,200-file corpus takes about 55 ms, against about
  0.2 s before (loading the model costs about 0.4 s per process otherwise).
- **Hybrid search, fused per file by CombMAX over weighted reciprocal ranks.**
  The lexical half is the same BM25 that `--lex` runs (the path scored at
  half weight), the two rankings are fused into one result per file, and a
  file keeps the better of its two `weight / (3 + rank)` scores while the
  other method adds 0.01 of itself to break near-ties. The constant is 3: at
  60 the top of each list was so flat that a file both methods ranked fifth
  outscores one a method ranks first. The lexical weight is 1.05 with
  `--term` and 0.15 without: a question is not the words its answer contains,
  and at full weight gemma-q4 dropped from 35 to 15 of 40 answers first on
  `bench/multilingual`. Summed RRF was measured against CombMAX on a
  48-question evaluation and lost at every k (3 to 60) and every lexical
  weight (0.4 to 2.0): 34 to 36 answers first against 37.
- **`--term`**, repeatable, gives the lexical method of `--lex` and `--hybrid`
  its own keywords in place of the query, each matched as a phrase. In
  `--hybrid` the query still drives the semantic method, so a question and
  the words a matching file would contain can be given separately.
- **`--json` and `--jsonl` report where each method ranked a hybrid result**,
  as `signals.lex_rank` and `signals.vec_rank`. A file both methods found is
  corroborated; when none is, the search may have missed.
- **Concurrent first `--index` runs succeed.** The journal-mode change in the
  schema batch is retried (it ignores `busy_timeout`), writes use IMMEDIATE
  transactions, and a reader requires a populated `meta` before it trusts the
  schema. 15/15 concurrent pairs succeed.
- **The query device defaults to GPU by measurement**: median of 10 cold
  `--sem` runs on `bench/multilingual` (Apple M1 Ultra), 0.41 s on GPU
  against 0.59 s on CPU. `CKQ_QUERY_DEVICE` overrides it.
- **Vulkan by default on Linux and Windows** (macOS stays on Metal). The GPU
  backend is a cargo default away from macOS, forwarded to `llama-cpp-2`
  through the tiny `gpu/` path crate because cargo cannot make a default
  feature platform-specific. The binary then needs a Vulkan loader at runtime
  (`libvulkan1` on Linux, which a GPU driver brings; `vulkan-1.dll` on
  Windows) and falls back to the CPU when a loader exists but no device does.
  `--no-default-features` builds CPU-only,
  `--no-default-features --features cuda` builds CUDA alone.
- **A one-file build: `embedded-model`.** The optional cargo feature builds
  one GGUF into the binary (`build.rs` reads `CKQ_EMBED_GGUF` and
  `CKQ_EMBED_ALIAS`, validates the alias against the registry and hashes the
  bytes; `scripts/build-onefile.sh <alias>` wraps it). The embedded alias
  becomes that build's default model, `--status` and `--version` name it, and
  the first use extracts it once to `~/.cache/ckq/models/embedded/`, so the
  single binary works offline on a fresh machine.
- **`--hidden`** includes dot-files and dot-directories in search and
  indexing; `--no-ignore` and `--no-ckqignore` turn each ignore file off.
- **`CKQ_TIMING=1`** prints one stderr line of where an index run spent its
  time: walking, reading and chunking, embedding.

### Changed
- **A document is its root-relative path (`RelPath`), everywhere.** Both
  ranked methods return it, fusion compares it, output prints it; the working
  directory never matters. The old engine's four disagreeing path forms are
  what broke hybrid fusion and cwd-independence; both hold by design now.
- **The on-disk names are ckq's own.** The index directory is `.ckq` (was
  `.ck`), the ignore file `.ckqignore` (was `.ckignore`, flag
  `--no-ckqignore`), and the cache root `~/.cache/ckq` for models and daemon
  sockets. No migration: the walker skips a legacy `.ck` so it is never
  indexed, a search that finds only a legacy `.ck/index.db` says the index
  moved to `.ckq` and names `ckq --index`, and `--clean` removes `.ckq` only,
  reporting a legacy `.ck` left in place.
- **Search never writes the index.** Only `--index`, `--add` and `--clean`
  do. A ranked search warns when files changed since the last index; after
  `--clean` it refuses and names `--index` instead of silently rebuilding.
- **The default model is `gemma-q4`** (EmbeddingGemma 300M, QAT Q4_0),
  queried with the task prompt its model card specifies. Granite was tried
  as the default on the way and stays in the registry under `granite-gguf`.
- **`--index` with no `--model` uses the index's own model**, not the
  registry default, so a plain re-index after editing a few files works. An
  explicit `--model` wins, and a different model than the index holds means a
  full rebuild, in the same run.
- **`--index` loads the model in the process that runs it** (the daemon is
  for queries) and skips a file whose size and mtime match the index without
  reading or hashing it, so keeping a corpus current stays cheap.
- **The embedder owns the model on one dedicated thread**
  (`LlamaContext` borrows the model and is `!Send`), applies the model's
  prompts in one place, and tears down in the order ggml requires (context
  before model, plus an `atexit` hook), without which ggml aborts at exit.

### Removed
- The eight crates (`ck-core`, `ck-models`, `ck-embed`, `ck-chunk`,
  `ck-index`, `ck-engine`, `ck-tui`, `ck-cli`) and everything only they
  needed: the old embedding daemon, the ONNX, fastembed and mixedbread
  backends (GGUF through llama.cpp only), the reranker (`--rerank-model`),
  tree-sitter chunker queries, the TUI, the MCP server, the VS Code
  extension, the docs site, npm packaging, PDF extraction, `--reindex`,
  `--switch-model` and `CK_INDEX_DIR`. Switching models is
  `ckq --index --model ALIAS`.
- crates.io and npm publishing: `Cargo.toml` is `publish = false` and a
  release is a tag that builds GitHub release binaries.

### Fixed
- **`ckq --index /dir` indexed the current directory.** A command flag takes
  no query, so a lone positional argument is its path; clap filed it under
  `pattern`, which made the command index `.`.
- **Audit, scope and paths: a search scoped to the index root canonicalized
  every indexed path**, twice, about 12 ms on a 1,100-file index; both passes
  now see that the root covers everything. Output paths print with forward
  slashes on every platform: on Windows text output said `.\a.md` and
  `--jsonl` carried backslash-escaped paths.
- **Audit, daemon timeout and weights checks.** The client times out a
  request (120 s, `CKQ_DAEMON_TIMEOUT_SECS`) and falls back to in-process
  embedding on any failure, so a daemon that accepted and went silent never
  hangs a search. The socket key and the index signature both track
  `CKQ_GGUF_FILE` (path, size, mtime), so a daemon holding one set of
  weights cannot answer queries for a file that replaced them, and a search
  refuses instead of mixing two models' vector spaces.
- **Audit, model hash checks.** Where the registry pins a blake3, the
  download is verified against it in one streaming pass, and a corrupted or
  rewritten file is an error naming the file. A passed pass leaves a marker
  beside the file holding size, mtime and hash, so hashing 278 MB (0.2 s) is
  not paid on every daemon start and index run; writing the file moves its
  mtime, so a rewrite is hashed again.
- **Audit, chunking of over-long lines.** A line longer than the model's
  context used to become one chunk over the limit and lose everything past it
  at embed time (minified JavaScript, an unwrapped pasted paragraph). Such a
  line is now split into fitting pieces, estimated at no more optimistic than
  2.5 characters per token, the rate minified code actually hits; the token
  estimate no longer undercounts emoji or the Arabic, Hebrew and Indic
  scripts; a markdown fence closes only with its own marker and length; and a
  lone CR counts as a line ending, so chunk spans, printed line numbers and
  grep agree. `CHUNKER_VERSION` enters the index signature at 2.
- **A model-switch rebuild failed on Windows** with a sharing violation: the
  read connection was still open when `clean` removed `.ckq`. The connection
  closes first; unix is unchanged.
- **An empty index no longer fails the second writer.** `open_read` treats an
  `index.db` with no schema yet, what another process's first still-running
  `--index` looks like, as no index, instead of dying with `no such table`.
- **Tests pinned against bugs v2 fixed by design**: the symlink-loop and cwd
  `known_bug_` tests dropped their prefixes; the hybrid one-entry-per-file
  bug is gone because fusion is keyed on `RelPath`.

An index built by an earlier version must be rebuilt: run `ckq --clean`, then
`ckq --index`.

## [0.7.11] - 2026-05-24

### Added
- **C language support** (#102 by @szavadsky): Full tree-sitter based semantic chunking for C files (.c, .h) — functions, structs, enums, unions, typedefs, macros. Includes C-specific post-processing: `suppress_contained_text_chunks` (removes redundant text chunks fully contained inside Class/Method/Function chunks) and namespace/breadcrumb-aware extraction.
- **C++ language support** (#102 by @szavadsky): Full tree-sitter based semantic chunking for .cpp/.cc/.cxx/.hpp/.h files — classes, structs, namespaces, templates, enums, unions. C++-specific `merge_cpp_template_prefix_chunks` joins the `template<...>` clause to the following definition. Namespace breadcrumb logic qualifies methods as `Namespace::Class::method` correctly. 7 dedicated unit tests for corner cases.
- **Markdown language support** (#104 by @szavadsky): Structure-aware chunking for Markdown files — headings, sections, fenced code blocks, lists, paragraphs. Markdown-specific `merge_small_chunks` post-processing avoids polluting the embedding index with near-empty atomic chunks (a Markdown file is often many tiny logical units).

### Fixed
- **Deploy Documentation to GitHub Pages workflow** (#135): the unbounded `vite: ">=6.4.2"` pnpm override added in 0.7.10's security fix pulled vite 8, which made esbuild an optional/separate install and broke vitepress 1.6.4's `transformWithEsbuild` call. Constrained to `^6.4.2` (stay in vite 6.x major). Same treatment for esbuild (`^0.25.0`). Docs deploy was failing on every push since 0.7.10.

## [0.7.10] - 2026-05-24

### Security
- **11 CodeQL alerts in ck-vscode/webview/main.js** (#133):
  - **XSS** in `updateResultCount` — was building HTML via template-literal interpolation + `innerHTML`. Rewritten with `createElement` + `textContent` + `appendChild`. Not exploitable in practice (inputs were typed numeric/boolean from JSON-RPC), but the safer construction removes any class of future regression.
  - **10× ReDoS** in the syntax-highlighter regexes (Python/Ruby/Shell/JSON/YAML quoted-string matchers). Classic `(?:\\.|[^"])*` overlap on long backslash runs. Fixed by changing `[^"]` to `[^"\\]` so backslash must lead an escape sequence.
- **4 npm transitive Dependabot alerts** (#133):
  - **ck-vscode**: `npm audit fix` cleared brace-expansion + underscore.
  - **docs-site**: vitepress 1.6.4 (latest stable) pins old vite/esbuild/rollup. Added pnpm overrides for `vite >=6.4.2` and `esbuild >=0.25.0`; `rollup >=4.59.0` resolved naturally via `pnpm update`.
- **4 Rust Dependabot alerts dismissed via API** with rationale:
  - rmcp DNS rebinding × 2 — we only compile `transport-io` (stdio), not the HTTP server transport.
  - rand custom-logger unsoundness — already on rand 0.8.6 (patched), no custom logger.
  - lru `IterMut` stacked borrows — we don't use `IterMut` anywhere.

### Technical
- **Pedantic clippy auto-fix cleanup** (#134): 27 files, mechanical `cargo clippy --fix` for `uninlined_format_args` (`format!("{}", x)` → `format!("{x}")`), `redundant_closure_for_method_calls`, `needless_raw_string_hashes`. No logic changes. Reduces incidental fmt drift on future PRs.

## [0.7.9] - 2026-05-24

### Changed
- **npm publish now uses Trusted Publishing (OIDC)** (#131). 0.7.8 failed to publish to npm because the classic token we'd issued didn't bypass 2FA. Switched to npm's recommended OIDC flow — GitHub mints a short-lived id-token per release run, npm validates it against the trusted-publisher config on the package. No long-lived secret stored anywhere. The tarball is now published with an SLSA provenance attestation that cryptographically ties it to this workflow run + commit. This is the first release where \`@beaconbay/ck-search\` actually lands on npm.

## [0.7.8] - 2026-05-24

### Added
- **npm distribution as `@beaconbay/ck-search`** (#117). Users without Rust installed can now `npm install -g @beaconbay/ck-search`. The postinstall script downloads the matching platform binary from the corresponding GitHub release (`ck-X.Y.Z-<target>.{tar.gz|zip}`) and a thin `cli/ck.js` wrapper spawns it with inherited stdio. `publish-npm` job added to release.yml; auto-stamps `package.json` version from `Cargo.toml` at publish time so maintainers only ever bump one file.

### Security
- **openssl 0.10.75 → 0.10.80** (#118). Picks up a buffer-overflow fix in `cipher_update_inplace` for AES key-wrap-with-padding (CVE-class).

### Changed
- **`@beaconbay/ck-search` requires Node.js ≥ 18** (#119). Bumped alongside the `tar` 6 → 7 upgrade (tar v7 dropped Node ≤ 17 support).
- **Cargo dependency-bump policy** (#118): `.github/dependabot.yml` now groups patch/minor cargo bumps into a single `cargo-safe` PR while routing `rmcp` and `ort` to their own `cargo-flagged` PRs. Stops repeats of the #115 situation where a major rmcp bump blocked a batch of safe patches from landing.

### Technical
- **Bulk dependency refresh** (#125 + #118): patch/minor bumps for anyhow, serde_json, tokio, clap, regex, blake3, memmap2, tracing-subscriber, rayon, tree-sitter-{rust,c-sharp,elixir}, fastembed 5.8 → 5.13, tempfile, ctrlc, uuid, once_cell, chrono, schemars, owo-colors, bytes, lz4_flex, openssl, quinn-proto, rand, rustls-webpki, time.
- **shlex 1.3 → 2.0** (#127). API-compatible for our usage; transitive deps still pull 1.3 via `cc`.
- **GitHub Actions**: `actions/checkout` v4 → v6, `github/codeql-action/upload-sarif` v3 → v4 (#120).
- **Dev deps**: `@types/vscode` 1.93 → 1.120 (#121), `vue` 3.5.22 → 3.5.34 in docs-site (#122).

## [0.7.7] - 2026-05-23

### Fixed
- **`cargo install ck-search` failed with 36 errors out of `ck-embed::mixedbread`** (#116, reported by @gianpaj). `cargo install` (without `--locked`) ignores `Cargo.lock` and re-solves from scratch; the workspace's `ort = "2.0.0-rc.11"` was a caret range that let cargo pick the newer `2.0.0-rc.12`. rc.12 made `SessionOptionsPointer: !Sync`, which removed `Send + Sync` from `ort::Error<SessionBuilder>` and broke every `?`-conversion into `anyhow::Error`. Pinned to `=2.0.0-rc.11` so any resolution path (locked or not) lands on the tested version. Upgrade to rc.12 will be evaluated in a follow-up.

## [0.7.6] - 2026-05-23

### Fixed
- **Scoped semantic search returned zero results** (#111). `semantic_search_v3` was computing the top-k from all chunks in the index *before* applying the requested path filter. With a whole-codebase index plus a narrow `path=` query, the global top-k could be entirely consumed by chunks outside the requested scope, leaving the path filter with nothing to keep. New `PathScope` enum filters at sidecar-collection time (also faster — no embedding loaded for out-of-scope chunks). Hoists the `canonicalize()` of the target path out of the per-result loop where it was running N times.
- **`oneshot` use-after-free race in `Receiver` drop** (#100, dependabot bump 0.1.11 → 0.1.13). Affects the in-process control-flow channels used internally.

### Security
- **MCP tool handlers escaped their working directory** (#112). Every MCP tool handler (semantic, lexical, regex, hybrid, index_status, reindex) accepted `request.path` verbatim with only an existence check. An agent connected over MCP could ask ck to index or semantically search any path readable on the host — `/etc`, another user's home, anywhere. `McpContext` stored a `cwd` but nothing enforced it. New `allowed_roots: Vec<PathBuf>` (canonical), defaults to `[canonical(cwd)]`, extensible via `CK_MCP_ALLOWED_ROOTS` env var (colon-separated). All 6 handlers now route `request.path` through `McpContext::resolve_request_path`, which canonicalizes and rejects paths outside the sandbox. Symlink-based escape is rejected post-canonicalization.

### Changed
- **MCP tool schemas compatible with Google Gemini API** (#106 by @gabriel-ecegi). Gemini's strict JSON Schema validator rejects union types like `{"type":["array","null"]}` in tool function declarations. The four request structs' `Option<Vec<String>>` fields (`include_patterns`, `exclude_patterns`) now use `#[schemars(with = "Vec<String>")]` so the published schema emits `{"type":"array"}`. Runtime behavior unchanged — serde still accepts missing/null.

### Technical
- **Release pipeline made fail-loud** (in 0.7.5's tail commits but worth repeating). `publish_crate`'s `cargo publish ... | tee` previously masked cargo's exit code via the pipeline; auth failures printed "Successfully published" and burned 10 min on a verify loop for a crate that never uploaded. Now uses `set -o pipefail` + upfront `CARGO_REGISTRY_TOKEN` presence check. `verify_crate` sends a `User-Agent` header (crates.io requires one; absence returned 403 and silently broke every prior release).
- **Dev-dep bumps** (#99): jws 3.2.2 → 3.2.3, qs 6.14.0 → 6.14.1, mdast-util-to-hast 13.2.0 → 13.2.1, preact (patch). Docs site + VSCode extension only.

## [0.7.5] - 2026-05-23

### Fixed
- **CI Test job (broken since 0.7.3)**: `cargo hack test --each-feature --workspace` now passes. Two `ck-engine` semantic `.ckignore` tests (`test_subdirectory_search_uses_parent_ckignore`, `test_multiple_ckignore_files_merge_correctly`) assumed the `fastembed` embedder was compiled in. Under permutations that disabled `fastembed`, `ck-embed::create_embedder_for_config` silently returned `DummyEmbedder` (zero vectors), every cosine similarity fell below the 0.1 threshold, and the tests panicked. Tests are now `#[cfg(feature = "fastembed")]`-gated.

### Technical
- **Consolidated release plumbing**: removed the duplicated `publish-crates` job from `ci.yaml` so `release.yml` is the sole publisher on tag push (no more race between two workflows competing for `cargo publish`).
- **Simplified version bumps**: intra-workspace dependencies (`ck-core`, `ck-models`, `ck-embed`, `ck-chunk`, `ck-ann`, `ck-index`, `ck-engine`, `ck-tui`) moved to `[workspace.dependencies]`. `ck-cli` now uses `version.workspace = true` like its peers. A version bump now touches one file (`Cargo.toml`) instead of nine.
- **Restored full crate publish set**: `ck-tui` was missing from `release.yml`'s `CRATES` list and was never published as part of a tagged release. Added.
- **CLAUDE.md**: updated release process docs to reflect the simpler bump workflow.

### Notes
- 0.7.3 and 0.7.4 are skipped on crates.io. 0.7.4 was partially published (only `ck-core` landed) due to the issues fixed here. 0.7.5 is the first clean release on top of the consolidated pipeline.

## [0.7.2] - 2026-01-24

### Added
- **Mixedbread model support**: First-class support for Mixedbread embedding and reranking models (PR #89 by @regenrek)
  - Embedding model: `mxbai-xsmall` (`mixedbread-ai/mxbai-embed-xsmall-v1`) - 384 dimensions, 4K context window
  - Reranker: `mxbai` (`mixedbread-ai/mxbai-rerank-xsmall-v1`) - Neural cross-encoder reranker
  - Fully local inference using ONNX Runtime with quantized models
  - Provider abstraction for clean model selection and routing
  - CLI support: `--model mxbai-xsmall` and `--rerank-model mxbai`
  - MCP server support for Mixedbread models in semantic/hybrid search tools
- **Dart language support**: Full tree-sitter based parsing for Dart files (PR #96 by @aboo)
  - Classes, methods, functions, getters/setters, constructors
  - Extension methods and mixins
- **Elixir language support**: Comprehensive Elixir/OTP parsing (PR #91 by @CamonZ)
  - Modules (`defmodule`), functions (`def`, `defp`), macros (`defmacro`, `defmacrop`)
  - Protocols, implementations, structs, exceptions
  - Module attributes (`@moduledoc`, `@doc`, `@spec`, `@type`, `@behaviour`)
  - Guards (`defguard`, `defguardp`)
- **VSCode extension improvements**: Better robustness and error handling (PR #74 by @runonthespot)
  - `--status-json` flag for structured CLI status output
  - `--` separator to prevent dash-prefixed queries from being parsed as flags
  - Dynamic .ckignore template fetched from backend
- **VitePress documentation site**: Comprehensive docs with navigation, search, and structure

### Fixed
- **Rust doc comments**: Doc comments (`///` and `/** */`) now correctly attach to their associated items instead of being separate chunks (PR #92 by @EduBalbino)
- **--no-ignore flag**: Now properly disables `.git/info/exclude` and global gitignore in addition to `.gitignore` (PR #93 by @lukeod)
- **regex_search ckignore**: `regex_search` now respects the `use_ckignore` option instead of always using .ckignore (PR #86 by @RX14)
- **Documentation link**: Fixed broken link to query-based chunking documentation (PR #78 by @transitive-bullshit)
- **Windows checksum format**: Fixed checksum file format for package manager compatibility on Windows (PR #98 by @fdr)

### Security
- **js-yaml update**: Bumped js-yaml from 4.1.0 to 4.1.1 to fix prototype pollution vulnerability (PR #88)

### Technical
- **ort 2.0.0-rc.11 compatibility**: Updated Mixedbread implementation for latest ONNX Runtime API
- **ndarray 0.17**: Upgraded ndarray for ort compatibility
- **SWE-bench framework**: Added benchmarks directory with SWE-bench evaluation framework

### Contributors
Thanks to the following contributors for this release:
- @regenrek (Kevin Kern) - Mixedbread model support
- @CamonZ (Rafael Simon Garcia) - Elixir language support
- @aboo - Dart language support
- @runonthespot - VSCode extension improvements
- @EduBalbino - Rust doc comments fix
- @lukeod - --no-ignore fix
- @RX14 (Stephanie Wilde-Hobbs) - regex_search ckignore fix
- @transitive-bullshit - Documentation link fix
- @fdr - Windows checksum fix

## [0.7.1] - 2025-11-05

### Fixed
- **Hierarchical .ckignore support**: Fixed MCP daemon subdirectory search failures and indexing performance issues by implementing proper hierarchical .ckignore file loading using WalkBuilder's custom ignore filename support (PR #84)
- **Subdirectory search**: MCP searches in subdirectories now correctly respect parent directories' .ckignore files, matching .gitignore behavior
- **Indexing performance**: Eliminated repeated indexing of ignored files, significantly improving indexing speed in large repositories

### Technical
- **FileCollectionOptions refactor**: Replaced parameter threading anti-pattern with unified config struct for cleaner architecture
- **WalkBuilder integration**: Configured with `.add_custom_ignore_filename(".ckignore")` for hierarchical ignore file support
- **CLI flag addition**: Added `--no-ckignore` flag to disable .ckignore support when needed
- **Test coverage**: Added regression test `test_subdirectory_search_uses_parent_ckignore` to prevent future regressions
- **Dependencies**: Bumped vite from 5.4.20 to 5.4.21 in docs-site (PR #82)

## [0.7.0] - 2025-10-13

### Added
- **Chunk-level incremental indexing**: Smart caching system that reuses embeddings for unchanged chunks, dramatically improving reindexing performance (80-90% cache hit rate for typical code changes)
- **Content-aware cache invalidation**: Hash-based invalidation using blake3(chunk_text + leading_trivia + trailing_trivia) ensures doc comment and whitespace changes properly invalidate cache
- **Model compatibility enforcement**: Prevents silent embedding corruption by validating model consistency across indexing operations with clear error messages and recovery guidance
- **Chunk hash versioning**: Manifest tracking of hash scheme version (v2) for future compatibility and reliable version detection

### Performance
- **Selective re-embedding**: Only changed chunks are re-embedded; unchanged chunks reuse cached embeddings from previous index
- **Cache hit validation**: Both hash match AND dimension match required before reusing cached embeddings
- **Typical performance**: For code changes affecting 10-20% of file chunks, 80-90% of embeddings are reused from cache

### Technical
- **Blake3 hashing**: Fast cryptographic hashing of chunk content including all trivia for reliable change detection
- **Sidecar-based cache**: Old sidecars loaded into memory to build chunk_hash → embedding cache for efficient lookup
- **Model validation**: Index operations validate embedding model matches existing index and return actionable errors on mismatch
- **Backward compatibility**: Existing manifests auto-upgrade to chunk_hash_version v2 on load
- **Comprehensive testing**: All 181 tests passing with full coverage of cache invalidation, model validation, and version tracking

## [0.6.0] - 2025-10-12

### Added
- **MCP Server**: Full Model Context Protocol implementation with stdio transport for AI agent integration
- **Pagination Support**: Cursor-based pagination for all search modes (page_size: 1-200, default: 50)
- **Session Management**: TTL-based session cleanup for paginated results with automatic expiration (60s)
- **MCP Search Tools**: `semantic_search`, `regex_search`, `hybrid_search`, `lexical_search` with unified interface
- **MCP Index Tools**: `index_status`, `reindex`, `health_check` for index management
- **CLI Heatmap Visualization**: Color-coded similarity scores with RGB gradient highlighting (red→yellow→green)
- **Enhanced Visual Output**: Unicode box drawing and sophisticated match highlighting in CLI
- **Near-Miss Tracking**: Track closest result below threshold for better search feedback
- **Fallback Strategies**: Automatic fallback from semantic to lexical search when embeddings unavailable
- **Graceful Error Handling**: Skip stale index entries when files no longer exist

### Fixed
- **Mixed Line Endings**: Proper handling of Unix (\n), Windows (\r\n), and Mac (\r) line endings
- **Span Validation**: Prevent invalid spans with zero line numbers using `Span::new()` validation
- **Streaming File Operations**: Memory-efficient line extraction without loading entire files
- **PDF Content Resolution**: Better content path resolution and caching for PDF files

### Technical
- **MCP Protocol**: Full implementation with tool discovery, validation, and error handling
- **Session Cleanup**: LRU-based eviction with periodic cleanup task (every 30s)
- **Streaming Reads**: Optimized `extract_lines_from_file()` for minimal memory footprint
- **SearchResults Enhancement**: Added `closest_below_threshold` field for improved UX
- **Comprehensive Testing**: 7 new MCP integration tests covering pagination, validation, and edge cases
- **Line Ending Support**: `split_lines_with_endings()` tracks exact byte lengths per line
- **TUI Refactoring**: Extracted TUI functionality into dedicated `ck-tui` crate (3,084 lines)
- **Modular Architecture**: Clean separation of TUI components with public API
- **Config Persistence**: TUI preferences saved to `~/.config/ck/tui.json`

### Breaking Changes
- **Span Construction**: Use `Span::new()` for validated construction instead of struct literals (backward compatible via `Span::new_unchecked()`)

## [0.5.3] - 2025-09-29

### Added
- **`.ckignore` file support**: Automatic creation of `.ckignore` file with sensible defaults for persistent exclusion patterns
- **Media file exclusions**: Images (png, jpg, gif, svg, etc.), videos (mp4, avi, mov, etc.), and audio files (mp3, wav, flac, etc.) excluded by default
- **Config file exclusions**: JSON and YAML files excluded from indexing by default to reduce noise in search results
- **`--no-ckignore` flag**: Option to bypass `.ckignore` patterns when needed
- **Persistent patterns**: Exclusion patterns persist across searches without needing command-line flags each time

### Fixed
- **Exclusion pattern persistence** (issue #67): Patterns now persist in `.ckignore` instead of requiring `--exclude` flags on every search
- **Media file indexing** (issue #66): Images, videos, and other binary files no longer indexed by default
- **Config file noise** (issue #27): JSON/YAML config files excluded to focus search on actual code

### Technical
- **Additive pattern merging**: `.gitignore` + `.ckignore` + CLI + defaults all merge together (not mutually exclusive)
- **Auto-creation on first index**: `.ckignore` created automatically at repository root during first indexing
- **Glob pattern syntax**: Uses same pattern syntax as `.gitignore` for familiarity
- **Comprehensive test coverage**: 4 new tests covering creation, parsing, and exclusion logic

## [0.4.7] - 2025-09-19

### Added
- **Model switching command**: New `--switch-model` flag for seamless embedding model transitions with intelligent rebuild detection
- **Force rebuild option**: `--force` flag for explicit index rebuilding when switching models
- **Model resolution system**: Smart model management that respects existing index configurations and provides clear conflict guidance
- **Enhanced status display**: Index status now shows which embedding model and dimensions are in use
- **Search model validation**: Prevents mixing embedding models during search operations with actionable error messages

### Fixed
- **Windows atomic writes**: Fixed critical Windows compatibility issue where index files could become corrupted during writes
- **Embedding dimension mismatches**: Comprehensive validation preventing crashes from mixed embedding models with clear user guidance
- **Model consistency**: Enforced consistent embedding model usage across index lifecycle (build, search, update)
- **Clippy compliance**: Resolved all compiler warnings to meet strict CI requirements

### Technical
- **Atomic file operations**: Uses `tempfile::NamedTempFile` for cross-platform atomic writes with proper sync guarantees
- **Model registry integration**: Centralized model management with alias support and dimension tracking
- **Enhanced error messages**: User-friendly error messages with exact commands to resolve issues (e.g., "run `ck --clean .` then rebuild")
- **Legacy code cleanup**: Removed 338 lines of unused ANN semantic search implementation
- **Interrupt handling**: Proper Ctrl+C handling during indexing with graceful cleanup

## [0.4.5] - 2025-09-13

### Added
- **Enhanced token-based chunking**: Implemented model-specific token-aware chunking using HuggingFace tokenizers for precise token counting instead of character estimation
- **Model-specific configurations**: Chunks now sized according to model capacity - 1024 tokens for large models (nomic/jina) vs 400 tokens for small models (bge-small)
- **Streamlined --inspect command**: Enhanced file inspection showing token counts per chunk, language detection, and clean visualization without visual noise
- **FastEmbed capacity utilization**: Configured FastEmbed to use full model capacity (8192 tokens for nomic/jina models vs previous 512 token truncation)
- **Indexing progress transparency**: Added model name and chunk configuration display during indexing operations

### Fixed
- **Token estimation accuracy**: Replaced rough character-based estimation with actual model tokenizers for precise chunking
- **Model capacity underutilization**: Fixed FastEmbed configuration to use full 8K context for large models instead of 512-token default
- **Clippy compliance**: Resolved all compiler warnings to meet CI/CD standards with `-D warnings` flag
- **Unused code cleanup**: Removed dead code and properly annotated intentional allowances for CI compliance

### Technical
- **HuggingFace tokenizer integration**: Added hf-hub and tokenizers dependencies for precise token counting
- **Model-aware chunking system**: `get_model_chunk_config()` function providing balanced precision vs context chunking strategy
- **Enhanced --inspect visualization**: Complete rewrite showing essential chunking information without progress bar clutter
- **Comprehensive quality checks**: All 88 tests passing with clippy compliance and code formatting standards

## [0.4.4] - 2025-09-13

### Fixed
- **`--add` command argument parsing**: Fixed issue where file paths were incorrectly parsed as pattern arguments, preventing single file additions to the index
- **Empty pattern behavior**: Empty regex patterns now match each line once (consistent with grep/ripgrep) instead of matching at every character position causing massive duplication

## [0.4.3] - 2025-09-13

### Added
- **Enhanced embedding models**: Added support for Nomic V1.5 (8192 tokens, 768 dimensions) and Jina Code (8192 tokens, code-specialized) models
- **Model selection**: New `--model` flag for choosing embedding model during indexing (`bge-small`, `nomic-v1.5`, `jina-code`)
- **Index-time model configuration**: Model selection is now properly configured at index creation time and stored in index manifest
- **Automatic model detection**: Search operations automatically use the model stored in the index manifest
- **Reranking support**: Added cross-encoder reranking with `--rerank` flag and `--rerank-model` option for improved search relevance
- **Striding for large chunks**: Implemented text striding with overlap for chunks exceeding model token limits
- **Token estimation**: Added token counting utilities to optimize chunk sizes for different models

### Fixed
- **Ctrl-C interrupt handling**: Fixed issue where indexing could not be properly cancelled - now uses `try_for_each` to stop all parallel workers immediately
- **Model compatibility checking**: Index operations now validate model compatibility and provide clear error messages for mismatches

### Technical
- **Model registry system**: New `ck-models` crate with centralized model configuration and limits
- **Index manifest enhancement**: Added `embedding_model` and `embedding_dimensions` fields to track model used for indexing
- **Backward compatibility**: Existing indexes without model metadata continue to work with default BGE model
- **Architecture fix**: Corrected design where model selection was incorrectly a search-time option instead of index-time configuration

### Documentation
- **README model guide**: Added comprehensive section explaining embedding model options and their trade-offs
- **CLI help improvements**: Enhanced help text with clear model selection examples and implications

## [0.4.2] - 2025-09-11

### Fixed
- **Hidden file indexing bug**: Fixed critical bug where hidden directories (especially `.git`) were being indexed despite exclusion patterns
- **Semantic search pollution**: Eliminated `.git` files appearing in semantic search results for unrelated queries
- **Index size reduction**: Significantly reduced index size by properly excluding hidden files and directories

### Technical
- **WalkBuilder configuration**: Changed `.hidden(false)` to `.hidden(true)` to respect hidden file conventions
- **Exclusion pattern enforcement**: Hidden file exclusion now takes precedence, preventing override patterns from being ignored
- **Performance improvement**: Reduced indexing time and storage by not processing `.git` and other hidden directories

## [0.4.1] - 2025-09-10

### Added
- **JSONL output format**: Stream-friendly `--jsonl` flag for AI agent workflows with structured output
- **No-snippet mode**: `--no-snippet` flag for metadata-only output to reduce bandwidth for agents
- **Agent documentation**: Comprehensive README section explaining JSONL benefits over traditional JSON
- **Agent examples**: Python code demonstrating stream processing patterns for AI workflows
- **UTF-8 warning suppression**: Eliminated noisy warnings for binary files in .git directories
- **JSONL output format**: Stream-friendly `--jsonl` flag for AI agent workflows with structured output
- **No-snippet mode**: `--no-snippet` flag for metadata-only output to reduce bandwidth for agents
- **Agent documentation**: Comprehensive README section explaining JSONL benefits over traditional JSON
- **Agent examples**: Python code demonstrating stream processing patterns for AI workflows
- **UTF-8 warning suppression**: Eliminated noisy warnings for binary files in .git directories

### Technical
- **JsonlSearchResult struct**: New agent-friendly output format with conversion methods
- **Extended SearchResult**: Added chunk_hash and index_epoch fields for future agent features
- **Comprehensive test coverage**: 4 new integration tests validating JSONL functionality
- **Updated help text**: Dedicated JSONL section explaining streaming benefits for agents
- **Phase 1 PRD**: Complete specification for agent-ready code navigation features

### Why JSONL for AI Agents?
- **Streaming friendly**: Process results as they arrive, no waiting for complete response
- **Memory efficient**: Parse one result at a time, not entire array into memory
- **Error resilient**: Malformed lines don't break entire response
- **Standard format**: Used by OpenAI, Anthropic, and modern ML pipelines

## [0.3.9] - 2025-09-10

### Added
- **Streaming producer-consumer indexing**: Implemented efficient streaming architecture for large-scale indexing operations
- **Memory-efficient processing**: Reduces memory footprint during indexing of large codebases
- **Performance optimization**: Better resource utilization through streaming data flow

### Technical
- **Producer-consumer pattern**: Separates file discovery from processing for better parallelization
- **Streaming integration**: Compatible with existing smart update and exclude pattern functionality

## [0.3.8] - 2025-09-09

### Added
- **Enhanced model caching documentation**: Updated README with comprehensive information about embedding model cache locations
- **Platform-specific cache paths**: Documented cache directories for Linux/macOS (`~/.cache/ck/models/`), Windows (`%LOCALAPPDATA%\ck\cache\models\`), and fallback locations
- **Model download transparency**: Clear documentation of where fastembed stores ONNX models when downloaded during indexing

### Fixed
- **Documentation accuracy**: Removed outdated `.fastembed_cache` references and provided correct cache path information
- **FAQ section**: Added frequently asked questions about embedding model storage and management

## [0.3.7] - 2025-09-08

### Improved
- **Smart binary detection**: Replaced restrictive extension-based file detection with ripgrep-style content analysis using NUL byte detection
- **Broader text file support**: Now automatically indexes log files (`.log`), config files (`.env`, `.conf`), and any other text format regardless of extension
- **Improved accuracy**: Files without extensions containing text content are now correctly detected and indexed
- **Binary file exclusion**: Files containing NUL bytes (executables, images, etc.) are correctly identified as binary and excluded from indexing
- **Performance**: Fast detection using only the first 8KB of file content, similar to ripgrep's approach

### Technical
- **Content-based detection**: `is_text_file()` function now reads file content instead of checking against a hardcoded extension allowlist
- **Test coverage**: Added comprehensive tests for binary detection with various file types and edge cases

## [0.3.6] - 2025-09-08

### Fixed
- **Exclude patterns functionality**: Fixed critical bug where `--exclude` patterns were completely ignored during indexing operations
- **Directory exclusion**: `--exclude "node_modules"` and similar patterns now work correctly to exclude directories and files
- **Pattern matching**: Added support for gitignore-style glob patterns using ripgrep's `OverrideBuilder` for consistent, performant exclusion
- **Multiple exclusions**: Fixed support for multiple `--exclude` flags (e.g., `--exclude "node_modules" --exclude "*.log"`)

### Technical
- **ripgrep alignment**: Leveraged the `ignore` crate's `OverrideBuilder` for exclude pattern matching, aligning with ripgrep's proven approach
- **Streaming integration**: Exclude patterns now work correctly with the new streaming indexing architecture
- **API consistency**: Updated all indexing functions (`index_directory`, `smart_update_index`, etc.) to support exclude patterns

## [0.3.5] - 2025-09-07

### Added
- **Git integration**: Added support for respecting `.gitignore` files during search and indexing operations
- **Ignore control flag**: Added `--no-ignore` flag to disable gitignore support when needed
- **Clean implementation**: Uses the `ignore` crate for proper gitignore parsing and directory traversal

### Fixed
- **UTF-8 boundary panic**: Fixed panic when truncating text containing emojis or multi-byte UTF-8 characters in preview display

## [0.3.1] - 2025-09-06

### Improved
- **Enhanced UX for semantic search**: Added intelligent defaults (topk=10, threshold=0.6) for semantic search to reduce cognitive load
- **Better CLI discoverability**: Added `--limit` as intuitive alias for `--topk` flag
- **Improved help documentation**: Clear signposting of relevant flags with aligned messaging across examples and descriptions  
- **Informational output**: Semantic search now shows current parameters (e.g., "ℹ Semantic search: top 10 results, threshold ≥0.6")
- **Consistent flag documentation**: Help text now clearly shows defaults and relationships between flags

## [0.3.0] - 2025-09-06

### Fixed
- **Hybrid search indexing consistency**: Fixed hybrid search to use the same efficient v3 semantic indexing as semantic search mode, eliminating redundant index rebuilds and improving performance consistency
- **Directory validation**: Fixed issue where searching non-existent directories would silently fall back to parent directory indexes instead of showing clear error messages
- **Output stream separation**: All progress indicators and status messages now correctly output to stderr instead of stdout, ensuring clean output for piping and scripts
- **NaN sort handling**: Fixed edge cases with NaN values in similarity scoring that could cause inconsistent results

### Added
- **File listing flags**: Added grep-compatible `-l/--files-with-matches` and `-L/--files-without-matches` flags for listing filenames only
- **Enhanced visual output**: Implemented sophisticated match highlighting with color-coded similarity heatmaps using RGB gradients
- **Better user experience**: Added "No matches found" message to stderr when no results are found, improving clarity for users
- **Improved error handling**: Enhanced directory traversal error handling and graceful degradation for individual file failures
- **Incremental indexing**: Smart hash-based index updates that only reprocess changed files, dramatically improving index update performance

### Improved  
- **Indexing strategy optimization**: Smart embedding computation that only processes embeddings when needed for semantic/hybrid search, dramatically improving performance for regex-only workflows
- **Semantic search v3**: New implementation using pre-computed embeddings from sidecar files with span-based content extraction
- **Test infrastructure**: Enhanced integration tests with better binary path resolution and more resilient semantic search testing
- **Code quality**: Removed unused code, fixed compiler warnings, and improved error messaging throughout the codebase

## [0.2.0] - 2025-08-30

### Added
- Major improvements to CLI functionality
- Full-section feature implementation (`--full-section` flag)
- Comprehensive testing suite (40+ tests)
- Smart exclusion patterns for Python virtual environments and build artifacts
- Installation script with PATH setup (`install.sh`)

### Fixed
- CLI flag conflict: changed `-h` to `--no-filename` to avoid help conflict
- Proper handling of files with no filename
- File exclusion functionality during index creation
- Enhanced semantic search to return complete code sections

### Improved
- Updated documentation (README.md, PRD.txt) to reflect current implementation status
- Marked milestones M0-M5 as completed in project roadmap

## [0.1.0] - Initial Release

### Added
- Initial version of ck project with core functionality
- Drop-in grep compatibility with semantic search capabilities
- Basic regex, semantic, lexical, and hybrid search modes
- JSON output format for agent-friendly integration
- File indexing and sidecar management system