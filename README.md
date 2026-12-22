# rogo

rogo is a command-line search engine for a folder of text notes. It builds one
local index of a directory tree and answers three kinds of query over it:
plain regex (grep-style, no index needed), lexical ranking (BM25 over file
text and path), and semantic ranking (embedding similarity), plus a hybrid
mode that fuses the two ranked lists. A document in one language can be found
with a query in another.

## System requirements

| | |
|---|---|
| System | macOS 11 or later. Linux on x86_64 or aarch64 with glibc 2.39 or later (Ubuntu 24.04, Debian 13, Fedora 40). Windows on x86_64. |
| Memory | 1 GB free. Indexing peaks at 0.65 GB and the query daemon holds 0.4 GB. |
| Disk | 16 to 54 MB for the binary, 278 MB for the default model, and an index about as large as the indexed text. |
| GPU | Optional. It shortens the first index a lot; search does not need it. |
| Network | Only to download the model on first use. |

The Linux and Windows binaries from the releases page are built with Vulkan
and need a Vulkan loader to start, `libvulkan.so.1` on Linux and
`vulkan-1.dll` on Windows. Any GPU driver installs one. A machine with a
loader but no usable GPU falls back to the CPU on its own. A machine with no
Vulkan loader at all cannot run these binaries; build from source with
`--no-default-features` for a CPU-only binary. The Linux binaries also load
`libgomp.so.1` and `libstdc++.so.6`; on Debian and Ubuntu the three packages
are `libvulkan1`, `libgomp1` and `libstdc++6`. They are built on Ubuntu 24.04,
which is where the glibc floor comes from; on an older Linux, build from
source. The Windows binary also loads `MSVCP140.dll`, `VCRUNTIME140.dll` and
`VCOMP140.dll`, which the Microsoft Visual C++ Redistributable installs. macOS
needs nothing beyond the system and uses the GPU through Metal.

What to expect with the default model, measured in December 2026 on notes
built from `bench/multilingual`: Markdown in five languages, 8 KB and 2.7
chunks per note on average.

| | Apple M1 Ultra, GPU | Ryzen 5 PRO 4650G, 6 cores, no GPU |
|---|---:|---:|
| Indexing rate | 36 chunks/s | 2.0 chunks/s |
| First index of 1,000 notes | 1.2 min | 23 min |
| First index of 10,000 notes | 12 min | 3.8 h |
| Memory at the peak of indexing | 0.65 GB | 0.63 GB |
| First search of a session | 0.33 s | 0.34 s |
| Later searches, `--hybrid` | 37 ms | 39 ms |
| Memory of the query daemon | 0.43 GB | 0.41 GB |

- The Mac indexed 3,000 notes (7,884 chunks) and the Ryzen 500 notes (1,352
  chunks), one run each; the rows for 1,000 and 10,000 notes are scaled from
  those runs. Search times are the median of 120 searches on the index of
  1,352 chunks.
- Only the first index embeds every file. A later `--index` embeds the files
  that changed.
- Without a GPU the rate follows the cores: 0.7 chunks/s on two cores of the
  same Ryzen and 1.3 on four. A Raspberry Pi 5 (4 cores), on a sample of 25
  chunks, indexed 0.25 chunks/s, which is 3 hours for 1,000 of these notes,
  and answered a later search in 0.12 s.
- 0.28 GB of each memory figure is the model file, mapped from disk:
  processes share it and the system can drop it. On the Ryzen, under a limit
  of 0.4 GB with no swap, an index of 25 chunks still completed, 8% slower;
  under 0.27 GB the system stopped it. Search kept its speed down to 0.2 GB.
  Indexing also holds the text of the files it embeds in that run.
- The index takes 3.4 to 3.8 KB per chunk, 9 to 10 MB per 1,000 of these
  notes, in `.rogo` inside the indexed directory. The model is cached in
  `~/.cache/rogo/models`.
- A search reads every vector, so its time grows with the index: 25 ms at 40
  chunks, 37 ms at 1,352 and 82 ms at 7,884 on the Mac.

The generator behind [enrichment terms](#enrichment-terms) is a program that
you bring. Its needs are its own; rogo needs none of them.

## Install

With Homebrew, on macOS or Linux:

```bash
brew install bitboxx/tap/rogo
```

With a Rust toolchain:

```bash
cargo install --locked rogo
```

Or download an archive from the [releases page](https://github.com/bitboxx/rogo/releases)
and put the `rogo` binary on your `PATH`:

| Platform | Archive |
|---|---|
| Linux x86_64 | `rogo-2.2.0-x86_64-unknown-linux-gnu.tar.gz` |
| Linux aarch64 | `rogo-2.2.0-aarch64-unknown-linux-gnu.tar.gz` |
| macOS x86_64 | `rogo-2.2.0-x86_64-apple-darwin.tar.gz` |
| macOS aarch64 | `rogo-2.2.0-aarch64-apple-darwin.tar.gz` |
| Windows x86_64 | `rogo-2.2.0-x86_64-pc-windows-msvc.zip` |

Check the download against the `.sha256` file beside it (or the combined
`SHA256SUMS` file):

```bash
shasum -a 256 -c rogo-2.2.0-aarch64-apple-darwin.tar.gz.sha256
```

On Windows, `CertUtil -hashfile rogo-2.2.0-x86_64-pc-windows-msvc.zip SHA256`
prints the same hash.

Each archive from 2.1.0 on also carries signed build provenance. With the
GitHub CLI, this checks that the archive came from the release workflow of
this repository:

```bash
gh attestation verify rogo-2.2.0-aarch64-apple-darwin.tar.gz --repo bitboxx/rogo
```

On macOS a binary downloaded with a browser is quarantined: run
`xattr -d com.apple.quarantine rogo` once before the first start. Homebrew and
cargo installs need no such step. What the binaries need to run is under
[System requirements](#system-requirements).

To build from source, the cargo features:

- `vulkan`: GPU through Vulkan, the default on Linux and Windows. Building it
  needs the Vulkan headers and loader, `glslc` and SPIRV-Headers
  (`libvulkan-dev glslc spirv-headers` on Ubuntu; the LunarG SDK with
  `VULKAN_SDK` set on Windows). macOS always builds on Metal and ignores the
  feature.
- `cuda`: GPU through CUDA instead. `--no-default-features --features cuda`
  builds CUDA alone, which needs the CUDA toolkit at build time and an NVIDIA
  driver at runtime. `--features cuda` by itself keeps Vulkan as well.
- `--no-default-features`: CPU only, no Vulkan build dependencies.
- `embedded-model`: build one GGUF into the binary so a single file works
  offline on a fresh machine. `scripts/build-onefile.sh <alias>` wraps it; the
  model must already be in the cache.

```bash
git clone https://github.com/bitboxx/rogo
cd rogo
cargo build --release --locked
```

The binary is `target/release/rogo`.

On Windows, run `git config --global core.longpaths true` once before the
build. The llama.cpp bindings come from a git revision for now, so cargo
checks out the whole llama.cpp tree, and that tree holds paths longer than
the 260 characters Windows allows by default.

## First use

Run `rogo --index` in the directory you want to search:

```bash
cd ~/notes
rogo --index
```

The first run downloads the default embedding model (gemma-q4, about 280 MB)
into `~/.cache/rogo/models` and then embeds every text file. Later runs only
read files whose size or modification time changed. Regex search needs no
model and no index.

The first `--index` also writes a `.rogoignore` file with default patterns
(images, video, archives, databases, and dependency directories such as
`node_modules`, `.venv` and `site-packages`) when the directory has none. It uses
gitignore syntax, and `.gitignore` and `.ignore` apply too. A leftover `.ck`
directory from the old ck engine is never read or written; `--clean` removes
`.rogo` only.

## Search modes

One mode flag picks the method:

```bash
rogo 'coarse grind'                  # regex mode (the default), like grep
rogo --lex how to store coffee       # BM25 over file text and path
rogo --sem 咖啡豆怎么保存            # embedding similarity
rogo --hybrid --term 'coffee beans' 'how to keep beans fresh'   # both, fused
```

`--hybrid` fuses the lexical and semantic rankings into one list, one result
per file. `--term` (repeatable) gives the lexical method of `--lex` and
`--hybrid` an exact phrase in place of the query; in `--hybrid` the query
still drives the semantic method.

Flags for the ranked modes:

- `--topk N` (alias `--limit`): number of results, 10 by default.
- `--threshold F`: minimum semantic score, -1.0 to 1.0. Default: the model's
  own value, since scores are not comparable across models.
- `--scores`: show scores in text output.
- `--jsonl`, `--json`, `--no-snippet`: output format, see below.

Regex mode takes the grep flags:

```bash
rogo -n -i -w -F -l -C 2 'grind size'
```

`-n` line numbers, `-i` ignore case, `-w` whole words, `-F` fixed strings
instead of a regex, `-l` file names only, `-C N` context lines. `--regex`
selects this mode explicitly. `--topk` limits matches here too, and `-r` is
accepted and does nothing (directories are always searched recursively).
Flags that do nothing in the chosen mode draw one warning on stderr.

Both modes take `--hidden` (include dot-files), `--no-ignore` (do not read
`.gitignore`), `--no-rogoignore` (do not read `.rogoignore`) and `-q` (no
progress or banners on stderr). A search takes the paths to search as
arguments after the query; the default is the current directory, and a
subdirectory or single file searches within the index of the tree above it.

## Embedding mode

`rogo --embed [--model ALIAS]` loads one model in the process (default:
gemma-q4), without an index or query daemon. It reads JSON lines from stdin
and writes JSON lines to stdout. The first output is
`{"signature":"<models::signature>","dims":768}` (width depends on the model).
Compare vectors only when both signature and width match.

Each input line is `{"role":"query","texts":["how to keep beans fresh"]}`
or `{"role":"document","texts":["Keep beans in an airtight container."]}`.
The response is `{"vectors":[[...]]}`, one unit vector per text, in input
order. rogo applies the model's role prompt; callers send bare text.
Documents use the existing batch embedder; queries use its single-query
context. No chunking is performed; the embedder's context limit still applies.

Every response is flushed immediately. A malformed line or embedding failure
returns `{"error":"..."}` for that line and processing continues. Empty
`texts` returns `{"vectors":[]}`. Closing stdin exits 0; startup and I/O
failures exit nonzero. Diagnostics stay on stderr.

## JSONL output

`--jsonl` prints one JSON object per result:

```json
{"path": "./recipes/coffee.md", "span": {"byte_start": 41, "byte_end": 49, "line_start": 3, "line_end": 3}, "language": "markdown", "snippet": "Keep beans in an airtight container...", "score": 0.688, "signals": {"lex_rank": 1, "vec_rank": 2, "rrf_score": 0.41}}
```

- `path`: the file as you named it on the command line, with `/` separators.
- `span`: the byte and line range of the best-matching chunk, or of the
  matching line in regex mode.
- `language`: `markdown`, `text`, `rust`, and so on.
- `snippet`: the text of the span. Absent with `--no-snippet`.
- `score`: the semantic score, or 1.0 in regex mode.
- `signals`: hybrid results only. `lex_rank` and `vec_rank` say where each
  method ranked the file (`null` when a method did not find it);
  `rrf_score` is the fused score.

`--json` prints the same results under the old engine's field names (`file`,
`lang`, `preview`, `model`), one object per line, for scripts that read the
old format.

## Keeping the index current

`--index` is the only command that builds the index (`--add` and `--clean`
also write it; a search never does). A ranked search checks the tree first
and prints one warning when files were added, changed or deleted since the
last index:

```text
rogo: warning: index is stale (3 files added, changed or gone); run `rogo --index`
```

- `rogo --index [DIR]`: bring the index in line with the files on disk.
- `rogo --add FILE`: index or re-index one file.
- `rogo --status [DIR]`: what is indexed and with which model. `--status-verbose`
  adds sizes, `--status-json` prints JSON to stdout.
- `rogo --clean [DIR]`: remove the index.
- `rogo --clean-orphans [DIR]`: accepted for compatibility; the store cannot
  hold orphans, so this just runs an index update.

An index written by rogo 2.3.0 or earlier is upgraded by the first command
that writes it, best an `--index`: the keyword table is written again from
the files, which takes seconds, and nothing is embedded again. Searches read
such an index before it is upgraded. An older rogo refuses an upgraded one.

Each model's vectors live in their own space, so the index records a
signature of the model, its prompts, its pooling and the chunker version.
`rogo --index --model ALIAS` switches models and rebuilds the whole index; a
search against an index whose signature does not match the binary's current
settings refuses and names `rogo --index`. The default model is `gemma-q4`,
or the index's own model when one exists.

## Enrichment terms

The keyword method finds a file only by a word the file holds. A note that
says "ISS" is not found by "space station", and a Spanish note is not found by
an English word. Enrichment terms close part of that gap: for each chunk, a
generator that you run yourself (a language model, a thesaurus, a script)
writes the words a searcher could type that the text lacks, and rogo matches
them in a third keyword column that counts for a tenth of the text. rogo
holds no generator and calls none.

```bash
rogo --enrich-export > todo.jsonl          # the chunks that have no terms yet
your-generator < todo.jsonl > terms.jsonl  # anything that writes the rows below
rogo --enrich-import terms.jsonl           # store them and fill the keyword index
```

`--enrich-export [DIR]` prints one line per chunk text that has no terms:

```json
{"hash": "e2b42fc4583124f8bf536116d7a264c1", "path": "sky/iss.md", "text": "La ISS pasa sobre Madrid a las nueve. Ana prepara el telescopio."}
```

`--enrich-import FILE [DIR]` (`-` reads stdin) takes one line per chunk text:

```json
{"hash": "e2b42fc4583124f8bf536116d7a264c1", "terms": ["space station", "observatory", "low orbit"]}
```

`terms` is an array, or one string with the terms separated by commas,
semicolons or line ends, the way a model writes them. Other fields are
ignored. An empty list is an answer too: that chunk is not exported again. A
hash given twice takes the later terms, and a bad line fails the whole file
by its number before anything is stored.

- **The key is the text.** `hash` is BLAKE2b with a 16-byte digest over the
  chunk's UTF-8 bytes, in hex: `hashlib.blake2b(text.encode(),
  digest_size=16).hexdigest()` in Python. An unchanged chunk keeps its terms
  when its file moves or other parts of the file change. An edited chunk has
  none until the generator ran again, and is found as before in the meantime.
  Terms for a text that no chunk has now stay stored and reach no file. They
  survive a rebuild of the index for another model; `--clean` removes them
  with the index, so keep the generator's output if it was expensive to make.
- **What reaches the column.** Terms are lowercased and cut into words at
  anything that is not a letter or a digit. A term of more than three words
  (or 48 characters) is dropped, so is a term that is a phrase of its own
  chunk, and so is a term that more than 5% of the files would carry. The
  last rule looks at the whole corpus, so rogo applies it again at the end of
  every `--index`, `--add` and `--enrich-import`.
- **Without terms nothing changes.** An index with no terms ranks exactly as
  before, and `rogo --enrich-clear [DIR]` returns one to that state.
  `--status` says for how many chunk texts terms are stored and how many
  files carry some; `--status-json` has them under `enrichment`.
- **A changed file waits.** Export and import read the files to get the chunk
  texts. A file that changed since it was indexed is left out with a warning;
  run `rogo --index` first.

Search itself has no new flag: `--lex` and `--hybrid` match their words and
`--term` phrases in the path, the text and the terms alike. The semantic
method does not see the terms.

## The query daemon

On unix, `--sem` and `--hybrid` embed their query through a small resident
daemon instead of loading the model in every search process. The first search
starts it; later searches connect to it, so a day of searching loads the model
once (a load costs about 0.4 s). One daemon per model, keyed to the exact
binary, so a rebuild never talks to a stale one. Sockets live in
`~/.cache/rogo/sockets`. The daemon embeds queries only; indexing always loads
the model in the process that runs it.

The daemon exits after 15 minutes without a query
(`ROGO_DAEMON_IDLE_SECS`). `ROGO_IN_PROCESS=1` skips it and embeds in the
searching process. A client waits 120 s for a reply
(`ROGO_DAEMON_TIMEOUT_SECS`); on a timeout or any daemon failure it falls back
to embedding in its own process, with one warning on stderr.

## Models

All models are GGUF, downloaded from Hugging Face on first use and cached in
`~/.cache/rogo/models`. Where the registry pins a blake3, the download is
verified against it.

| Alias | Dims | Context | Size | Licence |
|---|---:|---:|---:|---|
| `gemma-q4` (default) | 768 | 2048 | 278 MB | Gemma Terms of Use |
| `gemma-gguf` | 768 | 2048 | 333 MB | Gemma Terms of Use |
| `granite-gguf` | 768 | 512 | 303 MB | Apache-2.0 |
| `bge-m3-gguf` | 1024 | 8192 | 634 MB | MIT |
| `qwen3-gguf` | 1024 | 8192 | 640 MB | Apache-2.0 |

## Environment variables

| Variable | Effect |
|---|---|
| `ROGO_IN_PROCESS=1` | Embed queries in the searching process; no daemon. |
| `ROGO_DAEMON_IDLE_SECS` | Daemon idle exit time in seconds. Default 900. |
| `ROGO_DAEMON_TIMEOUT_SECS` | Client wait for a daemon reply in seconds. Default 120; past it the client falls back to its own process. |
| `ROGO_QUERY_DEVICE` | `cpu` or `gpu` for query embedding. Default `gpu`. |
| `ROGO_GGUF_FILE` | Load the GGUF from this file instead of the registry download, for trying another build of the same model. The file's path, size and mtime enter the index signature. |
| `ROGO_TIMING=1` | Print one stderr line of index timings (walk, read and chunk, embed). |
| `ROGO_EMBED_GGUF`, `ROGO_EMBED_ALIAS` | Build-time only, with the `embedded-model` feature: the GGUF to embed in the binary and its alias. |

## Exit codes

- 0: something was found, or the command succeeded.
- 1: no match (with `No matches found` on stderr), or an error.
- 2: a usage error, or, in regex mode, files that could not be read and
  nothing matched.

## Benchmark

`bench/multilingual` holds 40 documents in English, Mandarin, Hindi, Spanish
and Arabic, and 40 queries each asked in a language other than its answer's.
Run it with `python3 bench/multilingual/run.py [aliases]`.

| model | params | rank 1 | MRR@5 | score range |
|---|---:|---:|---:|---:|
| `gemma-q4` | 300M | 35/40 | 0.927 | 0.42-0.74 |
| `bge-m3-gguf` | 568M | 34/40 | 0.904 | 0.38-0.71 |
| `qwen3-gguf` | 600M | 31/40 | 0.851 | 0.36-0.71 |
| `granite-gguf` | 278M | 28/40 | 0.781 | 0.61-0.88 |

`tests/e2e_quality.rs` enforces the bar in CI: both `--sem` and `--hybrid`
must hold 34/40 rank 1 and MRR@5 0.90 with the default model. The one query
of slack covers float drift between Metal, CPU and other backends.

## Testing

```bash
cargo test          # offline tests only
cargo e2e           # plus the end-to-end suites; downloads the default model once
cargo known-bugs    # the tests that pin a known, still-open bug (none today)
```

## Licence and credits

MIT OR Apache-2.0. A fork of [BeaconBay/ck](https://github.com/BeaconBay/ck)
by Mike Renwick, rewritten as a single crate.
