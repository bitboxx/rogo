//! Enrichment terms: extra search words for the keyword method.
//!
//! The keyword method finds a file only by a word the file holds. A generator
//! outside rogo (a language model, a thesaurus, a script) can write, for a
//! chunk, the words a searcher could type that the text lacks: a synonym, a
//! translation, the written-out form of an abbreviation. rogo holds no
//! generator. `--enrich-export` prints the chunks that have no terms yet,
//! `--enrich-import` takes terms back, and what survives the filter below
//! goes into a third keyword column that counts for a tenth of the text.
//!
//! Terms are keyed by a hash of the chunk's text, so an unchanged chunk keeps
//! its terms when its file moves or the lines around it change. An edited
//! chunk has none until the generator runs again and is found as before in
//! the meantime. The hash is BLAKE2b with a 16-byte digest over the UTF-8
//! bytes, in hex: one that scripting languages ship (`hashlib.blake2b(text,
//! digest_size=16)` in Python), so a generator can compute or check it
//! without rogo.
//!
//! The filter, applied when a file's column is filled:
//! - a term of more than [`MAX_WORDS`] words is dropped: it is a sentence,
//!   and a phrase that long is never typed;
//! - a term that is a phrase of its own chunk is dropped: the text column
//!   matches it already, at full weight;
//! - a term kept for more than [`MAX_FILE_SHARE`] of the files is dropped
//!   from all of them: a word that fits one file in twenty tells files apart
//!   no better than "note" does.
//!
//! The last rule looks at the whole corpus, so a column can change when
//! another file does. `store::Store::fill_enrichment` owns that.

use anyhow::{Result, anyhow, bail};
use regex::Regex;
use std::collections::{HashMap, HashSet};
use std::sync::LazyLock;

/// A longer term never reaches a column.
pub const MAX_WORDS: usize = 3;
/// A longer term is not stored: no search word is this long, a run-on is.
pub const MAX_CHARS: usize = 48;
/// A term kept for a larger share of the files than this reaches no column.
pub const MAX_FILE_SHARE: f64 = 0.05;

/// A word: a run of letters and digits. Narrower than `char::is_alphanumeric`,
/// which also takes combining marks; a generator script that splits on
/// `[^\W_]+` cuts at the same places.
static WORD: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"[\p{L}\p{N}]+").expect("a valid pattern"));

/// The key of a chunk's terms: BLAKE2b-128 of its text, in hex.
pub fn chunk_hash(text: &str) -> String {
    let mut hex = String::with_capacity(32);
    for byte in blake2b_128(text.as_bytes()) {
        hex.push_str(&format!("{byte:02x}"));
    }
    hex
}

/// The words of `text`, lowercased, each with a space before and after it, so
/// `" a b "` is a phrase of the text exactly when it is a substring of this.
fn spaced_words(text: &str) -> String {
    let mut out = String::with_capacity(text.len() + 2);
    out.push(' ');
    for word in WORD.find_iter(text) {
        let word = word.as_str();
        if word.is_ascii() {
            out.extend(word.chars().map(|c| c.to_ascii_lowercase()));
        } else {
            out.push_str(&word.to_lowercase());
        }
        out.push(' ');
    }
    out
}

/// A term as it is stored and matched: its words, lowercased, one space apart.
fn normalise(term: &str) -> String {
    spaced_words(term).trim().to_string()
}

/// Terms as stored: normalised, in the order given, without empty ones,
/// duplicates and run-ons.
fn clean_terms<'a>(raw: impl IntoIterator<Item = &'a str>) -> Vec<String> {
    let mut seen: HashSet<String> = HashSet::new();
    let mut terms = Vec::new();
    for term in raw {
        let term = normalise(term);
        if term.is_empty() || term.chars().count() > MAX_CHARS {
            continue;
        }
        if seen.insert(term.clone()) {
            terms.push(term);
        }
    }
    terms
}

/// One line of `--enrich-import`: the terms of one chunk text.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TermsRow {
    /// [`chunk_hash`] of the chunk the terms were written for.
    pub hash: String,
    /// Cleaned terms. Empty is a real answer: the generator saw the chunk and
    /// had nothing to add, so the chunk is not exported again.
    pub terms: Vec<String>,
}

impl TermsRow {
    /// The terms as the store holds them: one per line.
    pub fn stored(&self) -> String {
        self.terms.join("\n")
    }
}

/// Parse one import line: `{"hash": "<32 hex>", "terms": [...]}`. `terms` is
/// an array of strings, or one string with the terms separated by commas,
/// semicolons or line ends, which is how a model writes them. Other fields
/// are ignored, so a generator's own log lines import as they are.
pub fn parse_row(line: &str) -> Result<TermsRow> {
    let value: serde_json::Value =
        serde_json::from_str(line).map_err(|e| anyhow!("not a JSON object: {e}"))?;
    let hash = value
        .get("hash")
        .and_then(serde_json::Value::as_str)
        .ok_or_else(|| anyhow!("no \"hash\" string"))?
        .to_ascii_lowercase();
    if hash.len() != 32 || !hash.bytes().all(|b| b.is_ascii_hexdigit()) {
        bail!("\"hash\" is not 32 hex digits: {hash}");
    }
    let terms = match value.get("terms") {
        Some(serde_json::Value::String(all)) => clean_terms(all.split([',', ';', '\n'])),
        Some(serde_json::Value::Array(items)) => {
            let mut raw = Vec::with_capacity(items.len());
            for item in items {
                raw.push(
                    item.as_str()
                        .ok_or_else(|| anyhow!("\"terms\" holds something that is not a string"))?,
                );
            }
            clean_terms(raw)
        }
        _ => bail!("no \"terms\" array or string"),
    };
    Ok(TermsRow { hash, terms })
}

/// The terms a file's chunks give it, before the corpus-wide rule: chunk by
/// chunk in order, each term once, without the terms of more than
/// [`MAX_WORDS`] words and the ones that are a phrase of their own chunk.
/// Each item is a chunk's text and its stored terms (one per line).
pub fn file_terms<'a>(chunks: impl IntoIterator<Item = (&'a str, &'a str)>) -> Vec<&'a str> {
    let mut seen: HashSet<&str> = HashSet::new();
    let mut kept = Vec::new();
    for (text, terms) in chunks {
        if terms.is_empty() {
            continue;
        }
        let hay = spaced_words(text);
        let own: HashSet<&str> = hay.split(' ').filter(|w| !w.is_empty()).collect();
        for term in terms.lines() {
            let words = term.split(' ').count();
            if words > MAX_WORDS {
                continue;
            }
            // The word set answers a one-word term and rules out most longer
            // ones without scanning the chunk.
            let in_chunk = if words == 1 {
                own.contains(term)
            } else {
                term.split(' ').all(|w| own.contains(w)) && hay.contains(&format!(" {term} "))
            };
            if !in_chunk && seen.insert(term) {
                kept.push(term);
            }
        }
    }
    kept
}

/// In how many files each term is kept. Each item is one file's kept terms,
/// one per line, each once.
pub fn file_frequency<'a>(files: impl IntoIterator<Item = &'a str>) -> HashMap<&'a str, u32> {
    let mut frequency: HashMap<&str, u32> = HashMap::new();
    for kept in files {
        for term in kept.lines() {
            *frequency.entry(term).or_insert(0) += 1;
        }
    }
    frequency
}

/// Whether a term kept for `frequency` of `files` files is too common for a
/// column.
pub fn too_common(frequency: u32, files: usize) -> bool {
    f64::from(frequency) > MAX_FILE_SHARE * files as f64
}

/// A file's column: its kept terms without the too-common ones, one per line.
/// Line ends keep two terms from reading as one phrase more often than
/// neighbouring words in a text do.
pub fn column(kept: &str, frequency: &HashMap<&str, u32>, files: usize) -> String {
    let mut out = String::with_capacity(kept.len());
    for term in kept.lines() {
        if too_common(frequency.get(term).copied().unwrap_or(0), files) {
            continue;
        }
        if !out.is_empty() {
            out.push('\n');
        }
        out.push_str(term);
    }
    out
}

const BLAKE2B_IV: [u64; 8] = [
    0x6a09_e667_f3bc_c908,
    0xbb67_ae85_84ca_a73b,
    0x3c6e_f372_fe94_f82b,
    0xa54f_f53a_5f1d_36f1,
    0x510e_527f_ade6_82d1,
    0x9b05_688c_2b3e_6c1f,
    0x1f83_d9ab_fb41_bd6b,
    0x5be0_cd19_137e_2179,
];

const BLAKE2B_SIGMA: [[usize; 16]; 10] = [
    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15],
    [14, 10, 4, 8, 9, 15, 13, 6, 1, 12, 0, 2, 11, 7, 5, 3],
    [11, 8, 12, 0, 5, 2, 15, 13, 10, 14, 3, 6, 7, 1, 9, 4],
    [7, 9, 3, 1, 13, 12, 11, 14, 2, 6, 5, 10, 4, 0, 15, 8],
    [9, 0, 5, 7, 2, 4, 10, 15, 14, 1, 11, 12, 6, 8, 3, 13],
    [2, 12, 6, 10, 0, 11, 8, 3, 4, 13, 7, 5, 15, 14, 1, 9],
    [12, 5, 1, 15, 14, 13, 4, 10, 0, 7, 6, 3, 9, 2, 8, 11],
    [13, 11, 7, 14, 12, 1, 3, 9, 5, 0, 15, 4, 8, 6, 2, 10],
    [6, 15, 14, 9, 11, 3, 0, 8, 12, 2, 13, 7, 1, 4, 10, 5],
    [10, 2, 8, 4, 7, 6, 1, 5, 15, 11, 9, 14, 3, 12, 13, 0],
];

/// BLAKE2b (RFC 7693), unkeyed, with a 16-byte digest. The digest length is a
/// parameter of the hash, not a cut of the 64-byte one. Written out here
/// because the one use is a few megabytes per run and the algorithm is fixed:
/// a dependency would be more to audit than these lines.
fn blake2b_128(data: &[u8]) -> [u8; 16] {
    const OUT: u64 = 16;
    let mut h = BLAKE2B_IV;
    h[0] ^= 0x0101_0000 ^ OUT;
    // Every block but the last is compressed with the count of bytes so far;
    // the last one (empty input: one block of zeros) carries the final flag.
    let mut blocks = data.chunks(128).peekable();
    let mut count: u128 = 0;
    if blocks.peek().is_none() {
        blake2b_compress(&mut h, &[0u8; 128], 0, true);
    }
    while let Some(part) = blocks.next() {
        let mut block = [0u8; 128];
        block[..part.len()].copy_from_slice(part);
        count += part.len() as u128;
        blake2b_compress(&mut h, &block, count, blocks.peek().is_none());
    }
    let mut out = [0u8; 16];
    out[..8].copy_from_slice(&h[0].to_le_bytes());
    out[8..].copy_from_slice(&h[1].to_le_bytes());
    out
}

fn blake2b_compress(h: &mut [u64; 8], block: &[u8; 128], count: u128, last: bool) {
    let mut m = [0u64; 16];
    let (words, _) = block.as_chunks::<8>();
    for (word, bytes) in m.iter_mut().zip(words) {
        *word = u64::from_le_bytes(*bytes);
    }
    let mut v = [0u64; 16];
    v[..8].copy_from_slice(h);
    v[8..].copy_from_slice(&BLAKE2B_IV);
    v[12] ^= count as u64;
    v[13] ^= (count >> 64) as u64;
    if last {
        v[14] = !v[14];
    }
    let mut mix = |a: usize, b: usize, c: usize, d: usize, x: u64, y: u64| {
        v[a] = v[a].wrapping_add(v[b]).wrapping_add(x);
        v[d] = (v[d] ^ v[a]).rotate_right(32);
        v[c] = v[c].wrapping_add(v[d]);
        v[b] = (v[b] ^ v[c]).rotate_right(24);
        v[a] = v[a].wrapping_add(v[b]).wrapping_add(y);
        v[d] = (v[d] ^ v[a]).rotate_right(16);
        v[c] = v[c].wrapping_add(v[d]);
        v[b] = (v[b] ^ v[c]).rotate_right(63);
    };
    for round in 0..12 {
        let s = &BLAKE2B_SIGMA[round % 10];
        mix(0, 4, 8, 12, m[s[0]], m[s[1]]);
        mix(1, 5, 9, 13, m[s[2]], m[s[3]]);
        mix(2, 6, 10, 14, m[s[4]], m[s[5]]);
        mix(3, 7, 11, 15, m[s[6]], m[s[7]]);
        mix(0, 5, 10, 15, m[s[8]], m[s[9]]);
        mix(1, 6, 11, 12, m[s[10]], m[s[11]]);
        mix(2, 7, 8, 13, m[s[12]], m[s[13]]);
        mix(3, 4, 9, 14, m[s[14]], m[s[15]]);
    }
    for i in 0..8 {
        h[i] ^= v[i] ^ v[i + 8];
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Digests from Python's `hashlib.blake2b(data, digest_size=16)`, the
    /// implementation a generator script is most likely to key its output
    /// with. The lengths sit on both sides of the 128-byte block.
    #[test]
    fn the_chunk_hash_is_blake2b_with_a_16_byte_digest() {
        assert_eq!(chunk_hash(""), "cae66941d9efbd404e4d88758ea67670");
        assert_eq!(chunk_hash("abc"), "cf4ab791c62b8d2b2109c90275287816");
        assert_eq!(
            chunk_hash("Estación espacial — 空间站, अंतरिक्ष स्टेशन.\n"),
            "8ee8046969d7a19f921929ce0f7911cf"
        );
        assert_eq!(
            chunk_hash(&"a".repeat(127)),
            "2228006d5107a5239e500da574466288"
        );
        assert_eq!(
            chunk_hash(&"a".repeat(128)),
            "1271d28e731afb57bdfba6bdaf3501be"
        );
        assert_eq!(
            chunk_hash(&"a".repeat(129)),
            "68b7bafbad5055c4ebe6eb170a0f8524"
        );
        assert_eq!(
            chunk_hash(&"a".repeat(256)),
            "2dbe331c95d600bb74dcd669f0618bd7"
        );
        assert_eq!(
            chunk_hash(&"quokka ".repeat(1000)),
            "f062f5f24a36a2a94e3ee3b1221683bd"
        );
    }

    #[test]
    fn a_row_takes_an_array_or_one_separated_string() {
        let array = parse_row(
            r#"{"hash":"00112233445566778899AABBCCDDEEFF","terms":["Space Station","harbour"]}"#,
        )
        .unwrap();
        assert_eq!(array.hash, "00112233445566778899aabbccddeeff");
        assert_eq!(array.terms, ["space station", "harbour"]);
        let string = parse_row(
            r#"{"hash":"00112233445566778899aabbccddeeff","terms":"Space  Station, harbour;\ntide-tables","model":"any"}"#,
        )
        .unwrap();
        assert_eq!(string.terms, ["space station", "harbour", "tide tables"]);
        assert_eq!(string.stored(), "space station\nharbour\ntide tables");
    }

    #[test]
    fn terms_are_cleaned_before_they_are_stored() {
        let row = parse_row(
            r#"{"hash":"00112233445566778899aabbccddeeff","terms":["Harbour", "harbour", "  ", "?!", "ÉCOLE d'été", "one_two", "x"]}"#,
        )
        .unwrap();
        // Lowercased, punctuation and underscores split words, duplicates and
        // empties gone.
        assert_eq!(row.terms, ["harbour", "école d été", "one two", "x"]);
        let long = format!(
            r#"{{"hash":"00112233445566778899aabbccddeeff","terms":["{}","{}"]}}"#,
            "a".repeat(48),
            "b".repeat(49)
        );
        assert_eq!(parse_row(&long).unwrap().terms, ["a".repeat(48)]);
    }

    #[test]
    fn a_row_without_terms_is_a_real_answer() {
        let row = parse_row(r#"{"hash":"00112233445566778899aabbccddeeff","terms":[]}"#).unwrap();
        assert!(row.terms.is_empty());
        assert_eq!(row.stored(), "");
    }

    #[test]
    fn a_malformed_row_says_what_is_wrong() {
        let err = |line: &str| parse_row(line).unwrap_err().to_string();
        assert!(err("not json").contains("not a JSON object"));
        assert!(err(r#"{"terms":[]}"#).contains("hash"));
        assert!(err(r#"{"hash":"abc","terms":[]}"#).contains("32 hex"));
        assert!(err(r#"{"hash":"00112233445566778899aabbccddeeff"}"#).contains("terms"));
        assert!(
            err(r#"{"hash":"00112233445566778899aabbccddeeff","terms":[1]}"#).contains("string")
        );
    }

    #[test]
    fn a_term_of_more_than_three_words_reaches_no_file() {
        let kept = file_terms([(
            "plain text",
            "one\none two\none two three\none two three four",
        )]);
        assert_eq!(kept, ["one", "one two", "one two three"]);
    }

    #[test]
    fn a_term_that_is_a_phrase_of_its_own_chunk_is_dropped() {
        let text = "The ISS passes in May. Call-back about the Tide Tables.";
        let kept = file_terms([(
            text,
            "iss\ntide tables\ncall back\ntables tide\ntide\ntide gauge\npasses may\nspacecraft",
        )]);
        // `tables tide` and `passes may` hold only words of the text but are
        // not phrases of it; `call back` is one, across the hyphen.
        assert_eq!(
            kept,
            ["tables tide", "tide gauge", "passes may", "spacecraft"]
        );
    }

    #[test]
    fn a_term_in_another_chunk_of_the_file_is_kept() {
        // The rule looks at the chunk the term was written for: the second
        // chunk's text does not take `harbour` away from the first.
        let kept = file_terms([
            ("the boat", "harbour\nvessel"),
            ("the harbour", "vessel\nboat"),
        ]);
        assert_eq!(kept, ["harbour", "vessel", "boat"]);
    }

    #[test]
    fn a_term_in_more_than_one_file_in_twenty_is_too_common() {
        // 40 files: two may keep a term, three may not.
        assert!(!too_common(2, 40));
        assert!(too_common(3, 40));
        // The share is of the files, so the bar moves with the corpus.
        assert!(!too_common(3, 60));
        let files = ["shared\nrare", "shared", "shared\nother"];
        let frequency = file_frequency(files);
        assert_eq!(frequency["shared"], 3);
        assert_eq!(column(files[0], &frequency, 40), "rare");
        assert_eq!(column(files[0], &frequency, 60), "shared\nrare");
        assert_eq!(column(files[1], &frequency, 40), "");
    }
}
