//! Vocabulary feedback for the caller (`--hints`).
//!
//! The lexical method matches whole words, and the caller often cannot know
//! which words the corpus uses: it searches a singular where the text holds
//! the plural, the head of a compound the text writes as one word, or a
//! spelling the text does not have. Matching such forms in the ranking was
//! measured and tied or lost (prefix, stem and substring matching let in
//! about as much noise as they found). So the ranking stays whole-word, and
//! `--hints` reports what the index holds, for a second search with the
//! corpus's own words:
//!
//! - For every term the lexical method searched: how many documents hold it
//!   (0 says the term matched nothing), and up to [`RELATED_MAX`] indexed
//!   words like it. In order: words with the same Snowball stem in Dutch,
//!   English or Indonesian, those that merely extend the term first; words
//!   one edit away, only for a term that no document holds (6 letters or
//!   more: the "did you mean" case); compounds that start or end
//!   with the term and whose other part is itself an indexed word (terms of
//!   4 letters or more); other words that start or end with it, when more
//!   than one document holds them. Most documents first inside each group.
//!   A term that more than a tenth of the documents hold gets no such list:
//!   it cannot tell documents apart, in any form.
//! - Up to [`TOP_WORDS_MAX`] distinctive words (tf-idf) of the best
//!   [`TOP_HITS`] hits' spans that neither the query nor the terms hold:
//!   words at least one other document holds too, and at most one document
//!   in twenty.
//!
//! Counts are over the whole index, whatever part of it the search covered.
//! The lists are leads for the caller to judge, not corrections: a stemmer
//! made for one language also runs over the words of the others, and joins
//! some that only look alike.
//!
//! Measured once on a private evaluation (36 questions over a personal note
//! collection; a writer that saw only the question, the first search's terms
//! and its output wrote the terms of a second search, twice per arm): with
//! the report the writer dropped every term that no document held and took
//! over half of its new terms from the lists, and the answers that reached
//! the top three in either search were the same 33 as without it. The report
//! tells a caller what the index holds; that measurement did not show it
//! finds more.
//!
//! The source is the FTS5 index's own term list (`fts5vocab`). Reading all of
//! it costs more than a search does, so `--index` keeps a copy in the store:
//! one text, a line per term, sorted, with the term's document count and its
//! stems ([`Vocabulary`]). The copy carries a stamp of the keyword index it
//! was made from; a search that finds none, or one made from another state,
//! reads the term list itself, so the report is the same either way and only
//! slower. A term's related words come from one multi-literal scan of that
//! text which selects the few lines worth a closer look.

use crate::corpus::Corpus;
use crate::search::{Hit, Query};
use crate::store::Store;
use anyhow::Result;
use frostem::{Algorithm, Stemmer};
use serde::Serialize;
use std::collections::{HashMap, HashSet};

/// The layout of the stored vocabulary and the stemmers its stems come from.
/// Part of the stamp, so a copy written under another value is not read.
/// Bump it when either changes.
pub const VOCAB_FORMAT: u32 = 1;
pub const RELATED_MAX: usize = 5;
pub const TOP_WORDS_MAX: usize = 8;
pub const TOP_HITS: usize = 3;
/// More searched terms than this are not reported: the report is read by the
/// caller on every search and must stay short.
const UNITS_MAX: usize = 24;
/// A stem shorter than this joins words that share nothing but a syllable.
const STEM_MIN_CHARS: usize = 3;
/// No word is this long; a longer token is an identifier or a blob, and gets
/// its count but no stems and no related words.
const WORD_MAX_CHARS: usize = 40;
const COMPOUND_MIN_CHARS: usize = 4;
const EDIT_MIN_CHARS: usize = 6;
/// A term in more than one document in this many says too little for its
/// other forms to matter; small corpora are exempt through the floor.
const COMMON_ONE_IN: usize = 10;
const COMMON_FLOOR: u32 = 20;
/// A word in more than one document in this many is not distinctive: it is
/// a function word of one of the corpus's languages, or the corpus's subject.
/// The floor keeps a small corpus from losing every word to the rule.
const DISTINCT_ONE_IN: usize = 20;
const DISTINCT_FLOOR: u32 = 3;
/// The saturation of a word's count inside one hit, as in BM25: the tenth
/// occurrence adds little, so a function word cannot win on repetition.
const TF_K: f32 = 1.2;
/// Letters Dutch puts between the parts of a compound.
const LINKS: [&str; 4] = ["s", "en", "e", "n"];

#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct Hints {
    pub terms: Vec<TermHint>,
    pub top_hit_words: Vec<WordDocs>,
}

#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct TermHint {
    pub term: String,
    /// Documents that hold the term; 0 means it matched nothing.
    pub docs: u32,
    pub related: Vec<Related>,
}

#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct Related {
    pub word: String,
    pub docs: u32,
    pub why: Why,
}

#[derive(Debug, Clone, Copy, Serialize, PartialEq, Eq, PartialOrd, Ord)]
#[serde(rename_all = "lowercase")]
pub enum Why {
    /// Same stem as the term in Dutch, English or Indonesian.
    Stem,
    /// Starts or ends with the term, and the rest is an indexed word.
    Compound,
    /// Starts or ends with the term.
    Affix,
    /// One letter added, dropped or changed; only for a term in no document.
    Spelling,
}

#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct WordDocs {
    pub word: String,
    pub docs: u32,
}

/// The stemmers a word's stems come from. Dutch has two: Snowball's current
/// one (Kraaij-Pohlmann) joins `huizen` with `huis` and `gelopen` with
/// `loopt`, but takes `bedragen` for a long vowel and leaves it apart from
/// `bedrag`; the older Porter one joins that pair and misses the others.
struct Stemmers([Stemmer; 4]);

impl Stemmers {
    fn new() -> Self {
        Self([
            Stemmer::new(Algorithm::Dutch),
            Stemmer::new(Algorithm::DutchPorter),
            Stemmer::new(Algorithm::English),
            Stemmer::new(Algorithm::Indonesian),
        ])
    }

    /// The distinct stems of `word` that differ from it. Only words made of
    /// letters have any: a stemmer does nothing sensible with `v2` or a hash.
    fn stems(&self, word: &str) -> Vec<String> {
        let chars = word.chars().count();
        if !(STEM_MIN_CHARS..=WORD_MAX_CHARS).contains(&chars)
            || !word.chars().all(char::is_alphabetic)
        {
            return Vec::new();
        }
        let mut out: Vec<String> = Vec::new();
        for stemmer in &self.0 {
            let stem = stemmer.stem(word);
            if stem != word
                && stem.chars().count() >= STEM_MIN_CHARS
                && !out.iter().any(|s| *s == stem)
            {
                out.push(stem.into_owned());
            }
        }
        out
    }
}

/// Every term of the keyword index with its document count and stems: one
/// text, a newline first, then a line `term \t docs [\t stem]... \n` per term,
/// sorted by the term's bytes. A lookup is a binary search over the lines; the
/// leading newline lets a search pattern anchor on the start of any line.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Vocabulary {
    text: String,
}

/// One line of the vocabulary.
#[derive(Debug, Clone, Copy)]
struct Line<'a> {
    word: &'a str,
    docs: u32,
    /// The stems, tab-separated; empty when the word has none of its own.
    stems: &'a str,
}

impl<'a> Line<'a> {
    fn parse(line: &'a str) -> Option<Self> {
        let (word, rest) = line.split_once('\t')?;
        let (docs, stems) = rest.split_once('\t').unwrap_or((rest, ""));
        Some(Line {
            word,
            docs: docs.parse().ok()?,
            stems,
        })
    }

    fn stems(&self) -> impl Iterator<Item = &'a str> {
        self.stems.split('\t').filter(|s| !s.is_empty())
    }
}

impl Vocabulary {
    /// From the keyword index's terms and their document counts.
    pub fn build(mut rows: Vec<(String, u32)>) -> Self {
        // A term with a control character would break the line layout; the
        // tokenizer makes none, so nothing is lost by refusing one.
        rows.retain(|(term, _)| !term.is_empty() && !term.chars().any(char::is_control));
        rows.sort();
        rows.dedup_by(|a, b| a.0 == b.0);
        let stemmers = Stemmers::new();
        let mut text = String::with_capacity(rows.len() * 16 + 1);
        text.push('\n');
        for (term, docs) in &rows {
            text.push_str(term);
            text.push('\t');
            text.push_str(&docs.to_string());
            for stem in stemmers.stems(term) {
                text.push('\t');
                text.push_str(&stem);
            }
            text.push('\n');
        }
        Self { text }
    }

    /// From the bytes `--index` stored. `None` when they are not a vocabulary.
    pub fn from_stored(bytes: Vec<u8>) -> Option<Self> {
        let text = String::from_utf8(bytes).ok()?;
        (text.starts_with('\n') && text.ends_with('\n')).then_some(Self { text })
    }

    pub fn as_bytes(&self) -> &[u8] {
        self.text.as_bytes()
    }

    fn lookup(&self, word: &str) -> Option<Line<'_>> {
        let bytes = self.text.as_bytes();
        // [lo, hi) always covers whole lines: lo starts one, hi follows a newline.
        let (mut lo, mut hi) = (1usize, bytes.len());
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            let start = bytes[lo..mid]
                .iter()
                .rposition(|&b| b == b'\n')
                .map_or(lo, |i| lo + i + 1);
            let end = start + bytes[start..hi].iter().position(|&b| b == b'\n')?;
            let line = Line::parse(&self.text[start..end])?;
            match line.word.cmp(word) {
                std::cmp::Ordering::Less => lo = end + 1,
                std::cmp::Ordering::Greater => hi = start,
                std::cmp::Ordering::Equal => return Some(line),
            }
        }
        None
    }

    /// Documents that hold `word`; 0 when the index does not have it.
    pub fn docs(&self, word: &str) -> u32 {
        self.lookup(word).map_or(0, |line| line.docs)
    }

    /// An indexed word of letters, long enough to be a part of a compound.
    fn is_part(&self, word: &str) -> bool {
        word.chars().count() >= STEM_MIN_CHARS
            && word.chars().all(char::is_alphabetic)
            && self.lookup(word).is_some()
    }

    /// Every line, in order: what `lines_with` must never do worse than.
    #[cfg(test)]
    fn lines(&self) -> impl Iterator<Item = Line<'_>> {
        self.text.split('\n').filter_map(Line::parse)
    }

    /// The lines that hold one of `needles`, each once, in order. A needle may
    /// span the newline before a line (to anchor on the start of the word) or
    /// the one after it (to anchor on the last stem).
    fn lines_with(&self, needles: &[String]) -> Result<Vec<Line<'_>>> {
        let mut out = Vec::new();
        if needles.is_empty() {
            return Ok(out);
        }
        let pattern = needles
            .iter()
            .map(|n| regex::escape(n))
            .collect::<Vec<_>>()
            .join("|");
        let re = regex::Regex::new(&pattern)?;
        let bytes = self.text.as_bytes();
        let mut at = 0usize;
        while at < bytes.len() {
            let Some(m) = re.find_at(&self.text, at) else {
                break;
            };
            let inside = if bytes[m.start()] == b'\n' {
                m.start() + 1
            } else {
                m.start()
            };
            if inside >= bytes.len() {
                break;
            }
            let start = bytes[..inside]
                .iter()
                .rposition(|&b| b == b'\n')
                .map_or(0, |i| i + 1);
            let end = inside
                + bytes[inside..]
                    .iter()
                    .position(|&b| b == b'\n')
                    .unwrap_or(bytes.len() - inside);
            if let Some(line) = Line::parse(&self.text[start..end]) {
                out.push(line);
            }
            // The newline that ends this line may open the next line's match.
            at = end;
        }
        Ok(out)
    }
}

/// One word the lexical method searched, with what a related word is
/// compared against.
struct Token {
    text: String,
    chars: usize,
    /// The word and its stems: a vocabulary word that is one of these, or has
    /// one of these as a stem, shares a stem with the token.
    keys: Vec<String>,
    /// Related words are looked up only for a token with a letter in it,
    /// and no longer than a word gets.
    wordy: bool,
}

impl Token {
    fn new(text: &str, stemmers: &Stemmers) -> Self {
        let chars = text.chars().count();
        let mut keys = Vec::new();
        if chars >= STEM_MIN_CHARS {
            keys.push(text.to_string());
            keys.extend(stemmers.stems(text));
        }
        Self {
            text: text.to_string(),
            chars,
            keys,
            wordy: chars <= WORD_MAX_CHARS && text.chars().any(char::is_alphabetic),
        }
    }

    /// The token cut in two: a word one edit away keeps one half whole, the
    /// first at its start or the second at its end.
    fn halves(&self) -> Option<(&str, &str)> {
        if !self.wordy || self.chars < EDIT_MIN_CHARS {
            return None;
        }
        let cut = self
            .text
            .char_indices()
            .nth(self.chars / 2)
            .map_or(self.text.len(), |(i, _)| i);
        Some(self.text.split_at(cut))
    }

    /// What the scan looks for so that no related word's line is passed over.
    fn needles(&self, out: &mut Vec<String>) {
        if !self.wordy {
            return;
        }
        for key in &self.keys {
            // The word itself, a word that ends with the key, or a stem that
            // another stem follows; then a stem at the end of its line.
            out.push(format!("{key}\t"));
            out.push(format!("\t{key}\n"));
        }
        if let Some((head, tail)) = self.halves() {
            out.push(format!("\n{head}"));
            out.push(format!("{tail}\t"));
        } else if self.chars >= COMPOUND_MIN_CHARS {
            out.push(format!("\n{}", self.text));
            out.push(format!("{}\t", self.text));
        }
    }

    /// How `line`'s word is related to this token, if it is. `docs` is how
    /// many documents hold the token itself.
    fn relation(&self, line: &Line<'_>, vocab: &Vocabulary, docs: u32) -> Option<Why> {
        if !self.wordy || line.word == self.text {
            return None;
        }
        if self
            .keys
            .iter()
            .any(|key| key == line.word || line.stems().any(|stem| stem == key))
        {
            return Some(Why::Stem);
        }
        if self.chars >= COMPOUND_MIN_CHARS {
            let tail = line.word.strip_prefix(self.text.as_str());
            let head = line.word.strip_suffix(self.text.as_str());
            if tail.is_some_and(|rest| joins(vocab, rest, true))
                || head.is_some_and(|rest| joins(vocab, rest, false))
            {
                return Some(Why::Compound);
            }
            // Without a known other part this is as often an identifier
            // or a chance overlap as a derived word; one document is no
            // evidence for the second.
            if (tail.is_some() || head.is_some()) && line.docs > 1 {
                return Some(Why::Affix);
            }
        }
        // The neighbour of a word the corpus uses is nearly always another
        // word (`mother`, `other`); the neighbour of one it does not use is
        // nearly always the spelling it does.
        if self.chars >= EDIT_MIN_CHARS && docs == 0 && one_edit_apart(&self.text, line.word) {
            return Some(Why::Spelling);
        }
        None
    }
}

/// Order a term's related words: an inflected form of the term itself is the
/// closest thing to it; then the words a stemmer cut down to the same stem,
/// the near spellings, the compounds and the rest. Most documents first
/// inside a group, then by name so the order is stable.
fn closest_first(related: &mut [Related], term: &str) {
    let group = |r: &Related| match r.why {
        Why::Stem if r.word.starts_with(term) => 0,
        Why::Stem => 1,
        Why::Spelling => 2,
        Why::Compound => 3,
        Why::Affix => 4,
    };
    related.sort_by(|a, b| {
        group(a)
            .cmp(&group(b))
            .then(b.docs.cmp(&a.docs))
            .then_with(|| a.word.cmp(&b.word))
    });
}

/// Whether `rest`, what a longer word holds besides the term, is an indexed
/// word, on its own or once a linking letter at the join is taken off.
/// `after` says the rest follows the term.
fn joins(vocab: &Vocabulary, rest: &str, after: bool) -> bool {
    if vocab.is_part(rest) {
        return true;
    }
    LINKS.iter().any(|link| {
        let bare = if after {
            rest.strip_prefix(link)
        } else {
            rest.strip_suffix(link)
        };
        bare.is_some_and(|bare| vocab.is_part(bare))
    })
}

/// Levenshtein distance exactly 1: one character added, dropped or changed.
fn one_edit_apart(a: &str, b: &str) -> bool {
    let a: Vec<char> = a.chars().collect();
    let b: Vec<char> = b.chars().collect();
    let (short, long) = if a.len() <= b.len() {
        (&a, &b)
    } else {
        (&b, &a)
    };
    if long.len() - short.len() > 1 {
        return false;
    }
    let same = short
        .iter()
        .zip(long.iter())
        .take_while(|(x, y)| x == y)
        .count();
    if short.len() == long.len() {
        same < short.len() && short[same + 1..] == long[same + 1..]
    } else {
        short[same..] == long[same + 1..]
    }
}

/// The words of a text as the keyword index holds them: split on everything
/// that is not a letter or a digit, lowercased.
fn tokens(text: &str) -> Vec<String> {
    text.split(|c: char| !c.is_alphanumeric())
        .filter(|t| !t.is_empty())
        .map(str::to_lowercase)
        .collect()
}

/// The vocabulary for a search: the stored copy when it describes the
/// keyword index as it is now, else read from the index itself.
pub fn vocabulary(store: &Store) -> Result<Vocabulary> {
    if let Some(vocab) = store.stored_vocabulary()?.and_then(Vocabulary::from_stored) {
        return Ok(vocab);
    }
    Ok(Vocabulary::build(store.vocabulary_rows()?))
}

/// The report for one search: `hits` are its results, best first.
pub fn hints(store: &Store, corpus: &Corpus, q: &Query, hits: &[Hit]) -> Result<Hints> {
    let vocab = vocabulary(store)?;
    let stemmers = Stemmers::new();
    let total_docs = store.file_count()?;

    // What the lexical method searched, in its order, each once. A part of
    // one word is looked up in the vocabulary; a phrase is counted by the
    // index, and has no related words of its own (its longer words are parts
    // in their own right).
    let mut seen: HashSet<String> = HashSet::new();
    let mut units: Vec<(String, Option<Token>)> = Vec::new();
    for part in crate::search::lexical_parts(q) {
        let words = tokens(&part);
        let (label, token) = match words.as_slice() {
            [] => continue,
            [word] => (word.clone(), Some(Token::new(word, &stemmers))),
            _ => (part.to_lowercase(), None),
        };
        if seen.insert(label.clone()) && units.len() < UNITS_MAX {
            units.push((label, token));
        }
    }

    let mut needles = Vec::new();
    for (_, token) in &units {
        if let Some(token) = token {
            token.needles(&mut needles);
        }
    }
    needles.sort();
    needles.dedup();
    let candidates = vocab.lines_with(&needles)?;

    let mut terms = Vec::with_capacity(units.len());
    for (label, token) in &units {
        let Some(token) = token else {
            terms.push(TermHint {
                term: label.clone(),
                docs: store.phrase_docs(&crate::search::fts_phrase(label))?,
                related: Vec::new(),
            });
            continue;
        };
        let docs = vocab.docs(&token.text);
        let common = docs > COMMON_FLOOR && docs as usize * COMMON_ONE_IN > total_docs;
        let mut related: Vec<Related> = if common {
            Vec::new()
        } else {
            candidates
                .iter()
                .filter_map(|line| {
                    token.relation(line, &vocab, docs).map(|why| Related {
                        word: line.word.to_string(),
                        docs: line.docs,
                        why,
                    })
                })
                .collect()
        };
        closest_first(&mut related, &token.text);
        related.truncate(RELATED_MAX);
        terms.push(TermHint {
            term: label.clone(),
            docs,
            related,
        });
    }

    // What the caller already has: the query's and the terms' own words, their
    // stems, and the related words reported above.
    let mut known: HashSet<String> = tokens(&q.text).into_iter().collect();
    for term in &q.terms {
        known.extend(tokens(term));
    }
    let mut known_keys: HashSet<String> = HashSet::new();
    for word in &known {
        known_keys.insert(word.clone());
        known_keys.extend(stemmers.stems(word));
    }
    for term in &terms {
        known.extend(term.related.iter().map(|r| r.word.clone()));
    }
    let top_hit_words = top_hit_words(&vocab, corpus, hits, &known, &known_keys, total_docs);
    Ok(Hints {
        terms,
        top_hit_words,
    })
}

/// The distinctive words of the best hits' spans that the caller does not
/// have yet. A word scores, per hit, `tf / (tf + 1.2) * ln(N / df)`, summed
/// over the hits. A word only one document holds is left out, because
/// searching it can only find the hit it came from; so is a word too common
/// to be distinctive.
fn top_hit_words(
    vocab: &Vocabulary,
    corpus: &Corpus,
    hits: &[Hit],
    known: &HashSet<String>,
    known_keys: &HashSet<String>,
    total_docs: usize,
) -> Vec<WordDocs> {
    let mut scores: HashMap<String, (f32, u32)> = HashMap::new();
    for hit in hits.iter().take(TOP_HITS) {
        let text = crate::output::snippet(corpus, &hit.rel, &hit.chunk);
        let mut counts: HashMap<String, u32> = HashMap::new();
        for word in tokens(&text) {
            *counts.entry(word).or_insert(0) += 1;
        }
        for (word, tf) in counts {
            if word.chars().count() < STEM_MIN_CHARS
                || !word.chars().all(char::is_alphabetic)
                || known.contains(&word)
            {
                continue;
            }
            let Some(line) = vocab.lookup(&word) else {
                continue;
            };
            if line.docs < 2
                || (line.docs > DISTINCT_FLOOR && line.docs as usize * DISTINCT_ONE_IN > total_docs)
                || known_keys.contains(line.word)
                || line.stems().any(|stem| known_keys.contains(stem))
            {
                continue;
            }
            let idf = (total_docs.max(1) as f32 / line.docs as f32).ln().max(0.0);
            let entry = scores.entry(word).or_insert((0.0, line.docs));
            entry.0 += tf as f32 / (tf as f32 + TF_K) * idf;
        }
    }
    let mut ranked: Vec<(String, (f32, u32))> = scores.into_iter().collect();
    ranked.sort_by(|a, b| {
        b.1.0
            .partial_cmp(&a.1.0)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.0.cmp(&b.0))
    });
    ranked
        .into_iter()
        .take(TOP_WORDS_MAX)
        .map(|(word, (_, docs))| WordDocs { word, docs })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chunk::Chunk;
    use crate::corpus::{RelPath, Scope};
    use crate::store::{FileRecord, IndexMeta};
    use tempfile::TempDir;

    fn vocab(words: &[(&str, u32)]) -> Vocabulary {
        Vocabulary::build(words.iter().map(|(w, d)| (w.to_string(), *d)).collect())
    }

    fn token(text: &str) -> Token {
        Token::new(text, &Stemmers::new())
    }

    /// Every related word of `text` with its reason, over all lines: the slow
    /// reference the scan is checked against.
    fn related_by_brute_force(v: &Vocabulary, text: &str) -> Vec<(String, Why)> {
        let t = token(text);
        let docs = v.docs(text);
        v.lines()
            .filter_map(|line| {
                t.relation(&line, v, docs)
                    .map(|why| (line.word.to_string(), why))
            })
            .collect()
    }

    fn related_by_scan(v: &Vocabulary, text: &str) -> Vec<(String, Why)> {
        let t = token(text);
        let docs = v.docs(text);
        let mut needles = Vec::new();
        t.needles(&mut needles);
        v.lines_with(&needles)
            .unwrap()
            .iter()
            .filter_map(|line| {
                t.relation(line, v, docs)
                    .map(|why| (line.word.to_string(), why))
            })
            .collect()
    }

    #[test]
    fn a_vocabulary_is_sorted_lines_with_counts_and_stems() {
        let v = vocab(&[("boeken", 3), ("appel", 1), ("boek", 7), ("v2", 4)]);
        let text = std::str::from_utf8(v.as_bytes()).unwrap();
        // Sorted, a newline first; the plural carries its stem, the singular
        // and the non-word carry none.
        assert_eq!(text, "\nappel\t1\nboek\t7\nboeken\t3\tboek\nv2\t4\n");
        assert_eq!(v.docs("boek"), 7);
        assert_eq!(v.docs("boeken"), 3);
        assert_eq!(v.docs("appel"), 1);
        assert_eq!(v.docs("v2"), 4);
        assert_eq!(v.docs("boe"), 0, "a prefix of a word is not the word");
        assert_eq!(v.docs("zebra"), 0);
        assert_eq!(v.docs(""), 0);
    }

    #[test]
    fn every_word_is_found_in_a_larger_vocabulary() {
        let words: Vec<(String, u32)> = (0..500u32)
            .map(|i| (format!("w{:03}x", i * 7 % 500), i + 1))
            .collect();
        let v = Vocabulary::build(words.clone());
        for (word, docs) in &words {
            assert_eq!(v.docs(word), *docs, "{word}");
        }
        assert_eq!(v.docs("w0000"), 0);
    }

    #[test]
    fn stored_bytes_round_trip_and_garbage_is_refused() {
        let v = vocab(&[("boek", 7), ("boeken", 3)]);
        assert_eq!(Vocabulary::from_stored(v.as_bytes().to_vec()), Some(v));
        assert_eq!(Vocabulary::from_stored(vec![0xff, 0xfe]), None);
        assert_eq!(Vocabulary::from_stored(b"boek\t7\n".to_vec()), None);
        assert_eq!(Vocabulary::from_stored(Vec::new()), None);
    }

    #[test]
    fn both_dutch_stemmers_count() {
        let s = Stemmers::new();
        // The current Dutch stemmer joins this pair, the Porter one does not...
        assert!(s.stems("huizen").contains(&"huis".to_string()));
        // ...and the other way round here.
        assert!(s.stems("bedragen").contains(&"bedrag".to_string()));
        // English and Indonesian.
        assert!(s.stems("gardens").contains(&"garden".to_string()));
        assert!(s.stems("dikirim").contains(&"kirim".to_string()));
        // Not words: no stems.
        assert!(s.stems("v2").is_empty());
        assert!(s.stems("ab").is_empty());
    }

    #[test]
    fn one_edit_is_one_letter_added_dropped_or_changed() {
        assert!(one_edit_apart("organisation", "organization"));
        assert!(one_edit_apart("colour", "color"));
        assert!(one_edit_apart("color", "colour"));
        assert!(one_edit_apart("xgarden", "garden"));
        assert!(one_edit_apart("garden", "gardens"));
        assert!(!one_edit_apart("garden", "garden"));
        assert!(!one_edit_apart("garden", "gardened"));
        assert!(!one_edit_apart("recieve", "receive"), "a swap is two edits");
        assert!(one_edit_apart("café", "cafe"));
    }

    #[test]
    fn related_words_are_classified_by_why() {
        let v = vocab(&[
            ("boek", 7),
            ("boeken", 3),   // stem
            ("kookboek", 2), // compound: kook is a word
            ("kook", 5),
            ("boekhouding", 1), // compound: houding is a word
            ("houding", 2),
            ("boekwx", 2), // nothing known besides: affix, two documents
            ("boekzz", 1), // affix in one document: left out
            ("stad", 4),
            ("bus", 9),
            ("stadsbus", 1), // compound across a linking s
            ("broek", 6),    // one edit from boek, but boek is too short
        ]);
        let boek = token("boek");
        let why = |word: &str, t: &Token, docs: u32| t.relation(&v.lookup(word).unwrap(), &v, docs);
        assert_eq!(why("boek", &boek, 7), None, "the term itself");
        assert_eq!(why("boeken", &boek, 7), Some(Why::Stem));
        assert_eq!(why("kookboek", &boek, 7), Some(Why::Compound));
        assert_eq!(why("boekhouding", &boek, 7), Some(Why::Compound));
        assert_eq!(why("boekwx", &boek, 7), Some(Why::Affix));
        assert_eq!(why("boekzz", &boek, 7), None);
        assert_eq!(why("broek", &boek, 0), None);
        assert_eq!(why("kook", &boek, 7), None);
        let stad = token("stad");
        assert_eq!(why("stadsbus", &stad, 4), Some(Why::Compound));
        // A three-letter term has stems but no compounds: too many words
        // merely contain it.
        assert_eq!(why("stadsbus", &token("bus"), 9), None);
    }

    #[test]
    fn related_words_come_closest_first() {
        let r = |word: &str, docs: u32, why: Why| Related {
            word: word.to_string(),
            docs,
            why,
        };
        let mut related = vec![
            r("kookboek", 9, Why::Compound),
            r("boekwx", 30, Why::Affix),
            r("geboekt", 20, Why::Stem),
            r("boeken", 3, Why::Stem),
            r("boekt", 3, Why::Stem),
            r("broek", 50, Why::Spelling),
            r("boekhouding", 9, Why::Compound),
        ];
        closest_first(&mut related, "boek");
        let words: Vec<&str> = related.iter().map(|r| r.word.as_str()).collect();
        assert_eq!(
            words,
            [
                "boeken",
                "boekt",
                "geboekt",
                "broek",
                "boekhouding",
                "kookboek",
                "boekwx"
            ]
        );
    }

    #[test]
    fn a_near_spelling_is_offered_only_for_a_term_no_document_holds() {
        let v = vocab(&[("organization", 4), ("mother", 3), ("other", 90)]);
        let line = |w: &str| v.lookup(w).unwrap();
        assert_eq!(
            token("organisation").relation(&line("organization"), &v, 0),
            Some(Why::Spelling)
        );
        // `mother` is in the index: its neighbour is another word.
        assert_eq!(token("mother").relation(&line("other"), &v, 3), None);
        // Too short to guess a spelling for.
        assert_eq!(token("othar").relation(&line("other"), &v, 0), None);
    }

    /// The scan looks only at lines that hold a needle. It must find every
    /// related word the slow pass over all lines finds: stems the stemmer
    /// rewrote, words with a prefix, the first and the last line, both halves
    /// of an edit, and non-ASCII letters.
    #[test]
    fn the_scan_misses_no_related_word() {
        let mut words: Vec<(String, u32)> = [
            "aanbod",
            "boek",
            "boeken",
            "boekje",
            "boekhouding",
            "houding",
            "kookboek",
            "kook",
            "huis",
            "huizen",
            "tuinhuis",
            "tuin",
            "huisarts",
            "arts",
            "kirim",
            "dikirim",
            "kirimnya",
            "pengiriman",
            "garden",
            "gardens",
            "gardening",
            "gardener",
            "organization",
            "organizations",
            "xrganization",
            "organizatiox",
            "organisatie",
            "bedrag",
            "bedragen",
            "café",
            "cafés",
            "cafe",
            "lopen",
            "loopt",
            "gelopen",
            "happy",
            "happiness",
            "zzz",
            "stad",
            "stadsbus",
            "bus",
            "zwembad",
            "bad",
            "zwem",
            "zwemmen",
        ]
        .iter()
        .enumerate()
        .map(|(i, w)| (w.to_string(), (i % 4) as u32 + 1))
        .collect();
        // Bulk the scan has to skip: nothing here is related to anything.
        words.extend((0..300u32).map(|i| (format!("q{i}j"), 2)));
        let v = Vocabulary::build(words.clone());
        let mut checked = 0;
        for text in [
            "boek",
            "boeken",
            "huis",
            "huizen",
            "kirim",
            "dikirim",
            "garden",
            "gardening",
            "organisation",
            "organization",
            "bedrag",
            "bedragen",
            "café",
            "lopen",
            "gelopen",
            "happy",
            "stad",
            "bus",
            "zwem",
            "zwemmen",
            "aanbod",
            "zzz",
            "absent",
            "tuinhuizen",
        ] {
            let slow = related_by_brute_force(&v, text);
            assert_eq!(related_by_scan(&v, text), slow, "{text}");
            checked += slow.len();
        }
        assert!(
            checked > 30,
            "the reference found too little to prove anything: {checked}"
        );
    }

    fn rec(rel: &str) -> FileRecord {
        FileRecord {
            rel: RelPath::new(std::path::Path::new(rel)).unwrap(),
            hash: format!("hash of {rel}"),
            size: 10,
            mtime_ns: 1,
        }
    }

    /// A store over real files, without vectors: enough for the lexical
    /// method and the hints, with no model.
    fn corpus_of(files: &[(&str, &str)]) -> (TempDir, Corpus, Store) {
        let dir = TempDir::new().unwrap();
        let corpus = Corpus::for_index(dir.path()).unwrap();
        let meta =
            IndexMeta::for_model(crate::models::resolve(crate::models::DEFAULT_ALIAS).unwrap());
        let mut store = Store::open_write(&corpus, &meta).unwrap();
        for (rel, text) in files {
            std::fs::write(dir.path().join(rel), text).unwrap();
            let whole = Chunk {
                byte_start: 0,
                byte_end: text.len(),
                line_start: 1,
                line_end: text.lines().count().max(1),
            };
            store.put_file(&rec(rel), text, &[whole], &[]).unwrap();
        }
        (dir, corpus, store)
    }

    fn query(text: &str, terms: &[&str]) -> Query {
        Query {
            text: text.to_string(),
            terms: terms.iter().map(|s| s.to_string()).collect(),
            topk: 10,
            threshold: None,
            scope: Scope::All,
        }
    }

    fn garden_corpus() -> (TempDir, Corpus, Store) {
        corpus_of(&[
            (
                "beds.md",
                "The gardens need mulch. Raised beds drain well, and mulch keeps the gardens moist.\n",
            ),
            (
                "tools.md",
                "A gardener sharpens the spade. The spade and the trowel hang in the shed.\n",
            ),
            (
                "shed.md",
                "The shed roof leaks. Mulch is stored in the shed, the trowel too.\n",
            ),
            (
                "soup.md",
                "Leek soup: simmer the leeks, then season. An organization of cooks wrote it.\n",
            ),
            (
                "bread.md",
                "Knead the dough and let it rise in a warm kitchen.\n",
            ),
        ])
    }

    #[test]
    fn hints_report_counts_zero_terms_related_words_and_phrases() {
        let (_dir, corpus, store) = garden_corpus();
        let q = query(
            "how do I look after the garden",
            &[
                "garden",
                "spade",
                "raised beds",
                "organisation",
                "compost heap",
            ],
        );
        let hits = crate::search::lexical(&store, &corpus, &q).unwrap();
        let h = hints(&store, &corpus, &q, &hits).unwrap();
        let term = |name: &str| {
            h.terms
                .iter()
                .find(|t| t.term == name)
                .unwrap_or_else(|| panic!("{name} in {h:?}"))
        };

        // In no document, and the forms the documents do hold, the plain
        // inflection first.
        let garden = term("garden");
        assert_eq!(garden.docs, 0);
        let words: Vec<&str> = garden.related.iter().map(|r| r.word.as_str()).collect();
        assert_eq!(words, ["gardener", "gardens"]);
        assert!(
            garden
                .related
                .iter()
                .all(|r| r.why == Why::Stem && r.docs == 1)
        );

        assert_eq!(term("spade").docs, 1);
        assert!(term("spade").related.is_empty());

        // A phrase is counted as a phrase, and its longer words on their own.
        assert_eq!(term("raised beds").docs, 1);
        assert_eq!(term("raised").docs, 1);
        assert_eq!(term("beds").docs, 1);
        assert_eq!(term("compost heap").docs, 0);
        assert_eq!(term("compost").docs, 0);

        // The spelling the corpus uses, for the one it does not.
        let org = term("organisation");
        assert_eq!(org.docs, 0);
        assert_eq!(org.related.len(), 1);
        assert_eq!(
            (org.related[0].word.as_str(), org.related[0].why),
            ("organization", Why::Spelling)
        );

        // Each searched part once, in the order the lexical method has them.
        let names: Vec<&str> = h.terms.iter().map(|t| t.term.as_str()).collect();
        assert_eq!(
            names,
            [
                "garden",
                "spade",
                "raised beds",
                "raised",
                "beds",
                "organisation",
                "compost heap",
                "compost",
                "heap"
            ]
        );
    }

    #[test]
    fn top_hit_words_are_new_to_the_caller_and_shared_by_another_document() {
        let (_dir, corpus, store) = garden_corpus();
        let q = query("where is the spade", &["spade"]);
        let hits = crate::search::lexical(&store, &corpus, &q).unwrap();
        assert_eq!(hits[0].rel.as_str(), "tools.md");
        let h = hints(&store, &corpus, &q, &hits).unwrap();
        let words: Vec<&str> = h.top_hit_words.iter().map(|w| w.word.as_str()).collect();
        // `trowel` and `shed` are in the hit and in one more document.
        assert!(words.contains(&"trowel"), "{words:?}");
        assert!(words.contains(&"shed"), "{words:?}");
        assert_eq!(
            h.top_hit_words
                .iter()
                .find(|w| w.word == "trowel")
                .unwrap()
                .docs,
            2
        );
        // Not the term, not a word of the query, not a word only the hit
        // holds (searching it finds nothing new).
        assert!(!words.contains(&"spade"), "{words:?}");
        assert!(!words.contains(&"where"), "{words:?}");
        assert!(!words.contains(&"sharpens"), "{words:?}");
        assert!(!words.contains(&"gardener"), "{words:?}");
    }

    #[test]
    fn a_form_of_a_searched_word_is_not_new_to_the_caller() {
        let (_dir, corpus, store) = corpus_of(&[
            ("a.md", "The gardens need mulch and the mulch needs rain.\n"),
            ("b.md", "Mulch for gardens is sold by the bag.\n"),
            ("c.md", "Rain fills the barrel.\n"),
        ]);
        let q = query("garden care", &["mulch"]);
        let hits = crate::search::lexical(&store, &corpus, &q).unwrap();
        let h = hints(&store, &corpus, &q, &hits).unwrap();
        let words: Vec<&str> = h.top_hit_words.iter().map(|w| w.word.as_str()).collect();
        assert!(
            !words.contains(&"gardens"),
            "garden is in the query: {words:?}"
        );
        assert!(words.contains(&"rain"), "{words:?}");
    }

    #[test]
    fn a_term_most_documents_hold_gets_no_related_words() {
        let mut files: Vec<(String, String)> = (0..40)
            .map(|i| (format!("n{i}.md"), "the report is filed\n".to_string()))
            .collect();
        files.push((
            "plural.md".to_string(),
            "reports are filed, and a ledger\n".to_string(),
        ));
        files.push(("book.md".to_string(), "a ledger and ledgers\n".to_string()));
        let borrowed: Vec<(&str, &str)> = files
            .iter()
            .map(|(a, b)| (a.as_str(), b.as_str()))
            .collect();
        let (_dir, corpus, store) = corpus_of(&borrowed);
        let q = query("q", &["report", "ledger"]);
        let hits = crate::search::lexical(&store, &corpus, &q).unwrap();
        let h = hints(&store, &corpus, &q, &hits).unwrap();
        assert_eq!(h.terms[0].docs, 40);
        assert!(h.terms[0].related.is_empty(), "{:?}", h.terms[0]);
        assert_eq!(h.terms[1].docs, 2);
        assert_eq!(h.terms[1].related[0].word, "ledgers");
    }

    #[test]
    fn without_terms_the_query_words_are_reported() {
        let (_dir, corpus, store) = garden_corpus();
        let q = query("Spade, trowel?", &[]);
        let hits = crate::search::lexical(&store, &corpus, &q).unwrap();
        let h = hints(&store, &corpus, &q, &hits).unwrap();
        let got: Vec<(&str, u32)> = h.terms.iter().map(|t| (t.term.as_str(), t.docs)).collect();
        assert_eq!(got, [("spade", 1), ("trowel", 2)]);
    }

    /// The copy `--index` stores and the term list read at search time must
    /// give the same report; and the copy must stop counting the moment the
    /// keyword index moves under it.
    #[test]
    fn the_stored_vocabulary_equals_the_index_and_goes_stale_with_it() {
        let (dir, corpus, mut store) = garden_corpus();
        assert!(
            store.stored_vocabulary().unwrap().is_none(),
            "nothing stored yet"
        );
        let fresh = Vocabulary::build(store.vocabulary_rows().unwrap());
        assert_eq!(vocabulary(&store).unwrap(), fresh);

        let build = |rows| Vocabulary::build(rows).as_bytes().to_vec();
        assert!(
            store.refresh_vocabulary(build).unwrap(),
            "first refresh writes"
        );
        assert!(
            !store.refresh_vocabulary(build).unwrap(),
            "nothing moved: no write"
        );
        let stored = store
            .stored_vocabulary()
            .unwrap()
            .expect("stored and current");
        assert_eq!(Vocabulary::from_stored(stored), Some(fresh.clone()));
        assert_eq!(vocabulary(&store).unwrap(), fresh);

        // Replace a file: the copy is stale, the search-time read is right.
        let text = "Tulips and one spade.\n";
        std::fs::write(dir.path().join("shed.md"), text).unwrap();
        let whole = Chunk {
            byte_start: 0,
            byte_end: text.len(),
            line_start: 1,
            line_end: 1,
        };
        store
            .put_file(&rec("shed.md"), text, &[whole], &[])
            .unwrap();
        assert!(
            store.stored_vocabulary().unwrap().is_none(),
            "the index moved"
        );
        let now = vocabulary(&store).unwrap();
        assert_eq!(now.docs("tulips"), 1);
        assert_eq!(now.docs("spade"), 2);
        // One file still says `shed`, and the replaced file is still named it:
        // the path is indexed too.
        assert_eq!(now.docs("shed"), 2);
        assert_eq!(now.docs("roof"), 0, "the replaced file's words are gone");
        assert_eq!(now.docs("leaks"), 0);
        assert!(store.refresh_vocabulary(build).unwrap());
        assert_eq!(
            Vocabulary::from_stored(store.stored_vocabulary().unwrap().unwrap()),
            Some(now)
        );

        // Remove a file: stale again.
        store
            .remove_file(&RelPath::new(std::path::Path::new("soup.md")).unwrap())
            .unwrap();
        assert!(store.stored_vocabulary().unwrap().is_none());
        assert_eq!(vocabulary(&store).unwrap().docs("leeks"), 0);

        // A search opens the store read-only, and reads the same thing.
        assert!(store.refresh_vocabulary(build).unwrap());
        let expected = vocabulary(&store).unwrap();
        drop(store);
        let read_only = Store::open_read(&corpus).unwrap().unwrap();
        assert!(read_only.stored_vocabulary().unwrap().is_some());
        assert_eq!(vocabulary(&read_only).unwrap(), expected);
        assert_eq!(
            Vocabulary::build(read_only.vocabulary_rows().unwrap()),
            expected
        );
    }

    /// Every count in the vocabulary is the number of files a search for the
    /// word matches, also after files were replaced and removed: the term
    /// list of a table that keeps deletions as tombstones must not count them.
    #[test]
    fn counts_equal_what_a_search_matches_after_replacing_and_removing() {
        let (dir, _corpus, mut store) = garden_corpus();
        for (rel, text) in [
            ("beds.md", "Mulch, mulch, spade.\n"),
            ("tools.md", "A rake and a hoe.\n"),
        ] {
            std::fs::write(dir.path().join(rel), text).unwrap();
            let whole = Chunk {
                byte_start: 0,
                byte_end: text.len(),
                line_start: 1,
                line_end: 1,
            };
            store.put_file(&rec(rel), text, &[whole], &[]).unwrap();
        }
        store
            .remove_file(&RelPath::new(std::path::Path::new("bread.md")).unwrap())
            .unwrap();
        let rows = store.vocabulary_rows().unwrap();
        assert!(rows.len() > 20);
        for (word, docs) in &rows {
            assert_eq!(
                *docs,
                store.phrase_docs(&crate::search::fts_phrase(word)).unwrap(),
                "{word}"
            );
        }
        let v = Vocabulary::build(rows);
        assert_eq!(v.docs("mulch"), 2);
        assert_eq!(v.docs("gardens"), 0);
        assert_eq!(v.docs("dough"), 0);
        assert_eq!(v.docs("rake"), 1);
    }
}
