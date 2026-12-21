//! Splitting a document into the spans that get embedded.
//!
//! Markdown splits at headings first, then packs sections up to the target
//! size; other text packs whole lines. Sizes match the old engine (1,024-token
//! target, 200-token overlap) so the vectors stay comparable with what the
//! benchmarks measured. Token counts are a character-based estimate, not a
//! real tokenizer: per-class counts fitted to the real one (see
//! [`estimate_tokens`]), so the gap the estimate still leaves is covered by
//! the model's own context (2,048).

use crate::corpus::RelPath;

pub const TARGET_TOKENS: usize = 1024;
pub const OVERLAP_TOKENS: usize = 200;

/// Bumped whenever the chunker's output for the same text changes shape (a
/// new split rule, a different token estimate). Folded into the index
/// signature, so an index built before the change is refused instead of
/// mixing incomparable vectors.
pub const CHUNKER_VERSION: u16 = 3;

/// A span of a document. Bytes are a half-open range into the file's UTF-8
/// text, on char boundaries; lines are 1-based and inclusive.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Chunk {
    pub byte_start: usize,
    pub byte_end: usize,
    pub line_start: usize,
    pub line_end: usize,
}

/// A run of whole lines, borrowed from the document: the unit the packer
/// assembles chunks from.
#[derive(Debug, Clone, Copy)]
struct Unit<'a> {
    text: &'a str,
    byte_start: usize,
    byte_end: usize,
    line_start: usize,
    line_end: usize,
    tokens: usize,
}

impl<'a> Unit<'a> {
    fn merge_group(group: &[Unit<'a>]) -> Unit<'a> {
        Unit {
            text: "",
            byte_start: group[0].byte_start,
            byte_end: group[group.len() - 1].byte_end,
            line_start: group[0].line_start,
            line_end: group[group.len() - 1].line_end,
            tokens: group.iter().map(|u| u.tokens).sum(),
        }
    }
}

/// Chunks of `text`, in order, covering every non-blank line at least once.
/// An empty or blank document gives no chunks.
pub fn chunk(rel: &RelPath, text: &str) -> Vec<Chunk> {
    let lines = split_lines(text);
    if lines.is_empty() {
        return Vec::new();
    }
    let units = if language(rel) == "markdown" {
        split_sections(&lines)
    } else {
        lines.clone()
    };
    pack(units)
        .into_iter()
        .map(|u| Chunk {
            byte_start: u.byte_start,
            byte_end: u.byte_end,
            line_start: u.line_start,
            line_end: u.line_end,
        })
        .collect()
}

/// One unit per non-blank line: byte end excludes the line break. Blank lines
/// are dropped: chunks need not cover them, and dropping them keeps an
/// all-blank document chunk-free. `\r` alone ends a line too (classic-Mac
/// endings), the way `\r\n` and `\n` do, so such a file is not one giant
/// unit numbered line 1.
fn split_lines(text: &str) -> Vec<Unit<'_>> {
    let mut out = Vec::new();
    let mut offset = 0usize;
    for (i, raw) in text.split_inclusive(['\n', '\r']).enumerate() {
        let trimmed = raw.trim_end_matches(['\n', '\r']);
        let start = offset;
        let end = start + trimmed.len();
        offset += raw.len();
        if trimmed.trim().is_empty() {
            continue;
        }
        // The line break is a token of its own.
        let tokens = estimate_tokens(trimmed) + 1;
        if tokens > TARGET_TOKENS {
            // A line past the target leaves `pack` no choice but one chunk
            // over the model's whole context, and embed truncates that,
            // losing the line's tail from every semantic result. Cut it into
            // pieces that fit before it reaches the packer.
            out.extend(split_oversized(text, start, end, i + 1));
        } else {
            out.push(Unit {
                text: trimmed,
                byte_start: start,
                byte_end: end,
                line_start: i + 1,
                line_end: i + 1,
                tokens,
            });
        }
    }
    out
}

/// Pieces of one line longer than the target, each within it: cuts prefer
/// whitespace and never land inside a character. Every piece keeps the line's
/// own number, so spans still point into the line they came from.
fn split_oversized(doc: &str, start: usize, end: usize, line: usize) -> Vec<Unit<'_>> {
    let mut out = Vec::new();
    let mut from = start;
    while from < end {
        let cut = next_cut(doc, from, end);
        let piece = &doc[from..cut];
        out.push(Unit {
            text: piece,
            byte_start: from,
            byte_end: cut,
            line_start: line,
            line_end: line,
            tokens: dense_estimate(piece),
        });
        from = cut;
    }
    out
}

/// Token estimate for a piece of an over-long line. A line too long for the
/// target is dense by nature — minified code and base64 measure near two
/// characters per token on the real tokenizer, and a run of random letters
/// is where the word rate undercounts most — so never more optimistic than
/// 2.5 characters per token.
/// Wide-script and emoji pieces keep their higher rates, which this takes
/// the max with.
fn dense_estimate(piece: &str) -> usize {
    let chars = piece.chars().count();
    estimate_tokens(piece).max(((chars as f32) / 2.5).ceil() as usize)
}

/// Where to cut the next piece of `doc[from..end]`: the longest prefix that
/// still fits the target, moved back to just after the last whitespace in a
/// short window so words stay whole when there is one. The estimate grows
/// monotonically with a prefix of a single line, so a binary search finds the
/// bound; one character always fits, so the cut always makes progress.
fn next_cut(doc: &str, from: usize, end: usize) -> usize {
    let first = doc[from..end].chars().next().expect("non-empty").len_utf8();
    let mut lo = from + first;
    let mut hi = end;
    while lo < hi {
        let mut mid = (lo + hi).div_ceil(2);
        while !doc.is_char_boundary(mid) {
            mid += 1;
        }
        if dense_estimate(&doc[from..mid]) <= TARGET_TOKENS {
            lo = mid;
        } else {
            hi = mid - 1;
            while !doc.is_char_boundary(hi) {
                hi -= 1;
            }
        }
    }
    debug_assert!(
        dense_estimate(&doc[from..lo]) <= TARGET_TOKENS,
        "the estimate is not monotonic over a single line"
    );
    // Whitespace within the last quarter of the piece: cutting there leaves
    // whole words on both sides. Without one in the window (minified text)
    // the longest fitting prefix stands.
    let mut window = from + (lo - from) * 3 / 4;
    while !doc.is_char_boundary(window) {
        window += 1;
    }
    let mut cut = lo;
    for (i, c) in doc[window..lo].char_indices() {
        if c.is_whitespace() {
            cut = window + i + c.len_utf8();
        }
    }
    cut
}

/// Markdown sections: a section is a heading line plus everything up to the
/// next heading of any level, ignoring headings inside fenced code blocks. A
/// section too big for one chunk is hard-split back into lines.
fn split_sections<'a>(lines: &[Unit<'a>]) -> Vec<Unit<'a>> {
    let mut sections: Vec<Vec<Unit<'_>>> = Vec::new();
    // The opening fence's marker and its length, as CommonMark has it: only
    // a run of the same character at least as long closes it. One shared
    // flag let a ``` block be closed by a ~~~ line inside it, and a heading
    // after that line started a section mid-fence.
    let mut fence: Option<(u8, usize)> = None;
    for line in lines {
        let t = line.text.trim_start();
        match (fence, fence_run(t)) {
            (None, Some(run)) => fence = Some(run),
            (Some((open, open_len)), Some((marker, len))) if marker == open && len >= open_len => {
                fence = None;
            }
            _ => {}
        }
        let is_heading = fence.is_none() && t.starts_with('#') && t[1..].starts_with([' ', '#']);
        if is_heading || sections.is_empty() {
            sections.push(vec![*line]);
        } else {
            sections.last_mut().expect("non-empty").push(*line);
        }
    }
    let mut units = Vec::new();
    for group in sections {
        let tokens: usize = group.iter().map(|u| u.tokens).sum();
        if tokens > TARGET_TOKENS {
            units.extend(group);
        } else {
            units.push(Unit::merge_group(&group));
        }
    }
    units
}

/// A fence marker opening `t`: which character and how many of it, CommonMark
/// requiring three or more. `None` when the line is no fence.
pub(crate) fn fence_run(t: &str) -> Option<(u8, usize)> {
    let first = t.as_bytes().first()?;
    if *first != b'`' && *first != b'~' {
        return None;
    }
    let len = t.as_bytes().iter().take_while(|&&b| b == *first).count();
    (len >= 3).then_some((*first, len))
}

/// Accumulate units into chunks of at most `TARGET_TOKENS`, starting each new
/// chunk with the tail of the previous one, up to `OVERLAP_TOKENS`.
fn pack(mut units: Vec<Unit<'_>>) -> Vec<Unit<'_>> {
    let mut chunks: Vec<Unit<'_>> = Vec::new();
    let mut cur: Vec<Unit<'_>> = Vec::new();
    let mut cur_tokens = 0usize;
    for unit in units.drain(..) {
        if !cur.is_empty() && cur_tokens + unit.tokens > TARGET_TOKENS {
            chunks.push(Unit::merge_group(&cur));
            let mut overlap: Vec<Unit<'_>> = Vec::new();
            let mut overlap_tokens = 0usize;
            for u in cur.iter().rev() {
                if overlap_tokens + u.tokens > OVERLAP_TOKENS {
                    break;
                }
                overlap.insert(0, *u);
                overlap_tokens += u.tokens;
            }
            cur = overlap;
            cur_tokens = overlap_tokens;
        }
        cur_tokens += unit.tokens;
        cur.push(unit);
    }
    if !cur.is_empty() {
        chunks.push(Unit::merge_group(&cur));
    }
    chunks
}

/// Estimated token count. A character-based guess, deliberately lopsided:
/// underestimating is what lets a chunk past the model's context, where embed
/// truncates it. So each class of characters is counted the way the real
/// (gemma) tokenizer spends tokens on it, on the safe side of measurement:
///
/// - a digit is a token of its own (the tokenizer splits numbers), and a
///   numeric character outside ASCII falls back to bytes, two tokens;
/// - punctuation and other symbols, close to one token each;
/// - a run of letters is a word, a token per [`LATIN_WORD`] characters
///   (per [`OTHER_WORD`] in other alphabets), and a lower-to-upper case
///   change starts a new word, the way camelCase and base64 tokenize;
/// - a run of two or more whitespace characters, one token (a single space
///   rides on the word after it);
/// - wide scripts ≈1.2 characters per token, the dense scripts (Arabic,
///   Indic and the like) ≈2, emoji and their joiners one each.
///
/// The old engine's flat ~4.8 characters per token missed digits,
/// punctuation and line breaks: vault notes with tables measured ~1.9, and
/// 11% of one vault's chunks tokenized past the context.
pub fn estimate_tokens(text: &str) -> usize {
    let mut wide = 0usize;
    let mut dense = 0usize;
    let mut single = 0usize;
    let mut punct = 0usize;
    let mut words = 0usize;
    let mut run = 0usize;
    let mut run_other = false;
    let mut run_lower = false;
    let mut spaces = 0usize;
    let end_word = |run: &mut usize, other: bool, words: &mut usize| {
        if *run > 0 {
            let rate = if other { OTHER_WORD } else { LATIN_WORD };
            *words += run.div_ceil(rate);
            *run = 0;
        }
    };
    for c in text.chars() {
        if c.is_whitespace() {
            end_word(&mut run, run_other, &mut words);
            spaces += 1;
            continue;
        }
        if spaces > 1 {
            single += 1;
        }
        spaces = 0;
        let code = c as u32;
        if is_wide_script(code) {
            end_word(&mut run, run_other, &mut words);
            wide += 1;
        } else if is_dense_script(code) {
            end_word(&mut run, run_other, &mut words);
            dense += 1;
        } else if is_symbol_ish(code) {
            // Before letters: fullwidth forms are alphabetic, and cost a
            // token each like the emoji in this class.
            end_word(&mut run, run_other, &mut words);
            single += 1;
        } else if c.is_alphabetic() {
            if run > 0 && run_lower && c.is_uppercase() {
                end_word(&mut run, run_other, &mut words);
            }
            if run == 0 {
                run_other = false;
            }
            run += 1;
            run_other |= code > 0x024F; // past Latin Extended-B
            run_lower = c.is_lowercase();
        } else {
            end_word(&mut run, run_other, &mut words);
            if c.is_ascii_digit() {
                single += 1;
            } else if c.is_numeric() {
                single += 2;
            } else {
                punct += 1;
            }
        }
    }
    end_word(&mut run, run_other, &mut words);
    if spaces > 1 {
        single += 1;
    }
    let tokens =
        wide as f32 / 1.2 + dense as f32 / 2.0 + single as f32 + punct as f32 * 0.8 + words as f32;
    tokens.ceil() as usize
}

/// Letters per token in a Latin-script word. Fitted with the other rates on
/// 88,000 chunks (a notes vault, a node_modules tree, a Python venv, the
/// bench) so the estimate is right on average for notes and a chunk at the
/// 1,024-token target stays under ~1,850 real tokens. Only exotic text still
/// overflows: tables of rare Unicode letters, which fall back to bytes.
const LATIN_WORD: usize = 6;
/// Letters per token in the other alphabets (Cyrillic, Greek and the rest
/// outside the wide and dense lists): half the Latin rate, to stay on the
/// safe side where the fit had little text.
const OTHER_WORD: usize = 3;

/// Characters from scripts whose tokenizers spend roughly one token per
/// character: Han, kana, Hangul, Thai, Lao, Khmer and Myanmar.
fn is_wide_script(code: u32) -> bool {
    matches!(code,
        0x3400..=0x4DBF     // CJK Extension A
        | 0x4E00..=0x9FFF   // CJK Unified
        | 0xF900..=0xFAFF   // CJK Compatibility Ideographs
        | 0x20000..=0x2A6DF // CJK Extension B
        | 0x3040..=0x30FF   // Hiragana, Katakana
        | 0x1100..=0x11FF   // Hangul Jamo
        | 0x3130..=0x318F   // Hangul Compatibility Jamo
        | 0xAC00..=0xD7AF   // Hangul Syllables
        | 0x0E00..=0x0E7F   // Thai
        | 0x0E80..=0x0EFF   // Lao
        | 0x1780..=0x17FF   // Khmer
        | 0x1000..=0x109F   // Myanmar
    )
}

/// Scripts the old engine left at the Latin rate although the tokenizer
/// spends ~3 characters per token on them: counted at 2, the safe side of
/// every measurement.
fn is_dense_script(code: u32) -> bool {
    matches!(code,
        0x0530..=0x05FF   // Armenian, Hebrew
        | 0x0600..=0x08FF // Arabic, Syriac, Thaana, N'Ko
        | 0x0900..=0x0DFF // Devanagari through Sinhala
        | 0x0F00..=0x0FFF // Tibetan
        | 0x10A0..=0x10FF // Georgian
        | 0x1200..=0x139F // Ethiopic
        | 0x13A0..=0x167F // Cherokee, Canadian Aboriginal
        | 0xFB50..=0xFDFF // Arabic Presentation Forms-A
        | 0xFE70..=0xFEFF // Arabic Presentation Forms-B
    )
}

/// Emoji, pictographs, and the joiners and selectors they ride on: measured
/// at one token per character (a few cost more), never lumped in with
/// English prose.
fn is_symbol_ish(code: u32) -> bool {
    matches!(code,
        0x200D            // zero-width joiner
        | 0x20E3          // combining enclosing keycap
        | 0xFE0F          // variation selector-16
        | 0x2190..=0x21FF // arrows
        | 0x2300..=0x23FF // misc technical
        | 0x25A0..=0x25FF // geometric shapes
        | 0x2600..=0x27BF // misc symbols, dingbats
        | 0x2B00..=0x2BFF // misc symbols and arrows
        | 0xFF00..=0xFF5F // fullwidth forms
        | 0x1F000..=0x1FFFF // emoji, pictographs, regional indicators
    )
}

/// The language label printed in results: "markdown", "rust", "python",
/// "typescript", "javascript", "go", "c", "cpp", "csharp", "ruby", "haskell",
/// "zig", "json", "yaml", "toml", "text". Lowercase, from the extension.
pub fn language(rel: &RelPath) -> &'static str {
    match rel.extension().as_deref() {
        Some("md") | Some("markdown") => "markdown",
        Some("rs") => "rust",
        Some("py") => "python",
        Some("ts") | Some("tsx") | Some("mts") | Some("cts") => "typescript",
        Some("js") | Some("jsx") | Some("mjs") | Some("cjs") => "javascript",
        Some("go") => "go",
        Some("c") | Some("h") => "c",
        Some("cpp") | Some("cc") | Some("cxx") | Some("hpp") | Some("hxx") => "cpp",
        Some("cs") => "csharp",
        Some("rb") => "ruby",
        Some("hs") => "haskell",
        Some("zig") => "zig",
        Some("json") => "json",
        Some("yaml") | Some("yml") => "yaml",
        Some("toml") => "toml",
        _ => "text",
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rel(p: &str) -> RelPath {
        RelPath::new(std::path::Path::new(p)).unwrap()
    }

    #[test]
    fn empty_and_blank_documents_chunk_to_nothing() {
        assert!(chunk(&rel("a.md"), "").is_empty());
        assert!(chunk(&rel("a.md"), "\n\n  \n").is_empty());
    }

    #[test]
    fn a_short_document_is_one_chunk_covering_its_lines() {
        let text = "# Title\n\nOne paragraph.\n";
        let chunks = chunk(&rel("a.md"), text);
        assert_eq!(chunks.len(), 1);
        assert_eq!(chunks[0].line_start, 1);
        assert_eq!(chunks[0].line_end, 3);
        assert_eq!(
            &text[chunks[0].byte_start..chunks[0].byte_end],
            "# Title\n\nOne paragraph."
        );
    }

    #[test]
    fn markdown_sections_split_at_headings() {
        let mut text = String::new();
        for i in 0..8 {
            text.push_str(&format!("# Section {i}\n"));
            text.push_str(&"words of body text here. ".repeat(60));
            text.push('\n');
        }
        let chunks = chunk(&rel("a.md"), &text);
        assert!(
            chunks.len() >= 2,
            "eight sections must split: {}",
            chunks.len()
        );
        // Each chunk after the first starts on a heading line or in the
        // overlap tail of the previous chunk, never mid-heading.
        for c in &chunks[1..] {
            let first = text[c.byte_start..].lines().next().unwrap();
            assert!(
                first.starts_with('#') || !first.contains("Section"),
                "chunk starts mid-content: {first:?}"
            );
        }
    }

    #[test]
    fn every_line_of_a_big_file_is_covered() {
        let mut text = String::new();
        for i in 1..=4200 {
            text.push_str(&format!(
                "Line {i}: the archivist shelves another bound volume of chronicles.\n"
            ));
        }
        let chunks = chunk(&rel("big.md"), &text);
        assert!(chunks.len() > 5);
        // Index i-1 is line i: every line of the file must fall in some chunk.
        let mut covered = vec![false; 4200];
        for c in &chunks {
            for seen in covered.iter_mut().take(c.line_end).skip(c.line_start - 1) {
                *seen = true;
            }
            assert!(c.byte_end <= text.len());
        }
        assert!(covered.iter().all(|c| *c), "some line uncovered");
    }

    #[test]
    fn lone_cr_endings_break_lines_like_lf() {
        // Classic-Mac endings: without `\r` as a break the whole file is one
        // unit numbered line 1, one chunk over the context, truncated at
        // embed time and every line number wrong.
        let text: String = (1..=400)
            .map(|i| format!("Line {i} of a classic Mac note\r"))
            .collect();
        let chunks = chunk(&rel("cr.md"), &text);
        assert_eq!(chunks.last().unwrap().line_end, 400, "line numbers");
        let mut covered = vec![false; 400];
        for c in &chunks {
            for seen in covered.iter_mut().take(c.line_end).skip(c.line_start - 1) {
                *seen = true;
            }
        }
        assert!(covered.iter().all(|b| *b), "some line in no chunk");
    }

    #[test]
    fn a_line_past_the_context_is_split_within_the_target() {
        // One ~21,000-char line: a single chunk would estimate past the
        // model's whole 2,048-token context, and embed would truncate it.
        let line: String = "unbroken paragraph of running text and more words ".repeat(400);
        let text = format!("{line}\n");
        let chunks = chunk(&rel("long.txt"), &text);
        assert!(chunks.len() > 1, "one oversized chunk: {}", chunks.len());
        let mut covered = vec![false; line.len()];
        for c in &chunks {
            assert_eq!(c.line_start, 1, "pieces must keep the line's number");
            assert_eq!(c.line_end, 1);
            let body = &text[c.byte_start..c.byte_end];
            assert!(
                estimate_tokens(body) <= TARGET_TOKENS,
                "chunk estimates {} tokens",
                estimate_tokens(body)
            );
            for seen in covered.iter_mut().take(c.byte_end).skip(c.byte_start) {
                *seen = true;
            }
        }
        assert!(
            covered.iter().all(|b| *b),
            "part of the line is in no chunk"
        );
    }

    #[test]
    fn oversized_line_pieces_never_split_a_character() {
        // Multibyte, no whitespace: cuts must fall between characters even
        // when there is no word boundary to prefer.
        let line: String = "é".repeat(12_000);
        let text = format!("{line}\n");
        let chunks = chunk(&rel("accents.txt"), &text);
        assert!(chunks.len() > 1);
        for c in &chunks {
            assert!(
                text.is_char_boundary(c.byte_start) && text.is_char_boundary(c.byte_end),
                "cut inside a character"
            );
            let body = &text[c.byte_start..c.byte_end];
            assert!(estimate_tokens(body) <= TARGET_TOKENS);
        }
        let total: usize = chunks.iter().map(|c| c.byte_end - c.byte_start).sum();
        assert!(total >= line.len(), "the line must stay covered");
    }

    #[test]
    fn token_estimate_counts_wide_scripts_at_full_rate() {
        let latin = "hello world of text"; // 19 chars
        let cjk = "山中的寺庙藏于云雾之间"; // 11 wide chars
        assert!(estimate_tokens(cjk) >= 9, "wide script undercounted");
        assert!(estimate_tokens(latin) >= 4);
        assert_eq!(estimate_tokens(""), 0);
    }

    #[test]
    fn token_estimate_does_not_undercount_emoji_or_dense_scripts() {
        // Measured on the real gemma tokenizer: emoji ≈1 token per character,
        // Arabic ≈3 characters per token. The old Latin-only rates gave 4.8
        // characters per token to both, so an at-target chunk of emoji
        // tokenized to ~5,000 tokens and embed truncated it.
        let emoji: String = "😀".repeat(100);
        assert!(estimate_tokens(&emoji) >= 100, "emoji undercounted");
        let arabic: String = "ع".repeat(4_500);
        assert!(
            estimate_tokens(&arabic) >= 4_500 / 2,
            "Arabic undercounted: {}",
            estimate_tokens(&arabic)
        );
        let devanagari: String = "क".repeat(100);
        assert!(
            estimate_tokens(&devanagari) >= 50,
            "Devanagari undercounted"
        );
    }

    #[test]
    fn plain_words_and_cjk_estimate_at_their_rates() {
        // A short word is one token, a single space is free.
        assert_eq!(estimate_tokens("hello world of text"), 4);
        assert!(estimate_tokens("山中的寺庙藏于云雾之间") >= 9);
    }

    #[test]
    fn digits_and_punctuation_are_not_counted_as_prose() {
        // The tokenizer splits numbers into digits: a markdown table of
        // scores measured ~1.9 characters per token, and the flat prose rate
        // let 11% of one vault's chunks past the context.
        assert_eq!(estimate_tokens("1234567890"), 10);
        let row = "| plain | 0.96 | 0.52 | 0.91 | 0.73 | 11.4M, 41 |";
        let chars = row.chars().count();
        assert!(
            estimate_tokens(row) * 2 >= chars,
            "a table row estimates {} tokens for {chars} chars",
            estimate_tokens(row)
        );
    }

    #[test]
    fn a_case_change_starts_a_new_word() {
        // camelCase and base64 split where the case flips; one long word
        // estimate for them undercounts.
        assert!(estimate_tokens("getElementById") >= 4);
        assert!(estimate_tokens("aGVsbG8gd29ybGQgYW5kIG1vcmU") >= 10);
    }

    #[test]
    fn every_line_break_costs_a_token() {
        // 600 one-word lines: 600 words and 600 breaks, not 600 tokens.
        let text = "word\n".repeat(600);
        let chunks = chunk(&rel("list.txt"), &text);
        assert!(chunks.len() >= 2, "1,200 tokens in one chunk");
    }

    #[test]
    fn a_fence_is_closed_only_by_its_own_marker() {
        // A ~~~ line inside a ``` block is literal text; the heading after
        // it must not start a section. The reverse pairing behaves the same.
        // Each small section arrives as one merged unit, so a section's
        // leader line is the unit's line_start (1 and 6, never 4).
        for open in ["```", "~~~"] {
            let close = if open == "```" { "~~~" } else { "```" };
            let text = format!(
                "# Head\n{open}text\n{close} not a closing fence\n# not a heading\n{open}\n# Tail\n"
            );
            let sections = split_sections(&split_lines(&text));
            let leaders: Vec<usize> = sections.iter().map(|u| u.line_start).collect();
            assert_eq!(
                leaders,
                vec![1, 6],
                "{open} fence closed by {close}: sections start at {leaders:?}"
            );
        }
    }

    #[test]
    fn a_shorter_run_of_the_same_marker_does_not_close_a_fence() {
        let text = "# Head\n````text\n```\n# not a heading\n````\n# Tail\n";
        let sections = split_sections(&split_lines(text));
        let leaders: Vec<usize> = sections.iter().map(|u| u.line_start).collect();
        assert_eq!(
            leaders,
            vec![1, 6],
            "a three-backtick line closed a four-backtick fence: sections start at {leaders:?}"
        );
    }

    #[test]
    fn an_emoji_line_cannot_slip_past_the_context() {
        // 3,000 emoji estimated at the old Latin rate fit one "target-size"
        // chunk that really tokenizes near 3,000 tokens.
        let text = format!("{}\n", "😀".repeat(3_000));
        let chunks = chunk(&rel("emoji.txt"), &text);
        assert!(chunks.len() > 1, "one chunk for 3,000 emoji");
        for c in &chunks {
            assert!(estimate_tokens(&text[c.byte_start..c.byte_end]) <= TARGET_TOKENS);
        }
    }

    #[test]
    fn minified_line_pieces_estimate_at_a_dense_rate() {
        // Dense single-line code measures near two characters per token on
        // the real tokenizer, so the prose rates would let a piece pack
        // ~4,300 characters and tokenize past the context again. Pieces of
        // an over-long line are capped at 2.5 characters per token.
        let unit = r#"function f(){return "payload"+1;};var x={a:1,b:"tag"};"#;
        let text = format!("{}\n", unit.repeat(200));
        let chunks = chunk(&rel("bundle.js"), &text);
        assert!(chunks.len() > 1);
        for c in &chunks {
            let chars = text[c.byte_start..c.byte_end].chars().count();
            assert!(
                chars <= TARGET_TOKENS * 5 / 2,
                "{chars} chars in one chunk can tokenize past the context"
            );
        }
    }
}
