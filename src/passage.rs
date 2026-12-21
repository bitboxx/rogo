//! What a chunk is embedded as.
//!
//! A chunk's span says where in the file a result points. This module says
//! what stands for that span in the embedding model, which differs from the
//! raw bytes in two ways:
//!
//! - A YAML front matter block at the top of a markdown file is left out.
//!   Properties (tags, dates, identifiers) fill the first chunk of a short
//!   note with text no question is phrased like, and pull its vector away
//!   from what the note says. The keyword index still holds the whole file.
//! - The document carries a title, for the models trained with a title slot
//!   (see `embed`): the first level-one heading of a markdown file, else its
//!   file name. A chunk from the middle of a long note no longer reaches the
//!   model without the one line that says what the note is about.
//!
//! Spans, line numbers and snippets are untouched: only the vectors change,
//! and the mode's name in the index signature (see `models::signature`) is
//! what tells an index of raw chunks apart.

use crate::chunk::{Chunk, fence_run, language};
use crate::corpus::RelPath;

/// What goes in the title slot. `Title` is what an index is built with; the
/// others are the variants it was measured against, kept selectable with
/// `ROGO_TITLE_MODE` (`off`, `strip`, `title`, `titlefm`, `path`, `folder`). Each mode
/// has its own index signature, so switching rebuilds the index instead of
/// mixing vectors, and a search must run under the mode its index was
/// built with.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TitleMode {
    /// The raw chunk, no title: what every index before this module held.
    Off,
    /// Front matter left out, no title.
    Strip,
    /// Front matter left out; the note's title.
    Title,
    /// The raw chunk, front matter and all, under the note's title: for a
    /// collection whose properties hold what questions ask about.
    TitleKeep,
    /// As `Title`, followed by the headings every part of the chunk sits
    /// under: `Title > Section > Subsection`.
    HeadingPath,
    /// As `Title`, led by the folders the file is in: `Folder > Sub > Title`.
    FolderTitle,
}

impl TitleMode {
    pub const DEFAULT: Self = Self::Title;

    /// The mode this process embeds with.
    pub fn current() -> Self {
        std::env::var("ROGO_TITLE_MODE")
            .ok()
            .and_then(|name| Self::named(&name))
            .unwrap_or(Self::DEFAULT)
    }

    fn named(name: &str) -> Option<Self> {
        match name {
            "off" => Some(Self::Off),
            "strip" => Some(Self::Strip),
            "title" => Some(Self::Title),
            "titlefm" => Some(Self::TitleKeep),
            "path" => Some(Self::HeadingPath),
            "folder" => Some(Self::FolderTitle),
            _ => None,
        }
    }

    /// The mode's name in the index signature. `None` leaves the signature
    /// as it was before titles existed: `Off` embeds exactly what those
    /// indexes hold.
    pub fn signature_tag(self) -> Option<&'static str> {
        match self {
            Self::Off => None,
            Self::Strip => Some("strip"),
            Self::Title => Some("title"),
            Self::TitleKeep => Some("titlefm"),
            Self::HeadingPath => Some("path"),
            Self::FolderTitle => Some("folder"),
        }
    }
}

/// Between the parts of a title that has more than one.
const SEPARATOR: &str = " > ";

/// Ceiling on a title, in characters. The chunker sizes a chunk to leave
/// about 200 tokens of the model's context free; a title is added on top of
/// that, so it must not be able to use them up. A long title is cut at the
/// end.
const MAX_TITLE_CHARS: usize = 200;

/// One chunk as the model sees it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Passage<'a> {
    pub title: Option<String>,
    pub text: &'a str,
}

/// The passage of every chunk of one file, in the chunks' order.
pub fn passages<'a>(
    rel: &RelPath,
    text: &'a str,
    chunks: &[Chunk],
    mode: TitleMode,
) -> Vec<Passage<'a>> {
    let raw = |c: &Chunk| &text[c.byte_start..c.byte_end];
    if mode == TitleMode::Off {
        return chunks
            .iter()
            .map(|c| Passage {
                title: None,
                text: raw(c),
            })
            .collect();
    }
    let markdown = language(rel) == "markdown";
    let body_start = if markdown { front_matter_end(text) } else { 0 };
    let outline = if markdown {
        headings(text, body_start)
    } else {
        Vec::new()
    };
    let name = file_title(rel, markdown);
    // The heading that names the note, when it has one.
    let top = outline
        .iter()
        .position(|h| h.level == 1 && !h.text.is_empty());
    let note_title = top.map_or(name.as_str(), |i| outline[i].text);

    let mut out = Vec::with_capacity(chunks.len());
    let mut prev_end = 0usize;
    for c in chunks {
        let title = match mode {
            TitleMode::Off => unreachable!("returned above"),
            TitleMode::Strip => None,
            TitleMode::Title | TitleMode::TitleKeep => Some(note_title.to_string()),
            TitleMode::HeadingPath => {
                // What the chunk adds over the one before it: the overlap
                // at its head belongs to the previous section, and would
                // shorten the shared path to nothing.
                let own_start = if prev_end < c.byte_end {
                    c.byte_start.max(prev_end)
                } else {
                    c.byte_start
                };
                let mut parts = vec![note_title];
                parts.extend(
                    shared_path(&outline, own_start, c.byte_end)
                        .into_iter()
                        .filter(|&i| Some(i) != top)
                        .map(|i| outline[i].text)
                        .filter(|t| !t.is_empty()),
                );
                Some(parts.join(SEPARATOR))
            }
            TitleMode::FolderTitle => {
                let mut parts: Vec<&str> = rel.as_str().split('/').collect();
                parts.pop();
                parts.push(note_title);
                Some(parts.join(SEPARATOR))
            }
        };
        out.push(Passage {
            title: title.map(cap),
            text: if mode == TitleMode::TitleKeep {
                raw(c)
            } else {
                without_front_matter(text, c, body_start)
            },
        });
        prev_end = c.byte_end;
    }
    out
}

/// The chunk's text from where the front matter ends. A chunk that holds
/// nothing else keeps its text: a note that is only properties is still
/// better found by them than not at all.
fn without_front_matter<'a>(text: &'a str, c: &Chunk, body_start: usize) -> &'a str {
    let raw = &text[c.byte_start..c.byte_end];
    if body_start <= c.byte_start {
        return raw;
    }
    let body = text[body_start.min(c.byte_end)..c.byte_end].trim_start_matches(['\n', '\r']);
    if body.trim().is_empty() { raw } else { body }
}

fn cap(title: String) -> String {
    match title.char_indices().nth(MAX_TITLE_CHARS) {
        Some((at, _)) => title[..at].trim_end().to_string(),
        None => title,
    }
}

/// The title a file name gives: without its extension for markdown, where
/// the name is the note's name; whole for anything else, where the
/// extension says what kind of file it is.
fn file_title(rel: &RelPath, markdown: bool) -> String {
    let name = rel.as_str().rsplit('/').next().unwrap_or_default();
    if markdown {
        std::path::Path::new(name)
            .file_stem()
            .map_or_else(|| name.to_string(), |s| s.to_string_lossy().into_owned())
    } else {
        name.to_string()
    }
}

/// Byte offset just past a YAML front matter block, 0 when the file has
/// none. The block opens with `---` on the very first line and closes with
/// the next line that is `---` or `...`; without a closing line the opener
/// is a thematic break and nothing is front matter. The first line inside
/// must read as YAML (a `key:` entry or a comment), so two thematic breaks
/// around a paragraph do not make that paragraph disappear.
pub fn front_matter_end(text: &str) -> usize {
    let bom = if text.starts_with('\u{feff}') { 3 } else { 0 };
    let mut offset = bom;
    let mut lines = text[bom..].split_inclusive('\n');
    let Some(first) = lines.next() else {
        return 0;
    };
    if first.trim_end() != "---" {
        return 0;
    }
    offset += first.len();
    let mut checked = false;
    for line in lines {
        offset += line.len();
        let t = line.trim_end();
        if t == "---" || t == "..." {
            return offset;
        }
        if !checked && !t.is_empty() {
            if !yaml_entry(t) {
                return 0;
            }
            checked = true;
        }
    }
    0
}

/// A top-level YAML mapping entry (`key:` or `key: value`) or a comment.
fn yaml_entry(line: &str) -> bool {
    if line.starts_with('#') {
        return true;
    }
    match line.split_once(':') {
        Some((key, rest)) => {
            !key.is_empty()
                && !key.starts_with(char::is_whitespace)
                && (rest.is_empty() || rest.starts_with(char::is_whitespace))
        }
        None => false,
    }
}

/// An ATX heading outside fenced code: where its line starts, its level
/// (1 to 6) and its text.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Heading<'a> {
    start: usize,
    level: usize,
    text: &'a str,
}

/// The headings of a markdown document from byte `from` on, in order.
fn headings(text: &str, from: usize) -> Vec<Heading<'_>> {
    let mut out = Vec::new();
    let mut fence: Option<(u8, usize)> = None;
    let mut offset = from;
    for raw in text[from..].split_inclusive(['\n', '\r']) {
        let start = offset;
        offset += raw.len();
        let t = raw.trim();
        match (fence, fence_run(t)) {
            (None, Some(run)) => fence = Some(run),
            (Some((open, open_len)), Some((marker, len))) if marker == open && len >= open_len => {
                fence = None;
            }
            _ => {}
        }
        if fence.is_some() {
            continue;
        }
        let level = t.bytes().take_while(|&b| b == b'#').count();
        if !(1..=6).contains(&level) {
            continue;
        }
        let rest = &t[level..];
        if !(rest.is_empty() || rest.starts_with([' ', '\t'])) {
            continue; // `#tag`, not a heading
        }
        out.push(Heading {
            start,
            level,
            text: heading_text(rest),
        });
    }
    out
}

/// A heading's text without the optional closing run of `#`.
fn heading_text(rest: &str) -> &str {
    let s = rest.trim();
    let open = s.trim_end_matches('#');
    if open.len() < s.len() && (open.is_empty() || open.ends_with([' ', '\t'])) {
        open.trim_end()
    } else {
        s
    }
}

/// The headings that every line of `text[start..end]` sits under, outermost
/// first, as indexes into `outline`: the path in force at `start`, cut back
/// to what each later heading in the range leaves standing.
fn shared_path(outline: &[Heading<'_>], start: usize, end: usize) -> Vec<usize> {
    let mut stack: Vec<usize> = Vec::new();
    let mut shared: Option<usize> = None;
    for (i, h) in outline.iter().enumerate() {
        if h.start >= end {
            break;
        }
        // A heading on the range's first line opens it; one after that
        // starts another section inside it.
        if h.start > start && shared.is_none() {
            shared = Some(stack.len());
        }
        while stack
            .last()
            .is_some_and(|&top| outline[top].level >= h.level)
        {
            stack.pop();
        }
        if let Some(len) = shared.as_mut() {
            *len = (*len).min(stack.len());
        }
        stack.push(i);
    }
    let len = shared.unwrap_or(stack.len());
    stack.truncate(len);
    stack
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chunk::chunk;

    fn rel(p: &str) -> RelPath {
        RelPath::new(std::path::Path::new(p)).unwrap()
    }

    fn one(path: &str, text: &str, mode: TitleMode) -> (Option<String>, String) {
        let rel = rel(path);
        let chunks = chunk(&rel, text);
        assert_eq!(chunks.len(), 1, "the fixture must be one chunk");
        let p = passages(&rel, text, &chunks, mode).remove(0);
        (p.title, p.text.to_string())
    }

    const NOTE: &str = "---\ntags:\n  - harbour\ncreated: 2001-02-03\n---\n\n# Tide tables\n\nHigh water at noon.\n";

    #[test]
    fn off_is_the_raw_chunk_with_no_title() {
        let (title, text) = one("log/tides.md", NOTE, TitleMode::Off);
        assert_eq!(title, None);
        assert_eq!(text, NOTE.trim_end());
    }

    #[test]
    fn front_matter_is_left_out_of_the_text() {
        for mode in [
            TitleMode::Strip,
            TitleMode::Title,
            TitleMode::HeadingPath,
            TitleMode::FolderTitle,
        ] {
            let (_, text) = one("log/tides.md", NOTE, mode);
            assert_eq!(text, "# Tide tables\n\nHigh water at noon.", "{mode:?}");
        }
    }

    #[test]
    fn a_title_can_come_with_the_front_matter_kept() {
        // The properties of a note can hold what a question names, so one
        // mode gives the title and leaves the text as it is in the file.
        let (title, text) = one("log/tides.md", NOTE, TitleMode::TitleKeep);
        assert_eq!(title.as_deref(), Some("Tide tables"));
        assert_eq!(text, NOTE.trim_end());
        // A YAML comment in the block is not taken for the note's heading.
        let commented = "---\n# generated\nport: Lisbon\n---\n\nBody only.\n";
        let (title, text) = one("ships/Aurora.md", commented, TitleMode::TitleKeep);
        assert_eq!(title.as_deref(), Some("Aurora"));
        assert_eq!(text, commented.trim_end());
    }

    #[test]
    fn the_title_is_the_first_level_one_heading() {
        let (title, _) = one("log/tides.md", NOTE, TitleMode::Title);
        assert_eq!(title.as_deref(), Some("Tide tables"));
        assert_eq!(one("log/tides.md", NOTE, TitleMode::Strip).0, None);
    }

    #[test]
    fn without_a_heading_the_file_name_is_the_title() {
        let text = "## Only a section\n\nNo top heading here.\n";
        let (title, _) = one("log/Harbour log.md", text, TitleMode::Title);
        assert_eq!(title.as_deref(), Some("Harbour log"));
    }

    #[test]
    fn a_file_that_is_not_markdown_is_titled_by_its_whole_name() {
        // And its text is never searched for front matter.
        let text = "---\nkey: value\n---\nbody\n";
        let (title, body) = one("bin/rotate.sh", text, TitleMode::Title);
        assert_eq!(title.as_deref(), Some("rotate.sh"));
        assert_eq!(body, text.trim_end());
        let (title, _) = one("bin/rotate.sh", text, TitleMode::FolderTitle);
        assert_eq!(title.as_deref(), Some("bin > rotate.sh"));
    }

    #[test]
    fn folders_lead_the_title_in_folder_mode() {
        let (title, _) = one("log/2001/tides.md", NOTE, TitleMode::FolderTitle);
        assert_eq!(title.as_deref(), Some("log > 2001 > Tide tables"));
        let (title, _) = one("tides.md", NOTE, TitleMode::FolderTitle);
        assert_eq!(title.as_deref(), Some("Tide tables"));
    }

    #[test]
    fn a_heading_inside_a_fence_or_a_tag_is_not_a_title() {
        let text = "#harbour #tides\n\n```\n# not a heading\n```\n\n# Real title #\n\nBody.\n";
        let (title, _) = one("a.md", text, TitleMode::Title);
        assert_eq!(title.as_deref(), Some("Real title"));
    }

    #[test]
    fn a_note_that_is_only_front_matter_keeps_it() {
        let text = "---\nport: Lisbon\nberth: 12\n---\n";
        let (title, body) = one("ships/Aurora.md", text, TitleMode::Title);
        assert_eq!(title.as_deref(), Some("Aurora"));
        assert_eq!(body, text.trim_end());
    }

    #[test]
    fn front_matter_needs_an_opening_first_line_a_closing_line_and_yaml() {
        assert_eq!(front_matter_end("---\nkey: v\n---\nbody"), 15);
        assert_eq!(front_matter_end("---\r\nkey: v\r\n...\r\nbody"), 18);
        assert_eq!(
            front_matter_end("\u{feff}---\n# c\nk:\n  - a\n---\nbody"),
            24
        );
        assert_eq!(front_matter_end("---\n---\nbody"), 8);
        // Not on the first line, never closed, or prose between two rules.
        assert_eq!(front_matter_end("\n---\nkey: v\n---\n"), 0);
        assert_eq!(front_matter_end("---\nkey: v\nbody\n"), 0);
        assert_eq!(front_matter_end("---\nA paragraph of prose.\n---\n"), 0);
        assert_eq!(front_matter_end(""), 0);
    }

    /// A long note: three sections under the title, the second with two
    /// subsections, each section too big to share a chunk with the next.
    fn long_note() -> String {
        let body = "the pilot boards at the outer buoy and stays to the quay. ".repeat(70);
        format!(
            "# Port guide\n\nIntro.\n\n## Approach\n\n{body}\n\n## Berths\n\n### North quay\n\n{body}\n\n\
             ### South quay\n\n{body}\n\n## Fees\n\n{body}\n"
        )
    }

    #[test]
    fn the_heading_path_names_what_the_whole_chunk_sits_under() {
        let text = long_note();
        let rel = rel("guide.md");
        let chunks = chunk(&rel, &text);
        let titles: Vec<String> = passages(&rel, &text, &chunks, TitleMode::HeadingPath)
            .into_iter()
            .map(|p| p.title.unwrap())
            .collect();
        assert_eq!(
            titles,
            [
                // The intro and the first section: only the note is shared.
                "Port guide",
                // The section's own heading line and its first subsection.
                "Port guide > Berths",
                "Port guide > Berths > South quay",
                "Port guide > Fees",
            ]
        );
        // Plain title mode gives every chunk the same one.
        for p in passages(&rel, &text, &chunks, TitleMode::Title) {
            assert_eq!(p.title.as_deref(), Some("Port guide"));
        }
    }

    #[test]
    fn a_chunk_spanning_sibling_sections_is_titled_by_their_parent() {
        let text =
            "# Port guide\n\n## Berths\n\n### North quay\n\nShort.\n\n### South quay\n\nShort.\n";
        let (title, _) = one("guide.md", text, TitleMode::HeadingPath);
        assert_eq!(title.as_deref(), Some("Port guide"));

        let outline = headings(text, 0);
        let at = |needle: &str| text.find(needle).unwrap();
        let path = |from: usize, to: usize| -> Vec<&str> {
            shared_path(&outline, from, to)
                .into_iter()
                .map(|i| outline[i].text)
                .collect()
        };
        assert_eq!(
            path(at("### North"), text.len()),
            ["Port guide", "Berths"],
            "two subsections share their section"
        );
        assert_eq!(
            path(at("### South"), text.len()),
            ["Port guide", "Berths", "South quay"]
        );
        assert_eq!(path(at("Short."), at("### South")), {
            ["Port guide", "Berths", "North quay"]
        });
    }

    #[test]
    fn a_mode_is_named_as_the_environment_spells_it() {
        for (name, mode) in [
            ("off", TitleMode::Off),
            ("strip", TitleMode::Strip),
            ("title", TitleMode::Title),
            ("titlefm", TitleMode::TitleKeep),
            ("path", TitleMode::HeadingPath),
            ("folder", TitleMode::FolderTitle),
        ] {
            assert_eq!(TitleMode::named(name), Some(mode));
        }
        assert_eq!(TitleMode::named("Title"), None);
        assert_eq!(TitleMode::named(""), None);
    }

    #[test]
    fn a_title_cannot_outgrow_its_ceiling() {
        let text = format!("# {}\n\nBody.\n", "long ".repeat(100));
        let (title, _) = one("a.md", &text, TitleMode::Title);
        let title = title.unwrap();
        assert!(title.chars().count() <= MAX_TITLE_CHARS, "{}", title.len());
        assert!(title.starts_with("long long"));
    }
}
