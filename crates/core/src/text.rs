use regex::Regex;
use std::collections::BTreeSet;
use std::sync::LazyLock;
use unicode_normalization::UnicodeNormalization;
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Eq, Serialize)]
pub struct TextCleaningOptions {
    pub enabled: bool,
    pub strip_markdown: bool,
    pub strip_html: bool,
    pub strip_code_blocks: bool,
    pub strip_special_characters: bool,
    pub normalize_whitespace: bool,
}

impl Default for TextCleaningOptions {
    fn default() -> Self {
        Self {
            enabled: true,
            strip_markdown: true,
            strip_html: true,
            strip_code_blocks: true,
            strip_special_characters: true,
            normalize_whitespace: true,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CleanedText {
    pub text: String,
    pub source_format: &'static str,
    pub removed_code_blocks: usize,
    pub normalized_whitespace: bool,
    pub list_item_start_offsets: Vec<usize>,
    pub paragraph_break_start_offsets: Vec<usize>,
}

static HTML_MARKER: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)<(?:html|body|p|div|article|section|h[1-6]|ul|ol|li|br|table|pre)\b").unwrap()
});
static HTML_HIDDEN: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
        r"(?is)<!--.*?-->|<script\b[^>]*>.*?</script\s*>|<style\b[^>]*>.*?</style\s*>|<head\b[^>]*>.*?</head\s*>|<noscript\b[^>]*>.*?</noscript\s*>|<template\b[^>]*>.*?</template\s*>|<svg\b[^>]*>.*?</svg\s*>|<canvas\b[^>]*>.*?</canvas\s*>|<iframe\b[^>]*>.*?</iframe\s*>|<object\b[^>]*>.*?</object\s*>",
    )
    .unwrap()
});
static HTML_PRE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?is)<pre\b[^>]*>.*?</pre\s*>").unwrap());
static HTML_HEADINGS: LazyLock<[Regex; 6]> = LazyLock::new(|| {
    [
        Regex::new(r"(?is)<h1\b[^>]*>(.*?)</h1\s*>").unwrap(),
        Regex::new(r"(?is)<h2\b[^>]*>(.*?)</h2\s*>").unwrap(),
        Regex::new(r"(?is)<h3\b[^>]*>(.*?)</h3\s*>").unwrap(),
        Regex::new(r"(?is)<h4\b[^>]*>(.*?)</h4\s*>").unwrap(),
        Regex::new(r"(?is)<h5\b[^>]*>(.*?)</h5\s*>").unwrap(),
        Regex::new(r"(?is)<h6\b[^>]*>(.*?)</h6\s*>").unwrap(),
    ]
});
static HTML_BLOCKS: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)</?(?:p|div|main|section|article|header|footer|nav|aside|h[1-6]|blockquote|pre|address|figure|figcaption|details|summary|fieldset|legend|dl|dt|dd|ul|ol|table|caption|form)\b[^>]*>").unwrap()
});
static HTML_LI_OPEN: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"(?i)<li\b[^>]*>").unwrap());
static HTML_TR_OPEN: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"(?i)<tr\b[^>]*>").unwrap());
static HTML_LI_TR_CLOSE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)</(?:li|tr)\s*>").unwrap());
static HTML_BR: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"(?i)<br\b[^>]*>").unwrap());
static HTML_HR: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"(?i)<hr\b[^>]*>").unwrap());
static HTML_CELL_OPEN: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)<(?:td|th)\b[^>]*>").unwrap());
static HTML_CELL_CLOSE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)</(?:td|th)\s*>").unwrap());
static HTML_TAG: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"(?s)<[^>]+>").unwrap());

static MD_HORIZONTAL_RULE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^(?:(?:[-*_])\s*){3,}$|^=+$").unwrap());
static MD_BULLET: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"^[-*+•][\p{Zs}\t]+").unwrap());
static MD_NUMBERED_LIST: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^\p{Nd}+[.)][\p{Zs}\t]+").unwrap());
static MD_HEADING: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"^#{1,6}\s+").unwrap());
static MD_BLOCKQUOTE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"^>\s?").unwrap());
static MD_IMAGE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"!\[([^\]]*)\]\([^)]+\)").unwrap());
static MD_LINK: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"\[([^\]]+)\]\([^)]+\)").unwrap());
static MD_BLOCK_MARKER: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?m)^[ \t]*(?:[-*+•][\p{Zs}\t]+|\p{Nd}+[.)][\p{Zs}\t]+|#{1,6}\s|>\s)").unwrap()
});

static RIGHT_ARROW: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"[ \t]*→[\u{FE0E}\u{FE0F}]?[ \t]*").unwrap());
static SPACE_RUN: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"[\p{Zs}\t]+").unwrap());
static AROUND_NEWLINE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"[ \t]*\n[ \t]*").unwrap());
static NEWLINE_RUN: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"\n+").unwrap());
static BLANK_LINE_SEP: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"(?:\n[ \t]*){2,}").unwrap());

pub fn clean_text(input: &str, options: TextCleaningOptions) -> CleanedText {
    let sanitized = sanitize_newlines(input);
    if !options.enabled {
        return CleanedText {
            text: sanitized.trim().to_owned(),
            source_format: "Plain text",
            removed_code_blocks: 0,
            normalized_whitespace: false,
            list_item_start_offsets: Vec::new(),
            paragraph_break_start_offsets: Vec::new(),
        };
    }

    let list_marker = unique_marker(&sanitized, "\u{E000}SAYITLIST\u{E001}");
    let break_marker = unique_marker(&sanitized, "\u{E000}SAYITBREAK\u{E001}");

    let (parsed_text, source_format, removed_code_blocks) =
        clean_plain_text(&sanitized, options, &list_marker, &break_marker);

    let with_block_breaks =
        mark_unpunctuated_blank_line_blocks(&parsed_text, &list_marker, &break_marker);
    let shifted_pre = shift_markers_past_whitespace(&with_block_breaks, &list_marker, &break_marker);
    let normalized = normalize(shifted_pre, options);
    let shifted_post = shift_markers_past_whitespace(&normalized, &list_marker, &break_marker);
    let trimmed = shifted_post.trim();

    let (extracted_text, raw_list_offsets, raw_break_offsets) =
        extract_markers(trimmed, &list_marker, &break_marker);
    let text = extracted_text.trim().to_owned();

    let unnormalized_plain = parsed_text
        .replace(&list_marker, "")
        .replace(&break_marker, "");
    let char_count = text.chars().count();
    let list_item_start_offsets: Vec<usize> = raw_list_offsets
        .into_iter()
        .filter(|&offset| offset < char_count)
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();
    let paragraph_break_start_offsets: Vec<usize> = raw_break_offsets
        .into_iter()
        .filter(|&offset| offset > 0 && offset < char_count)
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();

    CleanedText {
        normalized_whitespace: text != unnormalized_plain,
        text,
        source_format,
        removed_code_blocks,
        list_item_start_offsets,
        paragraph_break_start_offsets,
    }
}

fn sanitize_newlines(input: &str) -> String {
    if input.contains('\r') {
        input.replace("\r\n", "\n").replace('\r', "\n")
    } else {
        input.to_owned()
    }
}

fn unique_marker(input: &str, base: &str) -> String {
    let mut marker = base.to_owned();
    while input.contains(&marker) {
        marker.push('X');
    }
    marker
}

fn clean_plain_text(
    input: &str,
    options: TextCleaningOptions,
    list_marker: &str,
    break_marker: &str,
) -> (String, &'static str, usize) {
    let detection_input = input.trim();
    let has_fences = contains_fence(detection_input);

    // Code examples may contain HTML; classify enclosing fences first.
    if !has_fences && looks_like_html(detection_input) {
        if options.strip_html {
            let (text, removed) = clean_html(detection_input, options, list_marker, break_marker);
            return (text, "HTML", removed);
        }
        let (text, removed) = remove_html_code_blocks(input, options.strip_code_blocks);
        return (text, "HTML", removed);
    }

    if has_fences || looks_like_markdown(detection_input) {
        if options.strip_markdown {
            let (stripped, removed) =
                strip_markdown_blocks(detection_input, options.strip_code_blocks);
            let parsed = parse_markdown(&stripped, list_marker, break_marker);
            return (parsed, "Markdown", removed);
        }
        if options.strip_code_blocks {
            let (stripped, removed) = remove_fenced_code(detection_input);
            return (stripped, "Markdown", removed);
        }
    }

    (input.to_owned(), "Plain text", 0)
}

fn looks_like_html(text: &str) -> bool {
    text.contains('<') && HTML_MARKER.is_match(text)
}

fn looks_like_markdown(text: &str) -> bool {
    if MD_BLOCK_MARKER.is_match(text) || MD_LINK.is_match(text) {
        return true;
    }
    if has_inline_code_span(text) {
        return true;
    }
    for line in text.lines() {
        if line_has_inline_markdown(line) {
            return true;
        }
    }
    false
}

fn clean_html(
    input: &str,
    options: TextCleaningOptions,
    list_marker: &str,
    break_marker: &str,
) -> (String, usize) {
    let value = HTML_HIDDEN.replace_all(input, "").into_owned();
    let (mut source, removed) = remove_html_code_blocks(&value, options.strip_code_blocks);

    let boundary = unique_marker(&source, "\u{E002}SAYITBOUNDARY\u{E003}");
    let double_boundary = format!("{boundary}{boundary}");

    source = mark_html_headings(&source, &double_boundary, break_marker);
    source = HTML_BLOCKS
        .replace_all(&source, double_boundary.as_str())
        .into_owned();
    let li_replacement = format!("{boundary}{list_marker}");
    source = HTML_LI_OPEN
        .replace_all(&source, li_replacement.as_str())
        .into_owned();
    source = HTML_TR_OPEN.replace_all(&source, "").into_owned();
    source = HTML_LI_TR_CLOSE
        .replace_all(&source, boundary.as_str())
        .into_owned();
    source = HTML_BR.replace_all(&source, boundary.as_str()).into_owned();
    source = HTML_HR
        .replace_all(&source, double_boundary.as_str())
        .into_owned();
    source = HTML_CELL_OPEN.replace_all(&source, "").into_owned();
    source = HTML_CELL_CLOSE.replace_all(&source, " ").into_owned();

    let without_tags = HTML_TAG.replace_all(&source, "");
    let decoded = html_escape::decode_html_entities(&without_tags).into_owned();
    let restored = decoded.replace(&boundary, "\n");
    (restored, removed)
}

fn remove_html_code_blocks(source: &str, strip_code_blocks: bool) -> (String, usize) {
    if !strip_code_blocks {
        return (source.to_owned(), 0);
    }
    let count = HTML_PRE.find_iter(source).count();
    if count == 0 {
        return (source.to_owned(), 0);
    }
    (HTML_PRE.replace_all(source, "<br><br>").into_owned(), count)
}

fn mark_html_headings(source: &str, double_boundary: &str, break_marker: &str) -> String {
    if break_marker.is_empty() {
        return source.to_owned();
    }
    let mut current = source.to_owned();
    for regex in HTML_HEADINGS.iter() {
        if !regex.is_match(&current) {
            continue;
        }
        current = regex
            .replace_all(&current, |caps: &regex::Captures<'_>| {
                let inner = caps.get(1).map(|m| m.as_str()).unwrap_or("");
                let stripped = HTML_TAG.replace_all(inner, "");
                let plain = html_escape::decode_html_entities(&stripped);
                if plain.trim().is_empty() {
                    double_boundary.to_owned()
                } else {
                    format!("{double_boundary}{break_marker}{inner}{break_marker}{double_boundary}")
                }
            })
            .into_owned();
    }
    current
}

fn opening_fence(line: &str) -> Option<(char, usize)> {
    let trimmed = line.trim_start_matches([' ', '\t']);
    let first = trimmed.chars().next()?;
    if first != '`' && first != '~' {
        return None;
    }
    let count = trimmed.chars().take_while(|&c| c == first).count();
    (count >= 3).then_some((first, count))
}

fn closes_fence(line: &str, fence: (char, usize)) -> bool {
    let trimmed = line.trim_matches([' ', '\t']);
    let mut count = 0;
    for ch in trimmed.chars() {
        if ch != fence.0 {
            return false;
        }
        count += 1;
    }
    count >= fence.1
}

fn contains_fence(input: &str) -> bool {
    input.lines().any(|line| opening_fence(line).is_some())
}

fn strip_markdown_blocks(input: &str, strip_code_blocks: bool) -> (String, usize) {
    let mut working = input;
    if let Some(rest) = working.strip_prefix("---\n")
        && let Some(end) = rest.find("\n---\n")
    {
        working = &rest[end + 5..];
    }
    if !strip_code_blocks {
        return (working.to_owned(), 0);
    }
    remove_fenced_code(working)
}

fn remove_fenced_code(input: &str) -> (String, usize) {
    let mut output = Vec::new();
    let mut fence: Option<(char, usize)> = None;
    let mut removed = 0;
    for line in input.split('\n') {
        if let Some(open) = fence {
            if closes_fence(line, open) {
                fence = None;
                output.push("");
            }
            continue;
        }
        if let Some(open) = opening_fence(line) {
            fence = Some(open);
            removed += 1;
            output.push("");
        } else {
            output.push(line);
        }
    }
    (output.join("\n"), removed)
}

fn parse_markdown(input: &str, list_marker: &str, break_marker: &str) -> String {
    let mut fence: Option<(char, usize)> = None;
    let mut out = String::with_capacity(input.len());
    for (idx, line) in input.split('\n').enumerate() {
        if idx > 0 {
            out.push('\n');
        }
        if let Some(open) = fence {
            if closes_fence(line, open) {
                fence = None;
            }
            out.push_str(line);
            continue;
        }
        if let Some(open) = opening_fence(line) {
            fence = Some(open);
            out.push_str(line);
            continue;
        }
        out.push_str(&clean_markdown_line(line, list_marker, break_marker));
    }
    out
}

fn clean_markdown_line(line: &str, list_marker: &str, break_marker: &str) -> String {
    let trimmed = line.trim();
    if trimmed.is_empty() {
        return String::new();
    }
    if matches!(trimmed.chars().next(), Some('-' | '*' | '_' | '='))
        && MD_HORIZONTAL_RULE.is_match(trimmed)
    {
        return String::new();
    }

    let mut working = trimmed;
    let mut prefix = String::new();
    if let Some(m) = MD_BULLET.find(working) {
        prefix.push_str(list_marker);
        working = &working[m.end()..];
    } else if let Some(m) = MD_NUMBERED_LIST.find(working) {
        prefix.push_str(list_marker);
        prefix.push_str(m.as_str());
        working = &working[m.end()..];
    }

    let mut is_heading = false;
    if working.starts_with('#')
        && let Some(m) = MD_HEADING.find(working)
    {
        is_heading = true;
        working = &working[m.end()..];
    }
    while working.starts_with('>') {
        if let Some(m) = MD_BLOCKQUOTE.find(working) {
            working = &working[m.end()..];
        } else {
            break;
        }
    }

    let cleaned = clean_markdown_code_spans(working);
    if is_heading && !cleaned.trim().is_empty() {
        format!("{break_marker}{prefix}{cleaned}{break_marker}")
    } else {
        format!("{prefix}{cleaned}")
    }
}

fn has_inline_code_span(input: &str) -> bool {
    for line in input.lines() {
        let bytes = line.as_bytes();
        let mut i = 0;
        while i < bytes.len() {
            if bytes[i] == b'`' && (i == 0 || bytes[i - 1] != b'\\') {
                let mut j = i;
                while j < bytes.len() && bytes[j] == b'`' {
                    j += 1;
                }
                let run = j - i;
                if find_closing_backticks(bytes, j, run).is_some() {
                    return true;
                }
                i = j;
            } else {
                i += 1;
            }
        }
    }
    false
}

fn find_closing_backticks(bytes: &[u8], start: usize, run: usize) -> Option<usize> {
    let mut k = start;
    while k < bytes.len() {
        if bytes[k] == b'`' {
            let mut end = k;
            while end < bytes.len() && bytes[end] == b'`' {
                end += 1;
            }
            if end - k == run && k > start {
                return Some(k);
            }
            k = end;
        } else {
            k += 1;
        }
    }
    None
}

fn clean_markdown_code_spans(input: &str) -> String {
    if !input.contains('`') {
        return clean_markdown_inline(input);
    }
    let bytes = input.as_bytes();
    let mut output = String::with_capacity(input.len());
    let mut cursor = 0;
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'`' && (i == 0 || bytes[i - 1] != b'\\') {
            let mut j = i;
            while j < bytes.len() && bytes[j] == b'`' {
                j += 1;
            }
            let run = j - i;
            if let Some(close) = find_closing_backticks(bytes, j, run) {
                output.push_str(&clean_markdown_inline(&input[cursor..i]));
                output.push_str(&input[j..close]);
                cursor = close + run;
                i = cursor;
                continue;
            }
            i = j;
        } else {
            i += 1;
        }
    }
    output.push_str(&clean_markdown_inline(&input[cursor..]));
    output
}

fn line_has_inline_markdown(line: &str) -> bool {
    if line.contains('*')
        && (has_delimited(line, "**", false) || has_delimited(line, "*", false))
    {
        return true;
    }
    if line.contains('_') && (has_delimited(line, "__", true) || has_delimited(line, "_", true)) {
        return true;
    }
    if line.contains("~~") && has_delimited(line, "~~", false) {
        return true;
    }
    false
}

fn clean_markdown_inline(input: &str) -> String {
    let mut working = input.to_owned();
    if working.contains('[') && working.contains('(') {
        if working.contains("![") {
            working = MD_IMAGE.replace_all(&working, "$1").into_owned();
        }
        working = MD_LINK.replace_all(&working, "$1").into_owned();
    }
    if working.contains('*') {
        if working.contains("**") {
            working = strip_delimited(&working, "**", false);
        }
        if working.contains('*') {
            working = strip_delimited(&working, "*", false);
        }
    }
    if working.contains('_') {
        if working.contains("__") {
            working = strip_delimited(&working, "__", true);
        }
        if working.contains('_') {
            working = strip_delimited(&working, "_", true);
        }
    }
    if working.contains("~~") {
        working = strip_delimited(&working, "~~", false);
    }
    working
}

fn is_word_char(ch: char) -> bool {
    ch.is_alphanumeric() || ch == '_'
}

fn has_delimited(input: &str, delim: &str, word_boundary: bool) -> bool {
    strip_delimited(input, delim, word_boundary) != input
}

/// Strip strict inline Markdown delimiters (`**`, `*`, `__`, `_`, `~~`) without
/// touching spaced arithmetic (`2 * 3 * 4`), snake_case identifiers (`file_name`),
/// or backslash-escaped delimiters (`\*literal\*`).
fn strip_delimited(input: &str, delim: &str, word_boundary: bool) -> String {
    let dlen = delim.len();
    let dch = delim.chars().next().unwrap();
    let dbyte = delim.as_bytes()[0];
    let bytes = input.as_bytes();
    let mut out = String::with_capacity(input.len());
    let mut i = 0;

    while i < bytes.len() {
        if bytes[i..].starts_with(delim.as_bytes()) {
            let prev_char = input[..i].chars().next_back();
            let escaped = prev_char == Some('\\');
            let boundary_ok = !word_boundary || !prev_char.is_some_and(is_word_char);
            let after_open = i + dlen;
            let first_inner = input[after_open..].chars().next();
            let open_ok = !escaped
                && boundary_ok
                && first_inner.is_some_and(|c| !c.is_whitespace() && c != dch && c != '\\');

            if open_ok {
                // Inner content cannot contain `dch` or newline, so the matching
                // close must occur at the next `dbyte` on the same line.
                let mut k = after_open;
                let mut matched_close = None;
                while k < bytes.len() {
                    if bytes[k] == b'\n' {
                        break;
                    }
                    if bytes[k] == dbyte {
                        if bytes[k..].starts_with(delim.as_bytes()) {
                            let last_inner = input[after_open..k].chars().next_back();
                            let after_close = input[k + dlen..].chars().next();
                            let close_ok = last_inner
                                .is_some_and(|c| !c.is_whitespace() && c != dch && c != '\\')
                                && (!word_boundary || !after_close.is_some_and(is_word_char));
                            if close_ok {
                                matched_close = Some(k);
                            }
                        }
                        break;
                    }
                    k += 1;
                }
                if let Some(close) = matched_close {
                    out.push_str(&input[after_open..close]);
                    i = close + dlen;
                    continue;
                }
            }
            out.push_str(delim);
            i += dlen;
        } else {
            let ch = input[i..].chars().next().unwrap();
            out.push(ch);
            i += ch.len_utf8();
        }
    }
    out
}

fn ends_with_terminal_punctuation(text: &str) -> bool {
    for ch in text.chars().rev() {
        if ch.is_whitespace() || matches!(ch, '"' | '\'' | '\u{201D}' | '\u{2019}' | ')' | ']' | '\u{00BB}') {
            continue;
        }
        return matches!(
            ch,
            '.' | '!' | '?' | '\u{2026}' | '\u{3002}' | '\u{FF01}' | '\u{FF1F}'
        );
    }
    false
}

fn mark_unpunctuated_blank_line_blocks(
    input: &str,
    list_marker: &str,
    break_marker: &str,
) -> String {
    let mut canonical = sanitize_newlines(input);
    if canonical.contains('\u{2029}') {
        canonical = canonical.replace('\u{2029}', "\n\n");
    }
    if canonical.contains('\u{000C}') {
        canonical = canonical.replace('\u{000C}', "\n\n");
    }
    if !canonical.contains('\n') {
        return input.to_owned();
    }

    let mut blocks = Vec::new();
    let mut separators = Vec::new();
    let mut cursor = 0;
    for m in BLANK_LINE_SEP.find_iter(&canonical) {
        blocks.push(&canonical[cursor..m.start()]);
        separators.push(m.as_str());
        cursor = m.end();
    }
    if separators.is_empty() {
        return input.to_owned();
    }
    blocks.push(&canonical[cursor..]);

    let mut break_before = BTreeSet::new();
    for (index, block) in blocks.iter().enumerate() {
        if block.contains(list_marker) {
            continue;
        }
        let without_break = if block.contains(break_marker) {
            block.replace(break_marker, "")
        } else {
            (*block).to_owned()
        };
        let content = without_break.trim();
        if content.is_empty() || ends_with_terminal_punctuation(content) {
            continue;
        }
        if index > 0 {
            break_before.insert(index);
        }
        if index + 1 < blocks.len() {
            break_before.insert(index + 1);
        }
    }
    if break_before.is_empty() {
        return input.to_owned();
    }

    let mut output = String::with_capacity(canonical.len() + break_before.len() * break_marker.len());
    for (index, block) in blocks.iter().enumerate() {
        if break_before.contains(&index) {
            output.push_str(break_marker);
        }
        output.push_str(block);
        if let Some(sep) = separators.get(index) {
            output.push_str(sep);
        }
    }
    output
}

fn shift_markers_past_whitespace(input: &str, list_marker: &str, break_marker: &str) -> String {
    if !input.contains(list_marker) && !input.contains(break_marker) {
        return input.to_owned();
    }
    let mut current = input.to_owned();
    loop {
        let mut next = String::with_capacity(current.len());
        let mut i = 0;
        let mut changed = false;
        while i < current.len() {
            let start = i;
            while current[i..].starts_with(list_marker) || current[i..].starts_with(break_marker) {
                if current[i..].starts_with(list_marker) {
                    i += list_marker.len();
                } else {
                    i += break_marker.len();
                }
            }
            if i > start {
                let markers = &current[start..i];
                let ws_start = i;
                while let Some(ch) = current[i..].chars().next() {
                    if ch.is_whitespace() {
                        i += ch.len_utf8();
                    } else {
                        break;
                    }
                }
                if i > ws_start {
                    next.push_str(&current[ws_start..i]);
                    next.push_str(markers);
                    changed = true;
                } else {
                    next.push_str(markers);
                }
            } else {
                let ch = current[i..].chars().next().unwrap();
                next.push(ch);
                i += ch.len_utf8();
            }
        }
        if !changed {
            return next;
        }
        current = next;
    }
}

fn extract_markers(
    input: &str,
    list_marker: &str,
    break_marker: &str,
) -> (String, Vec<usize>, Vec<usize>) {
    let has_list = input.contains(list_marker);
    let has_break = input.contains(break_marker);
    if !has_list && !has_break {
        return (input.to_owned(), Vec::new(), Vec::new());
    }
    let mut text = String::with_capacity(input.len());
    let mut char_count = 0usize;
    let mut list_offsets = Vec::new();
    let mut break_offsets = Vec::new();
    let mut cursor = 0;
    while cursor < input.len() {
        let list_pos = if has_list {
            input[cursor..].find(list_marker).map(|p| cursor + p)
        } else {
            None
        };
        let break_pos = if has_break {
            input[cursor..].find(break_marker).map(|p| cursor + p)
        } else {
            None
        };
        match (list_pos, break_pos) {
            (None, None) => {
                text.push_str(&input[cursor..]);
                break;
            }
            (Some(lp), None) => {
                let seg = &input[cursor..lp];
                text.push_str(seg);
                char_count += seg.chars().count();
                list_offsets.push(char_count);
                cursor = lp + list_marker.len();
            }
            (None, Some(bp)) => {
                let seg = &input[cursor..bp];
                text.push_str(seg);
                char_count += seg.chars().count();
                break_offsets.push(char_count);
                cursor = bp + break_marker.len();
            }
            (Some(lp), Some(bp)) => {
                if lp <= bp {
                    let seg = &input[cursor..lp];
                    text.push_str(seg);
                    char_count += seg.chars().count();
                    list_offsets.push(char_count);
                    cursor = lp + list_marker.len();
                } else {
                    let seg = &input[cursor..bp];
                    text.push_str(seg);
                    char_count += seg.chars().count();
                    break_offsets.push(char_count);
                    cursor = bp + break_marker.len();
                }
            }
        }
    }
    (text, list_offsets, break_offsets)
}

fn normalize(input: String, options: TextCleaningOptions) -> String {
    let canonical = input
        .nfc()
        .collect::<String>()
        .replace("\r\n", "\n")
        .replace('\r', "\n")
        .replace('\u{2029}', "\n\n")
        .replace(['\u{2028}', '\u{0085}', '\u{000b}'], "\n")
        .replace('\u{000c}', "\n\n");
    let mut value = if options.strip_special_characters {
        let filtered: String = canonical
            .chars()
            .filter(|value| !value.is_control() || matches!(value, '\n' | '\t' | ' '))
            .filter(|value| !matches!(value, '\u{00ad}' | '\u{200b}' | '\u{2060}' | '\u{feff}'))
            .map(|value| if value == '\u{fffc}' { ' ' } else { value })
            .collect();
        if filtered.contains('→') {
            RIGHT_ARROW.replace_all(&filtered, " to ").into_owned()
        } else {
            filtered
        }
    } else {
        canonical
    };
    if options.normalize_whitespace {
        value = SPACE_RUN.replace_all(&value, " ").into_owned();
        if value.contains('\n') {
            value = AROUND_NEWLINE.replace_all(&value, "\n").into_owned();
            value = NEWLINE_RUN.replace_all(&value, "\n").into_owned();
        }
    }
    value.trim().to_owned()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cleans_markdown_code_and_clipboard_artifacts() {
        let fence = char::from(96).to_string().repeat(3);
        let input = format!(
            "# Heading\n\nA **useful** [link](https://example.com).\u{200b}\n{fence}rust\nunsafe {{}}\n{fence}"
        );
        let cleaned = clean_text(&input, TextCleaningOptions::default());
        assert_eq!(cleaned.text, "Heading\nA useful link.");
        assert_eq!(cleaned.source_format, "Markdown");
        assert_eq!(cleaned.removed_code_blocks, 1);
        assert_eq!(cleaned.paragraph_break_start_offsets, vec![8]);
    }

    #[test]
    fn cleans_html_and_preserves_reading_boundaries() {
        let cleaned = clean_text(
            "<article><h1>Title &amp; more</h1><script>ignore()</script><p>First.</p><p>Second.</p></article>",
            TextCleaningOptions::default(),
        );
        assert_eq!(cleaned.text, "Title & more\nFirst.\nSecond.");
        assert_eq!(cleaned.source_format, "HTML");
        assert_eq!(cleaned.paragraph_break_start_offsets, vec![13]);
    }

    #[test]
    fn preserves_technical_tokens_without_injecting_spaces() {
        let text = "file.Name v1.Beta https://example.test/Some.Path?q=Next!Value U.S.A. First.Next!Another?Last";
        let cleaned = clean_text(text, TextCleaningOptions::default());
        assert_eq!(cleaned.text, text);
    }

    #[test]
    fn removes_unordered_list_markers_while_preserving_item_offsets() {
        for prefix in ["- ", "* ", "+ ", "• ", "  - ", "\t•\t", "•\u{00A0}"] {
            let input = format!("Introduction:\n{prefix}First item\n{prefix}Second item.\nConclusion.");
            let cleaned = clean_text(&input, TextCleaningOptions::default());
            assert_eq!(
                cleaned.text,
                "Introduction:\nFirst item\nSecond item.\nConclusion."
            );
            assert_eq!(cleaned.list_item_start_offsets, vec![14, 25]);
        }
    }

    #[test]
    fn preserves_numbers_inline_punctuation_and_literal_fenced_code() {
        let input = "\
- A well-known fact — and x stays x.
  - Nested point with `a * b` and `- flag`.
1. First step.
2) Second step.
-42 is negative; +3 is positive.
Use x - y and a + b.
```text
- literal code
```";
        let cleaned = clean_text(
            input,
            TextCleaningOptions {
                strip_code_blocks: false,
                ..Default::default()
            },
        );
        assert_eq!(
            cleaned.text,
            "\
A well-known fact — and x stays x.
Nested point with a * b and - flag.
1. First step.
2) Second step.
-42 is negative; +3 is positive.
Use x - y and a + b.
```text
- literal code
```"
        );
    }

    #[test]
    fn preserves_bullets_when_markdown_or_cleaning_is_disabled() {
        let input = "- First item\n• Second item\n* Third item\n+ Fourth item";
        for options in [
            TextCleaningOptions {
                strip_markdown: false,
                ..Default::default()
            },
            TextCleaningOptions {
                enabled: false,
                ..Default::default()
            },
        ] {
            let cleaned = clean_text(input, options);
            assert_eq!(cleaned.text, input);
        }
    }

    #[test]
    fn speaks_right_arrows_and_respects_opt_outs() {
        for (input, expected) in [
            (
                "Selected text → speech through a configurable global shortcut.",
                "Selected text to speech through a configurable global shortcut.",
            ),
            ("Text→speech", "Text to speech"),
            ("Settings → Voices → Preview", "Settings to Voices to Preview"),
            ("Text →\u{FE0F} speech", "Text to speech"),
            ("Text →\u{FE0E} speech", "Text to speech"),
            ("x → y; x - y; -42; +3", "x to y; x - y; -42; +3"),
        ] {
            let cleaned = clean_text(input, TextCleaningOptions::default());
            assert_eq!(cleaned.text, expected, "input: {input}");
        }

        let input = "Selected text → speech";
        for options in [
            TextCleaningOptions {
                strip_special_characters: false,
                ..Default::default()
            },
            TextCleaningOptions {
                enabled: false,
                ..Default::default()
            },
        ] {
            assert_eq!(clean_text(input, options).text, input);
        }

        let cleaned = clean_text(
            "Text→speech\nNext   line",
            TextCleaningOptions {
                strip_markdown: false,
                normalize_whitespace: false,
                ..Default::default()
            },
        );
        assert_eq!(cleaned.text, "Text to speech\nNext   line");
    }

    #[test]
    fn preserves_spaced_multiplication_asterisks_and_escaped_delimiters() {
        let plain = "Compute 2 * 3 * 4 and a * b + c * d.";
        let cleaned = clean_text(plain, TextCleaningOptions::default());
        assert_eq!(cleaned.text, plain);
        assert_eq!(cleaned.source_format, "Plain text");

        let mixed = "Use *italic* and **bold** with 2 * 3 * 4.";
        let cleaned = clean_text(mixed, TextCleaningOptions::default());
        assert_eq!(cleaned.text, "Use italic and bold with 2 * 3 * 4.");
        assert_eq!(cleaned.source_format, "Markdown");

        let literal = r#"**Title** file_name \*literal\* \_literal\_ unmatched`"#;
        let cleaned = clean_text(literal, TextCleaningOptions::default());
        assert_eq!(
            cleaned.text,
            r#"Title file_name \*literal\* \_literal\_ unmatched`"#
        );
    }

    #[test]
    fn handles_standalone_inline_markdown_and_nested_fences() {
        for (input, expected) in [
            ("Only *italic*.", "Only italic."),
            ("Only _italic_ and __bold__.", "Only italic and bold."),
            ("Only ~~deleted~~.", "Only deleted."),
            ("Use `file.Name`.", "Use file.Name."),
            ("Use `**literal**`.", "Use **literal**."),
            ("Use `[label](url)`.", "Use [label](url)."),
            ("Use ``a`b``.", "Use a`b."),
        ] {
            let cleaned = clean_text(input, TextCleaningOptions::default());
            assert_eq!(cleaned.text, expected, "input: {input}");
            assert_eq!(cleaned.source_format, "Markdown");
        }

        let nested = "Before.\n````html\n```\n<p>example</p>\n```\n````\nBetween.\n~~~rust\nunfinished";
        let cleaned = clean_text(nested, TextCleaningOptions::default());
        assert_eq!(cleaned.text, "Before.\nBetween.");
        assert_eq!(cleaned.removed_code_blocks, 2);
        assert_eq!(cleaned.source_format, "Markdown");
    }

    #[test]
    fn removes_html_pre_blocks_and_tracks_html_list_and_heading_offsets() {
        let html = "<p>Before <code>file.Name</code>.</p><pre><code>do_not_read()</code></pre><p>After.</p>";
        let cleaned = clean_text(html, TextCleaningOptions::default());
        assert_eq!(cleaned.text, "Before file.Name.\nAfter.");
        assert_eq!(cleaned.removed_code_blocks, 1);

        let list_html = "<ul><li>Text &#8594; speech</li><li>Next item</li></ul>";
        let cleaned = clean_text(list_html, TextCleaningOptions::default());
        assert_eq!(cleaned.text, "Text to speech\nNext item");
        assert_eq!(cleaned.list_item_start_offsets, vec![0, 15]);

        let unicode_list = "١. First item\n٢. Second item";
        let cleaned = clean_text(unicode_list, TextCleaningOptions::default());
        assert_eq!(cleaned.text, "١. First item\n٢. Second item");
        assert_eq!(cleaned.list_item_start_offsets, vec![0, 14]);
    }

    #[test]
    fn marks_unpunctuated_blank_line_headings_without_splitting_wrapped_lines() {
        let plain = "A wrapped heading\nacross two lines\n\nFirst paragraph of the body.\n\nSecond paragraph of the body.";
        let cleaned = clean_text(plain, TextCleaningOptions::default());
        assert_eq!(
            cleaned.text,
            "A wrapped heading\nacross two lines\nFirst paragraph of the body.\nSecond paragraph of the body."
        );
        assert_eq!(cleaned.paragraph_break_start_offsets, vec![35]);
    }
}
