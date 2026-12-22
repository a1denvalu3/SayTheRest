//! Synthesis boundaries retain Unicode offsets into the cleaned source. Reader
//! timing is measured per block, rather than stretching the whole document's
//! words over the currently generated audio.
use std::collections::BTreeSet;

pub(crate) struct SpeechBlock<'a> {
    pub text: &'a str,
    pub start: usize,
    pub end: usize,
    pub paragraph: usize,
}

#[cfg(test)]
pub(crate) fn speech_blocks(text: &str, target: usize) -> Vec<SpeechBlock<'_>> {
    speech_blocks_with_breaks(text, target, &[], &[])
}

pub(crate) fn speech_blocks_with_breaks<'a>(
    text: &'a str,
    target: usize,
    list_item_start_offsets: &[usize],
    paragraph_break_start_offsets: &[usize],
) -> Vec<SpeechBlock<'a>> {
    if list_item_start_offsets.is_empty() && paragraph_break_start_offsets.is_empty() {
        return speech_blocks_slice(text, 0, target);
    }
    let list_starts: BTreeSet<usize> = list_item_start_offsets.iter().copied().collect();
    let break_starts: BTreeSet<usize> = paragraph_break_start_offsets.iter().copied().collect();

    let mut blocks = Vec::new();
    let mut group_byte_start: Option<usize> = None;
    let mut group_byte_end: usize = 0;
    let mut group_char_start: usize = 0;

    let flush = |blocks: &mut Vec<SpeechBlock<'a>>,
                 group_byte_start: &mut Option<usize>,
                 group_byte_end: usize,
                 group_char_start: usize| {
        if let Some(byte_start) = group_byte_start.take() {
            let slice = &text[byte_start..group_byte_end];
            blocks.extend(speech_blocks_slice(slice, group_char_start, target));
        }
    };

    let mut byte_offset = 0usize;
    let mut char_offset = 0usize;
    for raw_line in text.split_inclusive('\n') {
        let line_no_nl = raw_line.trim_end_matches('\n');
        let line_byte_start = byte_offset;
        let line_byte_end = byte_offset + line_no_nl.len();
        let line_char_start = char_offset;

        byte_offset += raw_line.len();
        char_offset += raw_line.chars().count();

        if line_no_nl.trim().is_empty() {
            continue;
        }
        let is_list_item = list_starts.contains(&line_char_start);
        let starts_separated_block = break_starts.contains(&line_char_start);
        if is_list_item || starts_separated_block {
            flush(&mut blocks, &mut group_byte_start, group_byte_end, group_char_start);
        }
        if group_byte_start.is_none() {
            group_byte_start = Some(line_byte_start);
            group_char_start = line_char_start;
        }
        group_byte_end = line_byte_end;
        if is_list_item {
            flush(&mut blocks, &mut group_byte_start, group_byte_end, group_char_start);
        }
    }
    flush(&mut blocks, &mut group_byte_start, group_byte_end, group_char_start);
    blocks
}

fn speech_blocks_slice(text: &str, char_base: usize, target: usize) -> Vec<SpeechBlock<'_>> {
    let offsets = text
        .char_indices()
        .map(|(byte, _)| byte)
        .chain(std::iter::once(text.len()))
        .collect::<Vec<_>>();
    let chars = text.chars().collect::<Vec<_>>();
    let mut start = 0;
    let mut blocks = Vec::new();
    let target = target.clamp(1, 2000);
    while start < chars.len() {
        while start < chars.len() && chars[start].is_whitespace() {
            start += 1;
        }
        if start == chars.len() {
            break;
        }
        let limit = (start + target).min(chars.len());
        // Prefer paragraph and sentence endings. Long unbroken scripts still
        // make bounded progress without corrupting multi-byte characters.
        let end = if limit == chars.len() {
            limit
        } else {
            (start + target / 3..limit)
                .rev()
                .find(|&index| matches!(chars[index], '.' | '!' | '?' | '。' | '！' | '？' | '\n'))
                .map(|index| index + 1)
                .or_else(|| {
                    (start + 1..limit)
                        .rev()
                        .find(|&index| chars[index].is_whitespace())
                })
                .unwrap_or(limit)
        };
        let mut trimmed = end;
        while trimmed > start && chars[trimmed - 1].is_whitespace() {
            trimmed -= 1;
        }
        if trimmed > start {
            blocks.push(SpeechBlock {
                paragraph: 0,
                text: &text[offsets[start]..offsets[trimmed]],
                start: char_base + start,
                end: char_base + trimmed,
            });
        }
        start = end;
    }
    blocks
}

pub(crate) fn paragraph_blocks(text: &str, target: usize) -> Vec<SpeechBlock<'_>> {
    let mut blocks = Vec::new();
    let mut offset = 0;
    for (paragraph, line) in text.split_inclusive('\n').enumerate() {
        for mut block in speech_blocks_slice(line.trim_end_matches('\n'), offset, target) {
            block.paragraph = paragraph;
            blocks.push(block);
        }
        offset += line.chars().count();
    }
    blocks
}

pub(crate) fn pause_between_blocks(
    current: &SpeechBlock<'_>,
    next: &SpeechBlock<'_>,
    chunk_delay_seconds: f64,
    paragraph_pause_seconds: f64,
) -> f64 {
    let mut pause = chunk_delay_seconds.max(0.0);
    if next.paragraph != current.paragraph {
        pause += paragraph_pause_seconds.max(0.0);
    }
    pause
}

#[cfg(test)]
mod tests {
    use super::*;
    use sayit_core::{TextCleaningOptions, clean_text};

    #[test]
    fn paragraph_blocks_keep_long_paragraphs_together_and_preserve_unicode_offsets() {
        let text = format!(
            "  {}\n\n日本語の文章。🙂\r\nLast paragraph.",
            "A clear sentence. ".repeat(30)
        );
        let chars = text.chars().collect::<Vec<_>>();
        let blocks = paragraph_blocks(&text, 160);
        assert!(blocks.iter().filter(|block| block.paragraph == 0).count() > 2);
        assert_eq!(
            blocks
                .iter()
                .map(|block| block.paragraph)
                .collect::<std::collections::BTreeSet<_>>(),
            [0, 2, 3].into_iter().collect()
        );
        for block in &blocks {
            assert_eq!(
                block.text,
                chars[block.start..block.end].iter().collect::<String>()
            );
            assert!(!block.text.contains('\n'));
            assert!(block.end - block.start <= 160);
        }
        assert_eq!(
            blocks
                .iter()
                .flat_map(|block| block.text.chars())
                .filter(|c| !c.is_whitespace())
                .collect::<String>(),
            text.chars()
                .filter(|c| !c.is_whitespace())
                .collect::<String>()
        );
    }

    #[test]
    fn boundaries_preserve_content_offsets_and_unicode_under_every_size() {
        for text in [
            "  First sentence.\n\nSecond sentence!  ",
            "🙂日本語の文章。字字字\nNew paragraph.",
            "abcdefghijklmnopqrstuvwxyz",
        ] {
            for target in [1, 2, 7, 160] {
                let blocks = speech_blocks(text, target);
                let chars = text.chars().collect::<Vec<_>>();
                let rebuilt = blocks.iter().map(|block| block.text).collect::<String>();
                assert_eq!(
                    rebuilt
                        .chars()
                        .filter(|c| !c.is_whitespace())
                        .collect::<String>(),
                    text.chars()
                        .filter(|c| !c.is_whitespace())
                        .collect::<String>()
                );
                for block in blocks {
                    assert_eq!(
                        block.text,
                        chars[block.start..block.end].iter().collect::<String>()
                    );
                    assert!(block.end - block.start <= target);
                }
            }
        }
    }

    #[test]
    fn pauses_distinguish_same_paragraph_blocks_from_paragraph_breaks() {
        let blocks = paragraph_blocks(
            "First sentence of paragraph one. Second sentence of paragraph one.\n\nParagraph two.",
            40,
        );
        assert!(blocks.len() >= 3);
        assert_eq!(blocks[0].paragraph, blocks[1].paragraph);
        assert_ne!(blocks[1].paragraph, blocks[2].paragraph);
        assert!(
            (pause_between_blocks(&blocks[0], &blocks[1], 0.2, 0.5) - 0.2).abs() < 1e-9
        );
        assert!(
            (pause_between_blocks(&blocks[1], &blocks[2], 0.2, 0.5) - 0.7).abs() < 1e-9
        );
        assert!(
            (pause_between_blocks(&blocks[0], &blocks[1], 0.0, 0.5)).abs() < 1e-9
        );
        assert!(
            (pause_between_blocks(&blocks[1], &blocks[2], 0.0, 0.5) - 0.5).abs() < 1e-9
        );
    }

    #[test]
    fn lists_and_headings_force_chunk_breaks_without_splitting_wrapped_lines() {
        let input = "\
An introduction
wrapped onto another line
- Milk
- Bread
1. Butter
2. Eggs
After the list";
        let cleaned = clean_text(input, TextCleaningOptions::default());
        let blocks = speech_blocks_with_breaks(
            &cleaned.text,
            2000,
            &cleaned.list_item_start_offsets,
            &cleaned.paragraph_break_start_offsets,
        );
        let texts: Vec<&str> = blocks.iter().map(|b| b.text).collect();
        assert_eq!(
            texts,
            vec![
                "An introduction\nwrapped onto another line",
                "Milk",
                "Bread",
                "1. Butter",
                "2. Eggs",
                "After the list",
            ]
        );
        let chars: Vec<char> = cleaned.text.chars().collect();
        for block in &blocks {
            assert_eq!(
                block.text,
                chars[block.start..block.end].iter().collect::<String>()
            );
        }

        let markdown = "Intro sentence.\n\n## Release Notes\n\nFirst body sentence.";
        let cleaned_md = clean_text(markdown, TextCleaningOptions::default());
        let md_blocks = speech_blocks_with_breaks(
            &cleaned_md.text,
            2000,
            &cleaned_md.list_item_start_offsets,
            &cleaned_md.paragraph_break_start_offsets,
        );
        assert_eq!(
            md_blocks.iter().map(|b| b.text).collect::<Vec<_>>(),
            vec!["Intro sentence.", "Release Notes", "First body sentence."]
        );

        let plain = "A wrapped heading\nacross two lines\n\nFirst paragraph of the body.\n\nSecond paragraph of the body.";
        let cleaned_plain = clean_text(plain, TextCleaningOptions::default());
        let plain_blocks = speech_blocks_with_breaks(
            &cleaned_plain.text,
            2000,
            &cleaned_plain.list_item_start_offsets,
            &cleaned_plain.paragraph_break_start_offsets,
        );
        assert_eq!(
            plain_blocks.iter().map(|b| b.text).collect::<Vec<_>>(),
            vec![
                "A wrapped heading\nacross two lines",
                "First paragraph of the body.\nSecond paragraph of the body.",
            ]
        );
    }
}
