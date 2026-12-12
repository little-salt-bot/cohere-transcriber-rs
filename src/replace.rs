//! Text replacement, mirroring `src/transcriber/replacements.py`.
//!
//! Semantics, in order:
//!
//! 1. Literal rules run as **one** pass. Every rule finds its matches, the matches
//!    are sorted leftmost-first, longest-first, and overlaps are skipped. So
//!    "cohere transcribe nano" beats "cohere", and no rule can rewrite another
//!    rule's output.
//! 2. Regex rules then run one at a time, in the order the user listed them.
//! 3. Spaces and tabs touching a newline are collapsed, so a rule that inserts a
//!    line break does not leave a trailing space on the previous line.
//!
//! Divergences from the Python engine, both deliberate:
//!
//! - Group references in a regex replacement understand `\1` and `\g<name>` as well
//!   as the native `$1` / `${name}`, so rules written for the Python app keep working.
//! - Python refuses a regex with nested quantifiers because it can backtrack
//!   catastrophically. Rust's `regex` is linear-time and cannot, so such a rule is
//!   accepted here instead of being silently dropped.

use crate::config::{ReplacementRule, MAX_PATTERN_LENGTH};
use regex::{Captures, Regex};

/// One override that actually fired, for the overlay's "what changed" line.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AppliedOverride {
    pub source: String,
    pub matched_text: String,
    pub replacement: String,
}

#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct ReplacementResult {
    pub text: String,
    pub applied: Vec<AppliedOverride>,
}

struct Compiled {
    rule: ReplacementRule,
    pattern: Regex,
}

pub struct Replacer {
    /// Sorted longest-first, which is the tie-break for equal start positions.
    literal: Vec<Compiled>,
    regex: Vec<Compiled>,
}

impl Replacer {
    pub fn new(rules: &[ReplacementRule]) -> Replacer {
        let mut literal = Vec::new();
        let mut regex_rules = Vec::new();

        for rule in rules {
            if !rule.enabled || rule.source.is_empty() {
                continue;
            }
            if rule.source.chars().count() > MAX_PATTERN_LENGTH {
                continue;
            }
            let flags = if rule.case_sensitive {
                ""
            } else {
                "(?i)"
            };
            if rule.is_regex {
                match Regex::new(&format!("{flags}{}", rule.source)) {
                    Ok(pattern) => regex_rules.push(Compiled {
                        rule: rule.clone(),
                        pattern,
                    }),
                    Err(_) => continue, // a bad rule must not lose a dictation
                }
            } else {
                let expr = literal_pattern(&rule.source, rule.whole_word);
                match Regex::new(&format!("{flags}{expr}")) {
                    Ok(pattern) => literal.push(Compiled {
                        rule: rule.clone(),
                        pattern,
                    }),
                    Err(_) => continue,
                }
            }
        }

        literal.sort_by(|a, b| {
            b.rule
                .source
                .chars()
                .count()
                .cmp(&a.rule.source.chars().count())
        });

        Replacer {
            literal,
            regex: regex_rules,
        }
    }

    pub fn is_empty(&self) -> bool {
        self.literal.is_empty() && self.regex.is_empty()
    }

    pub fn apply(&self, text: &str) -> ReplacementResult {
        if text.is_empty() || self.is_empty() {
            return ReplacementResult {
                text: text.to_string(),
                applied: Vec::new(),
            };
        }

        let mut applied = Vec::new();
        let mut current = self.apply_literal(text, &mut applied);
        current = self.apply_regex(&current, &mut applied);

        if current.contains('\n') {
            current = collapse_around_newlines(&current);
        }

        ReplacementResult {
            text: current,
            applied,
        }
    }

    fn apply_literal(&self, text: &str, applied: &mut Vec<AppliedOverride>) -> String {
        // (start, negative length, priority, rule index, matched text)
        let mut candidates: Vec<(usize, isize, usize, usize, String)> = Vec::new();
        for (priority, compiled) in self.literal.iter().enumerate() {
            for found in compiled.pattern.find_iter(text) {
                let (start, end) = (found.start(), found.end());
                if start == end {
                    continue;
                }
                candidates.push((
                    start,
                    -((end - start) as isize),
                    priority,
                    priority,
                    found.as_str().to_string(),
                ));
            }
        }
        if candidates.is_empty() {
            return text.to_string();
        }
        candidates.sort_by_key(|(start, neg_len, priority, _, _)| (*start, *neg_len, *priority));

        let mut out = String::with_capacity(text.len());
        let mut cursor = 0usize;
        for (start, neg_len, _, index, matched) in candidates {
            let end = start + (-neg_len) as usize;
            if start < cursor {
                continue; // overlaps a match already taken
            }
            out.push_str(&text[cursor..start]);
            let compiled = &self.literal[index];
            out.push_str(&compiled.rule.replacement);
            applied.push(AppliedOverride {
                source: compiled.rule.source.clone(),
                matched_text: matched,
                replacement: compiled.rule.replacement.clone(),
            });
            cursor = end;
        }
        out.push_str(&text[cursor..]);
        out
    }

    fn apply_regex(&self, text: &str, applied: &mut Vec<AppliedOverride>) -> String {
        let mut current = text.to_string();
        for compiled in &self.regex {
            let template = python_groups_to_rust(&compiled.rule.replacement);
            let mut fired: Vec<AppliedOverride> = Vec::new();
            let replaced = compiled
                .pattern
                .replace_all(&current, |caps: &Captures| {
                    let mut expanded = String::new();
                    caps.expand(&template, &mut expanded);
                    fired.push(AppliedOverride {
                        source: compiled.rule.source.clone(),
                        matched_text: caps.get(0).map(|m| m.as_str()).unwrap_or("").to_string(),
                        replacement: expanded.clone(),
                    });
                    expanded
                })
                .into_owned();
            if !fired.is_empty() {
                applied.extend(fired);
                current = replaced;
            }
        }
        current
    }
}

/// Wrap a literal trigger in word-boundary guards. `whole_word` off means substring.
///
/// `\b` is an ASCII boundary, so a rule whose trigger starts or ends with a
/// non-word character uses a lookaround instead — same as the Python engine.
fn literal_pattern(source: &str, whole_word: bool) -> String {
    let escaped = regex::escape(source);
    if !whole_word {
        return escaped;
    }
    let starts_word = source
        .chars()
        .next()
        .map(|c| c.is_alphanumeric() || c == '_')
        .unwrap_or(false);
    let ends_word = source
        .chars()
        .last()
        .map(|c| c.is_alphanumeric() || c == '_')
        .unwrap_or(false);
    let prefix = if starts_word { r"\b" } else { r"(?<!\w)" };
    let suffix = if ends_word { r"\b" } else { r"(?!\w)" };
    format!("{prefix}{escaped}{suffix}")
}

/// Turn Python-style group references into the `$` form Rust's `expand` understands.
fn python_groups_to_rust(replacement: &str) -> String {
    let mut out = String::with_capacity(replacement.len());
    let bytes: Vec<char> = replacement.chars().collect();
    let mut i = 0;
    while i < bytes.len() {
        let c = bytes[i];
        if c == '\\' && i + 1 < bytes.len() {
            let next = bytes[i + 1];
            if next.is_ascii_digit() {
                out.push_str("${");
                let mut j = i + 1;
                while j < bytes.len() && bytes[j].is_ascii_digit() {
                    out.push(bytes[j]);
                    j += 1;
                }
                out.push('}');
                i = j;
                continue;
            }
            if next == 'g' && i + 2 < bytes.len() && bytes[i + 2] == '<' {
                let mut j = i + 3;
                let mut name = String::new();
                while j < bytes.len() && bytes[j] != '>' {
                    name.push(bytes[j]);
                    j += 1;
                }
                out.push_str("${");
                out.push_str(&name);
                out.push('}');
                i = (j + 1).min(bytes.len());
                continue;
            }
            if next == '\\' {
                out.push('\\');
                i += 2;
                continue;
            }
        }
        // A bare `$` would be read as a reference by expand, so escape it.
        if c == '$' {
            out.push_str("$$");
            i += 1;
            continue;
        }
        out.push(c);
        i += 1;
    }
    out
}

fn collapse_around_newlines(text: &str) -> String {
    let leading = Regex::new(r"[ \t]+\n").expect("static pattern");
    let trailing = Regex::new(r"\n[ \t]+").expect("static pattern");
    trailing
        .replace_all(&leading.replace_all(text, "\n"), "\n")
        .into_owned()
}
