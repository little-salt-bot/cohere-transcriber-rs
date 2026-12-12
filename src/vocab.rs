//! Token ids to text.
//!
//! The decoder is a SentencePiece BPE with a byte-fallback decoder, so a table of
//! precomputed bytes per id is enough: concatenate the bytes for every generated id,
//! then decode once as UTF-8. Special and control tokens ship as zero-length entries
//! and are skipped, which matches `skip_special_tokens=True` on the Python side.
//!
//! `assets/vocab.txt` is one hex-encoded entry per line, index == token id. It is the
//! same file the Android app ships.

use anyhow::{Context, Result};
use std::path::Path;

pub struct Vocab {
    table: Vec<Vec<u8>>,
}

impl Vocab {
    pub fn from_path(path: &Path) -> Result<Vocab> {
        let text =
            std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
        Self::from_text(&text)
    }

    pub fn from_text(text: &str) -> Result<Vocab> {
        let mut table = Vec::new();
        for (index, line) in text.lines().enumerate() {
            let hex = line.trim();
            if hex.is_empty() {
                table.push(Vec::new());
                continue;
            }
            if hex.len() % 2 != 0 {
                anyhow::bail!("vocab line {} is not whole bytes: {hex:?}", index + 1);
            }
            let raw = hex.as_bytes();
            let mut bytes = Vec::with_capacity(raw.len() / 2);
            // Even length is checked above, so i + 2 is always in range.
            for i in (0..raw.len()).step_by(2) {
                let pair = std::str::from_utf8(&raw[i..i + 2])?;
                bytes.push(
                    u8::from_str_radix(pair, 16).with_context(|| {
                        format!("vocab line {} is not hex: {pair:?}", index + 1)
                    })?,
                );
            }
            table.push(bytes);
        }
        if table.is_empty() {
            anyhow::bail!("vocab file is empty");
        }
        Ok(Vocab { table })
    }

    pub fn len(&self) -> usize {
        self.table.len()
    }

    pub fn is_empty(&self) -> bool {
        self.table.is_empty()
    }

    /// Concatenate the bytes for `ids` and decode once. Out-of-range ids are skipped
    /// rather than fatal: a bad graph output should cost a character, not a take.
    pub fn decode(&self, ids: &[i32]) -> String {
        let mut out = Vec::with_capacity(ids.len() * 4);
        for id in ids {
            if let Some(bytes) = usize::try_from(*id)
                .ok()
                .and_then(|index| self.table.get(index))
            {
                out.extend_from_slice(bytes);
            }
        }
        String::from_utf8_lossy(&out).trim().to_string()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decodes_bytes_and_skips_empty_entries() {
        // "hi" then a control token (empty line) then "!" then a space.
        let vocab = Vocab::from_text("6869\n\n21\n20\n").unwrap();
        assert_eq!(vocab.decode(&[0, 1, 2, 3]), "hi!");
    }

    #[test]
    fn out_of_range_ids_are_skipped() {
        let vocab = Vocab::from_text("6869\n").unwrap();
        assert_eq!(vocab.decode(&[999, 0, -4]), "hi");
    }

    #[test]
    fn odd_hex_is_an_error() {
        assert!(Vocab::from_text("686\n").is_err());
    }
}
