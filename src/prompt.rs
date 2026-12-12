//! Decoder prompt construction.
//!
//! The Python app asks `AutoProcessor.apply_transcription_request` for
//! `decoder_input_ids`. That call produces a fixed template, so this file holds the
//! template and the token ids it resolves to, and nothing else:
//!
//! ```text
//! ▁  <|startofcontext|> <|startoftranscript|> <|pnc|> <|clean|> <|en|>
//! ```

/// Fixed prefix: `▁`, start-of-context, start-of-transcript, punctuation.
pub const PROMPT_PREFIX: [i32; 4] = [13764, 7, 4, 5];

/// `<|clean|>` drops fillers like "uh"; `<|verbatim|>` keeps them.
pub const TOKEN_CLEAN: i32 = 222;
pub const TOKEN_VERBATIM: i32 = 221;

/// End of transcript: stop the greedy loop here.
pub const EOS: i32 = 3;

/// `<|lang|>` ids, read from the model's tokenizer. `unklang` is what `auto` maps to.
pub const LANGUAGE_TOKENS: &[(&str, i32)] = &[
    ("en", 62),
    ("ar", 28),
    ("de", 76),
    ("el", 77),
    ("es", 169),
    ("fr", 69),
    ("it", 97),
    ("ja", 98),
    ("ko", 110),
    ("nl", 60),
    ("pl", 148),
    ("pt", 149),
    ("vi", 194),
    ("zh", 50),
    ("auto", 21),
];

/// Build the decoder prompt for a mode and language.
///
/// An unknown language falls back to `auto` rather than failing: a mistyped code in
/// a hand-edited settings file should cost detection quality, not the dictation.
pub fn build(transcript_mode: &str, language: &str) -> Vec<i32> {
    let mode = if transcript_mode == crate::config::TRANSCRIPT_VERBATIM {
        TOKEN_VERBATIM
    } else {
        TOKEN_CLEAN
    };
    let lang = LANGUAGE_TOKENS
        .iter()
        .find(|(code, _)| *code == language)
        .map(|(_, id)| *id)
        .unwrap_or(21);
    let mut prompt = PROMPT_PREFIX.to_vec();
    prompt.push(mode);
    prompt.push(lang);
    prompt
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clean_english_matches_the_processor() {
        // Verified against AutoProcessor.apply_transcription_request on the FLEURS
        // clip: clean+en gave exactly this sequence.
        assert_eq!(build("clean", "en"), vec![13764, 7, 4, 5, 222, 62]);
    }

    #[test]
    fn verbatim_differs_by_one_token() {
        assert_eq!(build("verbatim", "en"), vec![13764, 7, 4, 5, 221, 62]);
    }

    #[test]
    fn unknown_language_falls_back_to_unklang() {
        let prompt = build("clean", "xx");
        assert_eq!(*prompt.last().unwrap(), 21);
    }

    #[test]
    fn every_supported_language_has_a_token() {
        for (code, _) in crate::config::SUPPORTED_LANGUAGES {
            assert!(
                LANGUAGE_TOKENS.iter().any(|(c, _)| c == code),
                "no prompt token for language {code}"
            );
        }
    }
}
