//! Differential test: the Rust engine must agree with the Python reference.
//!
//! `scripts/gen_replace_fixtures.py` runs the Python app's engine over a case list and
//! writes the expected output here. If this test fails, the port diverged.

use cohere_transcriber_rs::config::ReplacementRule;
use cohere_transcriber_rs::replace::Replacer;
use serde::Deserialize;

#[derive(Deserialize)]
struct Case {
    name: String,
    rules: Vec<ReplacementRule>,
    input: String,
    expected: String,
}

#[test]
fn matches_the_python_engine() {
    let raw = include_str!("fixtures/replace_cases.json");
    let cases: Vec<Case> = serde_json::from_str(raw).expect("fixtures parse");
    assert!(!cases.is_empty(), "no fixtures");

    let mut failures = Vec::new();
    for case in &cases {
        let got = Replacer::new(&case.rules).apply(&case.input).text;
        if got != case.expected {
            failures.push(format!(
                "{}\n  input:    {:?}\n  expected: {:?}\n  got:      {:?}",
                case.name, case.input, case.expected, got
            ));
        }
    }
    assert!(
        failures.is_empty(),
        "{} case(s) diverged:\n{}",
        failures.len(),
        failures.join("\n")
    );
}

#[test]
fn reports_what_fired() {
    let rules = vec![ReplacementRule::literal("new line", "\n")];
    let result = Replacer::new(&rules).apply("one new line two");
    assert_eq!(result.text, "one\ntwo");
    assert_eq!(result.applied.len(), 1);
    assert_eq!(result.applied[0].matched_text, "new line");
}

#[test]
fn identity_when_no_rule_matches() {
    let rules = vec![ReplacementRule::literal("absent", "x")];
    let result = Replacer::new(&rules).apply("untouched");
    assert_eq!(result.text, "untouched");
    assert!(result.applied.is_empty());
}
