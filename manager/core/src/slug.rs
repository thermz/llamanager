//! Stable slug identifiers used as entity ids and file names.
//!
//! An id must match `[a-z0-9][a-z0-9._-]*` and the file `<id>.json` (SPEC §5.3).

use unicode_normalization::UnicodeNormalization;
use unicode_normalization::char::is_combining_mark;

/// Maximum length (in characters) of a generated or accepted id.
pub const MAX_ID_LEN: usize = 64;

/// File names that are reserved device names on Windows and therefore unsafe as ids.
const WINDOWS_RESERVED: &[&str] = &[
    "con", "prn", "aux", "nul", "com1", "com2", "com3", "com4", "com5", "com6", "com7", "com8",
    "com9", "lpt1", "lpt2", "lpt3", "lpt4", "lpt5", "lpt6", "lpt7", "lpt8", "lpt9",
];

fn is_reserved_stem(id: &str) -> bool {
    let stem = id.split('.').next().unwrap_or(id).to_ascii_lowercase();
    WINDOWS_RESERVED.contains(&stem.as_str())
}

/// Returns `true` when `id` is a valid stable slug id.
///
/// Rules: non-empty, at most [`MAX_ID_LEN`] bytes, first character `[a-z0-9]`,
/// remaining characters `[a-z0-9._-]`, and not a reserved Windows device name.
pub fn is_valid_id(id: &str) -> bool {
    if id.is_empty() || id.len() > MAX_ID_LEN {
        return false;
    }
    let mut chars = id.chars();
    match chars.next() {
        Some(c) if c.is_ascii_lowercase() || c.is_ascii_digit() => {}
        _ => return false,
    }
    if !chars.all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || matches!(c, '.' | '_' | '-'))
    {
        return false;
    }
    !is_reserved_stem(id)
}

/// Converts a human readable name into a valid slug id.
///
/// Accents are folded to ASCII, everything that is not `[a-z0-9]` becomes `-`,
/// runs of separators collapse, and the result is truncated to [`MAX_ID_LEN`].
/// The function always returns a valid id (falling back to `item`).
pub fn slugify(input: &str) -> String {
    let mut out = String::new();
    for ch in input.nfd().filter(|c| !is_combining_mark(*c)) {
        for lower in ch.to_lowercase() {
            if lower.is_ascii_lowercase() || lower.is_ascii_digit() {
                out.push(lower);
            } else if !out.is_empty() && !out.ends_with('-') {
                out.push('-');
            }
        }
    }
    let mut slug: String = out
        .trim_matches('-')
        .chars()
        .take(MAX_ID_LEN)
        .collect::<String>()
        .trim_end_matches('-')
        .to_string();
    if slug.is_empty() {
        slug.push_str("item");
    }
    if is_reserved_stem(&slug) {
        slug.push_str("-1");
    }
    debug_assert!(is_valid_id(&slug));
    slug
}

/// Returns `base` if it is a valid and unused id, otherwise appends `-2`, `-3`, ... until free.
pub fn unique_id(base: &str, is_taken: impl Fn(&str) -> bool) -> String {
    let base = if is_valid_id(base) {
        base.to_string()
    } else {
        slugify(base)
    };
    if !is_taken(&base) {
        return base;
    }
    for n in 2u64.. {
        let suffix = format!("-{n}");
        let keep = MAX_ID_LEN.saturating_sub(suffix.len());
        let stem = base.chars().take(keep).collect::<String>();
        let stem = stem.trim_end_matches('-');
        let candidate = format!("{stem}{suffix}");
        if is_valid_id(&candidate) && !is_taken(&candidate) {
            return candidate;
        }
    }
    unreachable!("u64 counter space exhausted")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn valid_ids() {
        for id in [
            "a",
            "llama-cpp-1-1-1-dev",
            "minicpm5-15b-uncensored",
            "qwen3.5-4b",
            "a_b",
            "0abc",
            "x.json",
        ] {
            assert!(is_valid_id(id), "{id} should be valid");
        }
    }

    #[test]
    fn invalid_ids() {
        for id in [
            "",
            "Uppercase",
            "-leading",
            ".leading",
            "_leading",
            "has space",
            "slash/inside",
            "back\\slash",
            "..",
            "colon:name",
            "con",
            "NUL",
            "com1.txt",
            &"a".repeat(MAX_ID_LEN + 1),
        ] {
            assert!(!is_valid_id(id), "{id} should be invalid");
        }
    }

    #[test]
    fn slugify_examples() {
        assert_eq!(slugify("MiniCPM5 15B Uncensored"), "minicpm5-15b-uncensored");
        assert_eq!(slugify("llama.cpp (v1.1.1-dev)"), "llama-cpp-v1-1-1-dev");
        assert_eq!(slugify("  --Hello,   World!!-- "), "hello-world");
        assert_eq!(slugify("Qwen3.5-4B-3D-Coder"), "qwen3-5-4b-3d-coder");
        assert_eq!(slugify("Café Crème"), "cafe-creme");
        assert_eq!(slugify("日本語"), "item");
        assert_eq!(slugify(""), "item");
        assert_eq!(slugify("!!!"), "item");
        assert_eq!(slugify("CON"), "con-1");
        let long = slugify(&"word ".repeat(40));
        assert!(long.len() <= MAX_ID_LEN);
        assert!(is_valid_id(&long), "{long}");
        assert!(!long.ends_with('-'));
    }

    #[test]
    fn slugify_always_valid() {
        for input in [
            "A", "ü", "42", "_x_", "a/b/c", "....", "hello world", "x--y", "tab\there",
        ] {
            let s = slugify(input);
            assert!(is_valid_id(&s), "{input:?} -> {s:?}");
        }
    }

    #[test]
    fn unique_ids() {
        let taken = ["my-model", "my-model-2", "my-model-4"];
        let is_taken = |s: &str| taken.contains(&s);
        assert_eq!(unique_id("other", is_taken), "other");
        assert_eq!(unique_id("my-model", is_taken), "my-model-3");
        assert_eq!(unique_id("My Model", is_taken), "my-model-3");
        let long = "a".repeat(MAX_ID_LEN);
        let taken_long = [long.clone()];
        let unique = unique_id(&long, |s| taken_long.contains(&s.to_string()));
        assert!(unique.ends_with("-2"));
        assert!(is_valid_id(&unique));
        assert!(unique.len() <= MAX_ID_LEN);
    }
}
