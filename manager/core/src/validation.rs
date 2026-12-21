//! Validation issue types shared by the workspace loader and the adapters.

use std::fmt;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Severity {
    /// Blocks saving (and, later, starting) the entity.
    Error,
    /// Informational problem that does not block saving or loading.
    Warning,
}

/// A single validation finding attached to a field of an entity.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ValidationIssue {
    /// Field path such as `name`, `port`, `options.ctx_size`, `model`.
    pub field: String,
    pub message: String,
    pub severity: Severity,
}

impl ValidationIssue {
    pub fn error(field: impl Into<String>, message: impl Into<String>) -> Self {
        Self {
            field: field.into(),
            message: message.into(),
            severity: Severity::Error,
        }
    }

    pub fn warning(field: impl Into<String>, message: impl Into<String>) -> Self {
        Self {
            field: field.into(),
            message: message.into(),
            severity: Severity::Warning,
        }
    }

    pub fn is_error(&self) -> bool {
        self.severity == Severity::Error
    }
}

impl fmt::Display for ValidationIssue {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.field.is_empty() {
            write!(f, "{}", self.message)
        } else {
            write!(f, "{}: {}", self.field, self.message)
        }
    }
}

/// Returns only the blocking (error severity) issues.
pub fn errors(issues: &[ValidationIssue]) -> Vec<&ValidationIssue> {
    issues.iter().filter(|i| i.is_error()).collect()
}

/// Returns `true` if at least one issue has error severity.
pub fn has_errors(issues: &[ValidationIssue]) -> bool {
    issues.iter().any(ValidationIssue::is_error)
}

/// Validates the `host` base field: a hostname or IP address without whitespace.
pub fn validate_host(host: &str) -> Result<(), String> {
    if host.is_empty() {
        return Err("Host is required.".to_string());
    }
    if host != host.trim() {
        return Err("Host must not start or end with whitespace.".to_string());
    }
    if host.len() > 255 {
        return Err("Host is too long (maximum 255 characters).".to_string());
    }
    if host.chars().any(|c| c.is_whitespace() || c.is_control()) {
        return Err("Host must not contain spaces or control characters.".to_string());
    }
    if !host
        .chars()
        .all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '-' | ':' | '_' | '[' | ']' | '%'))
    {
        return Err("Host must be a hostname or IP address (invalid characters).".to_string());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn host_validation() {
        for ok in ["127.0.0.1", "localhost", "0.0.0.0", "::1", "[::1]", "my-host.local", "10.0.0.5"] {
            assert!(validate_host(ok).is_ok(), "{ok}");
        }
        for bad in ["", " 127.0.0.1", "127.0.0.1 ", "local host", "host/path", "host;rm", "a\tb"] {
            assert!(validate_host(bad).is_err(), "{bad:?}");
        }
    }
}
