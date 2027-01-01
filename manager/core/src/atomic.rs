//! Atomic file writes (temporary file in the same directory + rename).
//!
//! Thin re-export of the neutral `llamanager-persist` primitives so existing core callers
//! keep the same paths. Domain-specific persistence logic stays in its owning module.

pub use llamanager_persist::{write_atomic, write_json_atomic};
