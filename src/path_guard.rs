//! Path containment guard (`T4.9`): resolves symlinks and rejects `..` or escapes outside `data-root`.

use moqui_lib::error::Error as LibError;
use std::path::{Component, Path, PathBuf};

/// Validates and canonicalizes a user-supplied file path against `allowed_root`,
/// rejecting `..` segments, symlinks escaping `allowed_root`, and absolute paths outside it.
pub fn resolve_under_root(allowed_root: &Path, user_path: &str) -> Result<PathBuf, LibError> {
    let rel = Path::new(user_path);
    if rel.components().any(|c| matches!(c, Component::ParentDir)) {
        return Err(LibError::new(format!(
            "path `{user_path}` rejected: parent directory traversal `..` is not allowed"
        )));
    }
    let canon_root = std::fs::canonicalize(allowed_root).map_err(|e| {
        LibError::new(format!(
            "configured root `{}` is inaccessible: {e}",
            allowed_root.display()
        ))
    })?;
    let candidate = if rel.is_absolute() {
        rel.to_path_buf()
    } else {
        canon_root.join(rel)
    };
    let canon_target = std::fs::canonicalize(&candidate).map_err(|e| {
        LibError::new(format!("cannot resolve path `{user_path}`: {e}"))
    })?;
    if !canon_target.starts_with(&canon_root) {
        return Err(LibError::new(format!(
            "path `{user_path}` resolves outside configured root `{}`",
            canon_root.display()
        )));
    }
    Ok(canon_target)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_parent_traversal_and_outside_paths() {
        let root = std::env::temp_dir();
        assert!(resolve_under_root(&root, "../etc/passwd").is_err());
        assert!(resolve_under_root(&root, "/etc/passwd").is_err());
    }
}
