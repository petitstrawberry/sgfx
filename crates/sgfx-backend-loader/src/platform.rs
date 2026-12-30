//! Filesystem access of the driver discovery.
use super::*;

pub fn entries(directory: &str) -> Result<Vec<String>, Error> {
    let entries = match std::fs::read_dir(directory) {
        Ok(entries) => entries,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(e) => return Err(Error(format!("{directory}: {e}"))),
    };
    entries
        .map(|entry| {
            let path = entry.map_err(|e| Error(e.to_string()))?.path();
            path.to_str()
                .map(String::from)
                .ok_or_else(|| Error("non-UTF-8 driver path".into()))
        })
        .collect()
}
pub fn read(path: &str) -> Result<String, Error> {
    std::fs::read_to_string(path).map_err(|e| Error(format!("{path}: {e}")))
}
pub fn absolute(path: &str) -> Result<String, Error> {
    std::fs::canonicalize(path)
        .map_err(|e| Error(format!("{path}: {e}")))?
        .to_str()
        .map(String::from)
        .ok_or_else(|| Error("non-UTF-8 driver path".into()))
}
