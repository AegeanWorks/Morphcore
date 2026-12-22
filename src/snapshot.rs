//! CLI-only atomic snapshot save/load (`temp + fsync + rename`, checksummed).
//! Never called inside hot online steps or benchmarks.

use std::fs::{self, File};
use std::io::{Read, Write};
use std::path::Path;

use crate::graph::Graph;

const MAGIC: &[u8; 8] = b"MCRP0001";

fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

/// Atomically persist `graph` to `path` via sibling temp file + `sync_all()` + `rename`.
pub fn save_snapshot_atomic(graph: &Graph, path: &Path) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).map_err(|e| {
                format!(
                    "Failed to create snapshot dir: {e}\nWhy: parent directory could not be created.\nFix: check write permissions for '{}'.",
                    parent.display()
                )
            })?;
        }
    }

    let payload_len = core::mem::size_of::<Graph>();
    let mut payload = vec![0u8; payload_len];
    // SAFETY: `Graph` is `#[repr(C)] + Copy`; writing to a byte slice for local checksummed snapshot.
    unsafe {
        core::ptr::copy_nonoverlapping(
            (graph as *const Graph) as *const u8,
            payload.as_mut_ptr(),
            payload_len,
        );
    }
    let checksum = fnv1a_64(&payload);

    let tmp_path = path.with_extension("tmp_snap");
    {
        let mut f = File::create(&tmp_path).map_err(|e| {
            format!(
                "Failed to create temp snapshot: {e}\nWhy: temp file could not be opened.\nFix: verify disk space and path '{}'.",
                tmp_path.display()
            )
        })?;
        f.write_all(MAGIC).map_err(|e| e.to_string())?;
        f.write_all(&(payload_len as u64).to_le_bytes())
            .map_err(|e| e.to_string())?;
        f.write_all(&checksum.to_le_bytes())
            .map_err(|e| e.to_string())?;
        f.write_all(&payload).map_err(|e| e.to_string())?;
        f.sync_all().map_err(|e| e.to_string())?;
    }

    // Windows rename fails if destination exists; remove old destination before rename.
    if path.exists() {
        let _ = fs::remove_file(path);
    }
    fs::rename(&tmp_path, path).map_err(|e| {
        let _ = fs::remove_file(&tmp_path);
        format!(
            "Failed to finalize snapshot: {e}\nWhy: atomic rename from temp failed.\nFix: ensure '{}' is not locked by another process.",
            path.display()
        )
    })?;
    Ok(())
}

/// Load and checksum-verify a `Graph` snapshot from `path`.
pub fn load_snapshot(path: &Path) -> Result<Box<Graph>, String> {
    let mut f = File::open(path).map_err(|e| {
        format!(
            "Failed to open snapshot: {e}\nWhy: file does not exist or is unreadable.\nFix: verify path '{}'.",
            path.display()
        )
    })?;
    let mut header = [0u8; 24];
    f.read_exact(&mut header).map_err(|_| {
        "Corrupt snapshot header.\nWhy: file is shorter than 24-byte header.\nFix: delete the corrupt file and re-save a fresh snapshot.".to_string()
    })?;
    if &header[0..8] != MAGIC {
        return Err(
            "Invalid snapshot magic.\nWhy: file is not a MorphCore v1 snapshot.\nFix: point --load to a snapshot created by `morphcore stream --save`.".to_string()
        );
    }
    let expected_len = u64::from_le_bytes(header[8..16].try_into().unwrap()) as usize;
    let expected_crc = u64::from_le_bytes(header[16..24].try_into().unwrap());
    let actual_size = core::mem::size_of::<Graph>();
    if expected_len != actual_size {
        return Err(format!(
            "Snapshot size mismatch (file={}, runtime={}).\nWhy: snapshot was created with a different MorphCore build/constants.\nFix: regenerate the snapshot with this binary.",
            expected_len, actual_size
        ));
    }

    let mut payload = vec![0u8; actual_size];
    f.read_exact(&mut payload).map_err(|_| {
        "Truncated snapshot payload.\nWhy: file ended before full Graph state was read.\nFix: delete the truncated snapshot and re-save.".to_string()
    })?;
    let actual_crc = fnv1a_64(&payload);
    if actual_crc != expected_crc {
        return Err(
            "Snapshot checksum mismatch.\nWhy: file bytes were modified or corrupted.\nFix: discard the corrupted snapshot.".to_string()
        );
    }

    let mut graph = Box::new(Graph::new(0));
    // SAFETY: length and checksum verified against exact `#[repr(C)] + Copy` `Graph` layout.
    unsafe {
        core::ptr::copy_nonoverlapping(
            payload.as_ptr(),
            (&mut *graph as *mut Graph) as *mut u8,
            actual_size,
        );
    }
    Ok(graph)
}
