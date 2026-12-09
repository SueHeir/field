//! Pure-Rust binary and ASCII STL (STereoLithography) reader and writer.
//!
//! Handles the classic real-world STL pitfall where a **binary** STL file's
//! 80-byte header happens to begin with the ASCII string `"solid "`:
//! [`read_stl_bytes`] validates the binary length (`84 + 50 * tri_count`) and
//! checks whether the buffer is actually valid ASCII STL before deciding.

use std::fmt;
use std::fs::File;
use std::io::{self, Read, Write};
use std::path::Path;

use crate::mesh::TriangleMesh;
use crate::vec3::{cross, sub, try_normalize, Vec3};

/// Wire format of an STL file.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StlFormat {
    /// Binary STL (80-byte header + `u32` triangle count + 50-byte records).
    Binary,
    /// Human-readable ASCII STL (`solid ... facet normal ... endsolid`).
    Ascii,
}

/// Error returned when reading or parsing an STL stream.
#[derive(Debug)]
pub enum StlError {
    /// Underlying I/O error.
    Io(io::Error),
    /// Input is too short or truncated mid-record.
    UnexpectedEof(&'static str),
    /// Malformed ASCII syntax or invalid floating-point literal.
    Parse {
        /// 1-based line number where the error occurred.
        line: usize,
        /// Human-readable explanation.
        message: String,
    },
    /// Non-finite (`NaN` or `±Inf`) vertex coordinate encountered.
    NonFiniteCoordinate {
        /// 0-based triangle index.
        triangle: usize,
    },
    /// Binary triangle count disagrees with the byte length of the buffer.
    LengthMismatch {
        /// Byte count declared by the 4-byte triangle count (`84 + 50 * n`).
        expected: usize,
        /// Actual byte count in the input.
        actual: usize,
    },
}

impl fmt::Display for StlError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            StlError::Io(e) => write!(f, "STL I/O error: {e}"),
            StlError::UnexpectedEof(ctx) => write!(f, "unexpected end of STL input ({ctx})"),
            StlError::Parse { line, message } => {
                write!(f, "ASCII STL parse error at line {line}: {message}")
            }
            StlError::NonFiniteCoordinate { triangle } => {
                write!(f, "non-finite vertex coordinate in STL triangle {triangle}")
            }
            StlError::LengthMismatch { expected, actual } => write!(
                f,
                "binary STL byte length mismatch: expected {expected} bytes, got {actual}"
            ),
        }
    }
}

impl std::error::Error for StlError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            StlError::Io(e) => Some(e),
            _ => None,
        }
    }
}

impl From<io::Error> for StlError {
    fn from(e: io::Error) -> Self {
        StlError::Io(e)
    }
}

/// Detect whether `bytes` is binary or ASCII STL.
///
/// Correctly classifies binary STL files whose 80-byte header begins with
/// `"solid "`.
pub fn detect_stl_format(bytes: &[u8]) -> Result<StlFormat, StlError> {
    if bytes.is_empty() {
        return Err(StlError::UnexpectedEof("empty input"));
    }

    let binary_size_matches = if bytes.len() >= 84 {
        let count = u32::from_le_bytes([bytes[80], bytes[81], bytes[82], bytes[83]]) as usize;
        count
            .checked_mul(50)
            .and_then(|n| n.checked_add(84))
            .is_some_and(|expected| expected == bytes.len())
    } else {
        false
    };

    // Check if the buffer looks like genuine ASCII STL: valid UTF-8, no NUL
    // bytes, starts with `solid` (ignoring leading whitespace), and contains
    // `endsolid` (or `facet`).
    let looks_ascii = !bytes.contains(&0)
        && std::str::from_utf8(bytes).ok().is_some_and(|text| {
            let trimmed = text.trim_start();
            let starts_solid = trimmed
                .get(..5)
                .is_some_and(|p| p.eq_ignore_ascii_case("solid"));
            if !starts_solid {
                return false;
            }
            // If binary length ALSO matches (extremely rare coincidence), only
            // classify as ASCII if the body genuinely contains ASCII keywords.
            if binary_size_matches {
                let lower = trimmed.to_ascii_lowercase();
                lower.contains("endsolid") && (lower.contains("facet") || trimmed.lines().count() <= 3)
            } else {
                true
            }
        });

    if looks_ascii {
        Ok(StlFormat::Ascii)
    } else if bytes.len() >= 84 {
        Ok(StlFormat::Binary)
    } else {
        Err(StlError::UnexpectedEof(
            "input is neither valid ASCII STL nor long enough for an 84-byte binary STL header",
        ))
    }
}

/// Load a [`TriangleMesh`] from a binary or ASCII STL file on disk,
/// auto-detecting the format and welding identical vertices.
pub fn read_stl_file(path: impl AsRef<Path>) -> Result<TriangleMesh, StlError> {
    let mut file = File::open(path)?;
    read_stl_reader(&mut file)
}

/// Load a [`TriangleMesh`] from any [`Read`] stream (auto-detecting binary vs
/// ASCII STL).
pub fn read_stl_reader<R: Read>(reader: &mut R) -> Result<TriangleMesh, StlError> {
    let mut bytes = Vec::new();
    reader.read_to_end(&mut bytes)?;
    read_stl_bytes(&bytes)
}

/// Load a [`TriangleMesh`] from in-memory STL bytes (auto-detecting binary vs
/// ASCII STL).
pub fn read_stl_bytes(bytes: &[u8]) -> Result<TriangleMesh, StlError> {
    match detect_stl_format(bytes)? {
        StlFormat::Binary => read_binary_stl(bytes),
        StlFormat::Ascii => {
            let text = std::str::from_utf8(bytes).map_err(|e| StlError::Parse {
                line: 1,
                message: format!("invalid UTF-8 in ASCII STL: {e}"),
            })?;
            read_ascii_stl(text)
        }
    }
}

/// Parse a binary STL byte slice into a [`TriangleMesh`].
///
/// The stored `f32` facet normals are validated for byte layout only; geometric
/// normals are always derived from the triangle vertices in `f64` precision.
pub fn read_binary_stl(bytes: &[u8]) -> Result<TriangleMesh, StlError> {
    if bytes.len() < 84 {
        return Err(StlError::UnexpectedEof("binary STL header (< 84 bytes)"));
    }

    let tri_count = u32::from_le_bytes([bytes[80], bytes[81], bytes[82], bytes[83]]) as usize;
    let expected = tri_count
        .checked_mul(50)
        .and_then(|n| n.checked_add(84))
        .ok_or(StlError::UnexpectedEof("binary STL triangle count overflow"))?;

    if bytes.len() != expected {
        return Err(StlError::LengthMismatch {
            expected,
            actual: bytes.len(),
        });
    }

    let mut triangles = Vec::with_capacity(tri_count);
    for t in 0..tri_count {
        let base = 84 + t * 50;
        // Bytes [base..base+12] are the stored f32 normal; vertices follow at +12.
        let v0 = read_f32_vec3(&bytes[base + 12..base + 24]);
        let v1 = read_f32_vec3(&bytes[base + 24..base + 36]);
        let v2 = read_f32_vec3(&bytes[base + 36..base + 48]);
        // Bytes [base+48..base+50] are the u16 attribute byte count.
        if !is_finite_vec3(v0) || !is_finite_vec3(v1) || !is_finite_vec3(v2) {
            return Err(StlError::NonFiniteCoordinate { triangle: t });
        }
        triangles.push([v0, v1, v2]);
    }

    Ok(TriangleMesh::from_triangles(&triangles))
}

/// Parse an ASCII STL string into a [`TriangleMesh`].
pub fn read_ascii_stl(text: &str) -> Result<TriangleMesh, StlError> {
    #[derive(Clone, Copy, PartialEq, Eq)]
    enum State {
        BeforeSolid,
        InSolid,
        InFacet,
        InLoop,
        AfterLoop,
        Done,
    }

    let mut state = State::BeforeSolid;
    let mut triangles: Vec<[Vec3; 3]> = Vec::new();
    let mut verts: [Vec3; 3] = [[0.0; 3]; 3];
    let mut vert_count = 0usize;

    for (idx, raw_line) in text.lines().enumerate() {
        let line_no = idx + 1;
        let line = raw_line.trim();
        if line.is_empty() {
            continue;
        }

        let mut tokens = line.split_whitespace();
        let kw = tokens.next().unwrap();

        match state {
            State::BeforeSolid => {
                if kw.eq_ignore_ascii_case("solid") {
                    state = State::InSolid;
                } else {
                    return Err(StlError::Parse {
                        line: line_no,
                        message: format!("expected 'solid', found '{kw}'"),
                    });
                }
            }
            State::InSolid => {
                if kw.eq_ignore_ascii_case("facet") {
                    // Optional `normal nx ny nz` follows; validate if present.
                    if let Some(next) = tokens.next() {
                        if !next.eq_ignore_ascii_case("normal") {
                            return Err(StlError::Parse {
                                line: line_no,
                                message: format!("expected 'normal' after 'facet', found '{next}'"),
                            });
                        }
                        let _ = parse_vec3_tokens(&mut tokens, line_no)?;
                    }
                    state = State::InFacet;
                } else if kw.eq_ignore_ascii_case("endsolid") {
                    state = State::Done;
                } else {
                    return Err(StlError::Parse {
                        line: line_no,
                        message: format!("expected 'facet' or 'endsolid', found '{kw}'"),
                    });
                }
            }
            State::InFacet => {
                if kw.eq_ignore_ascii_case("outer") {
                    match tokens.next() {
                        Some(w) if w.eq_ignore_ascii_case("loop") => {
                            vert_count = 0;
                            state = State::InLoop;
                        }
                        other => {
                            return Err(StlError::Parse {
                                line: line_no,
                                message: format!(
                                    "expected 'loop' after 'outer', found '{}'",
                                    other.unwrap_or("<eof>")
                                ),
                            });
                        }
                    }
                } else {
                    return Err(StlError::Parse {
                        line: line_no,
                        message: format!("expected 'outer loop', found '{kw}'"),
                    });
                }
            }
            State::InLoop => {
                if kw.eq_ignore_ascii_case("vertex") {
                    if vert_count >= 3 {
                        return Err(StlError::Parse {
                            line: line_no,
                            message: "more than 3 vertices in a facet loop".to_string(),
                        });
                    }
                    let v = parse_vec3_tokens(&mut tokens, line_no)?;
                    if !is_finite_vec3(v) {
                        return Err(StlError::NonFiniteCoordinate {
                            triangle: triangles.len(),
                        });
                    }
                    verts[vert_count] = v;
                    vert_count += 1;
                } else if kw.eq_ignore_ascii_case("endloop") {
                    if vert_count != 3 {
                        return Err(StlError::Parse {
                            line: line_no,
                            message: format!("expected 3 vertices before 'endloop', got {vert_count}"),
                        });
                    }
                    triangles.push(verts);
                    state = State::AfterLoop;
                } else {
                    return Err(StlError::Parse {
                        line: line_no,
                        message: format!("expected 'vertex' or 'endloop', found '{kw}'"),
                    });
                }
            }
            State::AfterLoop => {
                if kw.eq_ignore_ascii_case("endfacet") {
                    state = State::InSolid;
                } else {
                    return Err(StlError::Parse {
                        line: line_no,
                        message: format!("expected 'endfacet', found '{kw}'"),
                    });
                }
            }
            State::Done => {
                // Allow multi-solid ASCII STL files where another `solid` follows.
                if kw.eq_ignore_ascii_case("solid") {
                    state = State::InSolid;
                } else {
                    return Err(StlError::Parse {
                        line: line_no,
                        message: format!("unexpected trailing token '{kw}' after 'endsolid'"),
                    });
                }
            }
        }
    }

    if state != State::Done {
        return Err(StlError::UnexpectedEof("ASCII STL missing 'endsolid'"));
    }

    Ok(TriangleMesh::from_triangles(&triangles))
}

/// Serialize a [`TriangleMesh`] to binary STL bytes.
///
/// The optional `header` text is copied into the 80-byte header (truncated or
/// zero-padded as needed). Note that binary STL stores coordinates as `f32`.
pub fn to_binary_stl(mesh: &TriangleMesh, header: &str) -> Vec<u8> {
    let mut out = Vec::with_capacity(84 + mesh.triangle_count() * 50);
    write_binary_stl(mesh, header, &mut out).expect("writing to Vec<u8> cannot fail");
    out
}

/// Write a [`TriangleMesh`] in binary STL format to any [`Write`] sink.
pub fn write_binary_stl<W: Write>(
    mesh: &TriangleMesh,
    header: &str,
    writer: &mut W,
) -> io::Result<()> {
    let mut hdr = [0u8; 80];
    let src = header.as_bytes();
    let copy_len = src.len().min(80);
    hdr[..copy_len].copy_from_slice(&src[..copy_len]);
    writer.write_all(&hdr)?;

    let count = u32::try_from(mesh.triangle_count())
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "triangle count exceeds u32::MAX"))?;
    writer.write_all(&count.to_le_bytes())?;

    for ti in 0..mesh.triangle_count() {
        let [a, b, c] = mesh.triangle_vertices(ti);
        let n = try_normalize(cross(sub(b, a), sub(c, a))).unwrap_or([0.0, 0.0, 0.0]);
        write_f32_vec3(writer, n)?;
        write_f32_vec3(writer, a)?;
        write_f32_vec3(writer, b)?;
        write_f32_vec3(writer, c)?;
        writer.write_all(&0u16.to_le_bytes())?;
    }

    Ok(())
}

/// Serialize a [`TriangleMesh`] to ASCII STL format with full `f64` precision.
pub fn to_ascii_stl(mesh: &TriangleMesh, name: &str) -> String {
    let mut buf = Vec::with_capacity(mesh.triangle_count() * 192 + 64);
    write_ascii_stl(mesh, name, &mut buf).expect("writing to Vec<u8> cannot fail");
    String::from_utf8(buf).expect("ASCII STL is valid UTF-8")
}

/// Write a [`TriangleMesh`] in ASCII STL format to any [`Write`] sink.
pub fn write_ascii_stl<W: Write>(
    mesh: &TriangleMesh,
    name: &str,
    writer: &mut W,
) -> io::Result<()> {
    writeln!(writer, "solid {name}")?;
    for ti in 0..mesh.triangle_count() {
        let [a, b, c] = mesh.triangle_vertices(ti);
        let n = try_normalize(cross(sub(b, a), sub(c, a))).unwrap_or([0.0, 0.0, 0.0]);
        writeln!(writer, "  facet normal {:.17e} {:.17e} {:.17e}", n[0], n[1], n[2])?;
        writeln!(writer, "    outer loop")?;
        writeln!(writer, "      vertex {:.17e} {:.17e} {:.17e}", a[0], a[1], a[2])?;
        writeln!(writer, "      vertex {:.17e} {:.17e} {:.17e}", b[0], b[1], b[2])?;
        writeln!(writer, "      vertex {:.17e} {:.17e} {:.17e}", c[0], c[1], c[2])?;
        writeln!(writer, "    endloop")?;
        writeln!(writer, "  endfacet")?;
    }
    writeln!(writer, "endsolid {name}")?;
    Ok(())
}

#[inline]
fn read_f32_vec3(slice: &[u8]) -> Vec3 {
    let x = f32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]) as f64;
    let y = f32::from_le_bytes([slice[4], slice[5], slice[6], slice[7]]) as f64;
    let z = f32::from_le_bytes([slice[8], slice[9], slice[10], slice[11]]) as f64;
    [x, y, z]
}

#[inline]
fn write_f32_vec3<W: Write>(writer: &mut W, v: Vec3) -> io::Result<()> {
    writer.write_all(&(v[0] as f32).to_le_bytes())?;
    writer.write_all(&(v[1] as f32).to_le_bytes())?;
    writer.write_all(&(v[2] as f32).to_le_bytes())?;
    Ok(())
}

#[inline]
fn is_finite_vec3(v: Vec3) -> bool {
    v[0].is_finite() && v[1].is_finite() && v[2].is_finite()
}

fn parse_vec3_tokens<'a>(
    tokens: &mut impl Iterator<Item = &'a str>,
    line: usize,
) -> Result<Vec3, StlError> {
    let mut out = [0.0f64; 3];
    for coord in &mut out {
        let tok = tokens.next().ok_or_else(|| StlError::Parse {
            line,
            message: "expected 3 floating-point coordinates".to_string(),
        })?;
        *coord = tok.parse::<f64>().map_err(|_| StlError::Parse {
            line,
            message: format!("invalid floating-point coordinate '{tok}'"),
        })?;
    }
    Ok(out)
}
