//! Pure-Rust zero-dependency reader for VTK XML binary datasets (`.vti`,
//! `.vtp`, `.pvti`, `.pvtp`, and `.pvd`).
//!
//! Supports both `format="appended"` (`encoding="raw"`) and `format="binary"`
//! (Base64 inline), both `LittleEndian` and `BigEndian`, and both `UInt64` and
//! `UInt32` binary length headers.

use std::fs;
use std::path::Path;

use crate::array::{base64_decode, unescape_xml_attr, ArrayDescriptor, DataArray, DataType, DataValues};
use crate::error::{Result, VtkError};
use crate::pvd::{PvdCollection, PvdEntry};
use crate::vti::{Extent3D, PvtiFile, PvtiPiece, VtiGrid};
use crate::vtp::{PvtpFile, VtpCloud};

/// Read and parse a `.vti` (`ImageData`) file from disk.
pub fn read_vti_file(path: impl AsRef<Path>) -> Result<VtiGrid> {
    let bytes = fs::read(path)?;
    read_vti_bytes(&bytes)
}

/// Parse a `.vti` (`ImageData`) document from raw bytes.
pub fn read_vti_bytes(bytes: &[u8]) -> Result<VtiGrid> {
    let (xml_head, appended) = split_xml_and_appended(bytes)?;
    let hdr = parse_vtk_header(xml_head, "ImageData")?;

    let mut whole_extent = None;
    let mut piece_extent = None;
    let mut origin = None;
    let mut spacing = None;
    let mut cell_data = Vec::new();
    let mut point_data = Vec::new();
    let mut field_data = Vec::new();

    #[derive(Clone, Copy, PartialEq, Eq)]
    enum Section {
        None,
        FieldData,
        PointData,
        CellData,
    }
    let mut section = Section::None;

    let mut cursor = 0;
    while let Some(tok) = next_tag(xml_head, &mut cursor)? {
        match (tok.kind, tok.name.as_str()) {
            (TagKind::Open | TagKind::SelfClosing, "ImageData") => {
                whole_extent = Some(Extent3D::from_vtk_string(require_attr(
                    &tok,
                    "WholeExtent",
                )?)?);
                origin = Some(parse_vec3(require_attr(&tok, "Origin")?)?);
                spacing = Some(parse_vec3(require_attr(&tok, "Spacing")?)?);
            }
            (TagKind::Open | TagKind::SelfClosing, "Piece") => {
                piece_extent = Some(Extent3D::from_vtk_string(require_attr(&tok, "Extent")?)?);
            }
            (TagKind::Open, "FieldData") => section = Section::FieldData,
            (TagKind::Close, "FieldData") => section = Section::None,
            (TagKind::Open, "PointData") => section = Section::PointData,
            (TagKind::Close, "PointData") => section = Section::None,
            (TagKind::Open, "CellData") => section = Section::CellData,
            (TagKind::Close, "CellData") => section = Section::None,
            (TagKind::Open | TagKind::SelfClosing, "DataArray") => {
                let body = if tok.kind == TagKind::Open {
                    read_until_close(xml_head, &mut cursor, "DataArray")?
                } else {
                    ""
                };
                let arr = decode_data_array(&tok, body, appended, &hdr)?;
                match section {
                    Section::FieldData => field_data.push(arr),
                    Section::PointData => point_data.push(arr),
                    Section::CellData => cell_data.push(arr),
                    Section::None => {}
                }
            }
            _ => {}
        }
    }

    let whole_extent =
        whole_extent.ok_or_else(|| VtkError::ParseError("missing <ImageData>".into()))?;
    let piece_extent = piece_extent.unwrap_or(whole_extent);
    let origin = origin.ok_or_else(|| VtkError::ParseError("missing Origin".into()))?;
    let spacing = spacing.ok_or_else(|| VtkError::ParseError("missing Spacing".into()))?;

    let mut grid = VtiGrid::new_piece(whole_extent, piece_extent, origin, spacing)?;
    for arr in field_data {
        grid.add_field_data(arr);
    }
    for arr in point_data {
        grid.add_point_data(arr)?;
    }
    for arr in cell_data {
        grid.add_cell_data(arr)?;
    }
    Ok(grid)
}

/// Read and parse a `.vtp` (`PolyData`) file from disk.
pub fn read_vtp_file(path: impl AsRef<Path>) -> Result<VtpCloud> {
    let bytes = fs::read(path)?;
    read_vtp_bytes(&bytes)
}

/// Parse a `.vtp` (`PolyData`) document from raw bytes.
pub fn read_vtp_bytes(bytes: &[u8]) -> Result<VtpCloud> {
    let (xml_head, appended) = split_xml_and_appended(bytes)?;
    let hdr = parse_vtk_header(xml_head, "PolyData")?;

    let mut positions: Vec<[f64; 3]> = Vec::new();
    let mut line_conn: Option<Vec<i64>> = None;
    let mut line_offsets: Option<Vec<i64>> = None;
    let mut point_data = Vec::new();
    let mut cell_data = Vec::new();
    let mut field_data = Vec::new();
    let mut declared_points: Option<usize> = None;

    #[derive(Clone, Copy, PartialEq, Eq)]
    enum Section {
        None,
        FieldData,
        PointData,
        CellData,
        Points,
        Verts,
        Lines,
    }
    let mut section = Section::None;

    let mut cursor = 0;
    while let Some(tok) = next_tag(xml_head, &mut cursor)? {
        match (tok.kind, tok.name.as_str()) {
            (TagKind::Open | TagKind::SelfClosing, "Piece") => {
                if let Some(s) = find_attr(&tok, "NumberOfPoints") {
                    declared_points = Some(s.parse::<usize>().map_err(|_| {
                        VtkError::ParseError(format!("invalid NumberOfPoints '{s}'"))
                    })?);
                }
            }
            (TagKind::Open, "FieldData") => section = Section::FieldData,
            (TagKind::Close, "FieldData") => section = Section::None,
            (TagKind::Open, "PointData") => section = Section::PointData,
            (TagKind::Close, "PointData") => section = Section::None,
            (TagKind::Open, "CellData") => section = Section::CellData,
            (TagKind::Close, "CellData") => section = Section::None,
            (TagKind::Open, "Points") => section = Section::Points,
            (TagKind::Close, "Points") => section = Section::None,
            (TagKind::Open, "Verts") => section = Section::Verts,
            (TagKind::Close, "Verts") => section = Section::None,
            (TagKind::Open, "Lines") => section = Section::Lines,
            (TagKind::Close, "Lines") => section = Section::None,
            (TagKind::Open | TagKind::SelfClosing, "DataArray") => {
                let body = if tok.kind == TagKind::Open {
                    read_until_close(xml_head, &mut cursor, "DataArray")?
                } else {
                    ""
                };
                let arr = decode_data_array(&tok, body, appended, &hdr)?;
                match section {
                    Section::FieldData => field_data.push(arr),
                    Section::PointData => point_data.push(arr),
                    Section::CellData => cell_data.push(arr),
                    Section::Points => {
                        if arr.num_components != 3 {
                            return Err(VtkError::ParseError(format!(
                                "<Points> array must have 3 components, got {}",
                                arr.num_components
                            )));
                        }
                        match &arr.values {
                            DataValues::F64(v) => {
                                positions = v.as_chunks::<3>().0.to_vec();
                            }
                            DataValues::F32(v) => {
                                positions = v
                                    .as_chunks::<3>()
                                    .0
                                    .iter()
                                    .map(|c| [c[0] as f64, c[1] as f64, c[2] as f64])
                                    .collect();
                            }
                            _ => {
                                return Err(VtkError::ParseError(
                                    "<Points> array must be Float32 or Float64".into(),
                                ));
                            }
                        }
                    }
                    Section::Lines => {
                        let ints = values_as_i64_vec(&arr.values)?;
                        if arr.name == "connectivity" {
                            line_conn = Some(ints);
                        } else if arr.name == "offsets" {
                            line_offsets = Some(ints);
                        }
                    }
                    Section::Verts | Section::None => {}
                }
            }
            _ => {}
        }
    }

    if let Some(n) = declared_points {
        if n != positions.len() {
            return Err(VtkError::DimensionMismatch {
                context: "PolyData NumberOfPoints vs <Points>".into(),
                expected: n,
                actual: positions.len(),
            });
        }
    }

    let mut lines = Vec::new();
    if let (Some(conn), Some(offsets)) = (line_conn, line_offsets) {
        let mut prev = 0usize;
        for &end_i64 in &offsets {
            let end = usize::try_from(end_i64).map_err(|_| {
                VtkError::ParseError(format!("negative line offset {end_i64}"))
            })?;
            if end < prev || end > conn.len() {
                return Err(VtkError::ParseError(format!(
                    "invalid line offset {end} (prev={prev}, conn.len={})",
                    conn.len()
                )));
            }
            let seg = &conn[prev..end];
            if seg.len() != 2 {
                return Err(VtkError::ParseError(format!(
                    "expected 2-point line segments, got {} points",
                    seg.len()
                )));
            }
            let a = usize::try_from(seg[0])
                .map_err(|_| VtkError::ParseError("negative line index".into()))?;
            let b = usize::try_from(seg[1])
                .map_err(|_| VtkError::ParseError("negative line index".into()))?;
            lines.push((a, b));
            prev = end;
        }
    }

    let mut cloud = if lines.is_empty() {
        VtpCloud::new(positions)
    } else {
        VtpCloud::with_lines(positions, lines)?
    };
    for arr in field_data {
        cloud.add_field_data(arr);
    }
    for arr in point_data {
        cloud.add_point_data(arr)?;
    }
    for arr in cell_data {
        cloud.add_cell_data(arr)?;
    }
    Ok(cloud)
}

/// Read and parse a `.pvti` (`PImageData`) master file from disk.
pub fn read_pvti_file(path: impl AsRef<Path>) -> Result<PvtiFile> {
    let text = fs::read_to_string(path)?;
    read_pvti_str(&text)
}

/// Parse a `.pvti` (`PImageData`) master XML document.
pub fn read_pvti_str(xml: &str) -> Result<PvtiFile> {
    let _ = parse_vtk_header(xml, "PImageData")?;
    let mut whole_extent = None;
    let mut origin = None;
    let mut spacing = None;
    let mut ghost_level = 0usize;
    let mut point_data = Vec::new();
    let mut cell_data = Vec::new();
    let mut pieces = Vec::new();

    #[derive(Clone, Copy, PartialEq, Eq)]
    enum Section {
        None,
        PointData,
        CellData,
    }
    let mut section = Section::None;

    let mut cursor = 0;
    while let Some(tok) = next_tag(xml, &mut cursor)? {
        match (tok.kind, tok.name.as_str()) {
            (TagKind::Open | TagKind::SelfClosing, "PImageData") => {
                whole_extent = Some(Extent3D::from_vtk_string(require_attr(
                    &tok,
                    "WholeExtent",
                )?)?);
                origin = Some(parse_vec3(require_attr(&tok, "Origin")?)?);
                spacing = Some(parse_vec3(require_attr(&tok, "Spacing")?)?);
                if let Some(g) = find_attr(&tok, "GhostLevel") {
                    ghost_level = g
                        .parse::<usize>()
                        .map_err(|_| VtkError::ParseError(format!("invalid GhostLevel '{g}'")))?;
                }
            }
            (TagKind::Open, "PPointData") => section = Section::PointData,
            (TagKind::Close, "PPointData") => section = Section::None,
            (TagKind::Open, "PCellData") => section = Section::CellData,
            (TagKind::Close, "PCellData") => section = Section::None,
            (TagKind::Open | TagKind::SelfClosing, "PDataArray") => {
                let desc = parse_p_data_array(&tok)?;
                match section {
                    Section::PointData => point_data.push(desc),
                    Section::CellData => cell_data.push(desc),
                    Section::None => {}
                }
            }
            (TagKind::Open | TagKind::SelfClosing, "Piece") => {
                let extent = Extent3D::from_vtk_string(require_attr(&tok, "Extent")?)?;
                let source = unescape_xml_attr(require_attr(&tok, "Source")?);
                pieces.push(PvtiPiece { extent, source });
            }
            _ => {}
        }
    }

    Ok(PvtiFile {
        whole_extent: whole_extent
            .ok_or_else(|| VtkError::ParseError("missing <PImageData>".into()))?,
        origin: origin.ok_or_else(|| VtkError::ParseError("missing Origin".into()))?,
        spacing: spacing.ok_or_else(|| VtkError::ParseError("missing Spacing".into()))?,
        ghost_level,
        point_data,
        cell_data,
        pieces,
    })
}

/// Read and parse a `.pvtp` (`PPolyData`) master file from disk.
pub fn read_pvtp_file(path: impl AsRef<Path>) -> Result<PvtpFile> {
    let text = fs::read_to_string(path)?;
    read_pvtp_str(&text)
}

/// Parse a `.pvtp` (`PPolyData`) master XML document.
pub fn read_pvtp_str(xml: &str) -> Result<PvtpFile> {
    let _ = parse_vtk_header(xml, "PPolyData")?;
    let mut ghost_level = 0usize;
    let mut point_data = Vec::new();
    let mut cell_data = Vec::new();
    let mut piece_sources = Vec::new();

    #[derive(Clone, Copy, PartialEq, Eq)]
    enum Section {
        None,
        PointData,
        CellData,
    }
    let mut section = Section::None;

    let mut cursor = 0;
    while let Some(tok) = next_tag(xml, &mut cursor)? {
        match (tok.kind, tok.name.as_str()) {
            (TagKind::Open | TagKind::SelfClosing, "PPolyData") => {
                if let Some(g) = find_attr(&tok, "GhostLevel") {
                    ghost_level = g
                        .parse::<usize>()
                        .map_err(|_| VtkError::ParseError(format!("invalid GhostLevel '{g}'")))?;
                }
            }
            (TagKind::Open, "PPointData") => section = Section::PointData,
            (TagKind::Close, "PPointData") => section = Section::None,
            (TagKind::Open, "PCellData") => section = Section::CellData,
            (TagKind::Close, "PCellData") => section = Section::None,
            (TagKind::Open | TagKind::SelfClosing, "PDataArray") => {
                let desc = parse_p_data_array(&tok)?;
                match section {
                    Section::PointData => point_data.push(desc),
                    Section::CellData => cell_data.push(desc),
                    Section::None => {}
                }
            }
            (TagKind::Open | TagKind::SelfClosing, "Piece") => {
                let source = unescape_xml_attr(require_attr(&tok, "Source")?);
                piece_sources.push(source);
            }
            _ => {}
        }
    }

    Ok(PvtpFile {
        ghost_level,
        point_data,
        cell_data,
        piece_sources,
    })
}

/// Read and parse a `.pvd` (`Collection`) file from disk.
pub fn read_pvd_file(path: impl AsRef<Path>) -> Result<PvdCollection> {
    let text = fs::read_to_string(path)?;
    read_pvd_str(&text)
}

/// Parse a `.pvd` (`Collection`) XML document.
pub fn read_pvd_str(xml: &str) -> Result<PvdCollection> {
    let _ = parse_vtk_header(xml, "Collection")?;
    let mut collection = PvdCollection::new();
    let mut cursor = 0;
    while let Some(tok) = next_tag(xml, &mut cursor)? {
        if matches!(tok.kind, TagKind::Open | TagKind::SelfClosing) && tok.name == "DataSet" {
            let timestep = require_attr(&tok, "timestep")?
                .parse::<f64>()
                .map_err(|_| VtkError::ParseError("invalid timestep float in .pvd".into()))?;
            let group = find_attr(&tok, "group")
                .map(unescape_xml_attr)
                .unwrap_or_default();
            let part = find_attr(&tok, "part")
                .map(|s| {
                    s.parse::<usize>()
                        .map_err(|_| VtkError::ParseError(format!("invalid part '{s}' in .pvd")))
                })
                .transpose()?
                .unwrap_or(0);
            let file = unescape_xml_attr(require_attr(&tok, "file")?);
            collection.entries.push(PvdEntry {
                timestep,
                group,
                part,
                file,
            });
        }
    }
    Ok(collection)
}

// ---------------------------------------------------------------------------
// Internal XML + binary decoding helpers
// ---------------------------------------------------------------------------

struct VtkHeader {
    little_endian: bool,
    header_is_u64: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TagKind {
    Open,
    Close,
    SelfClosing,
}

struct XmlTag {
    kind: TagKind,
    name: String,
    attrs: Vec<(String, String)>,
}

fn split_xml_and_appended(bytes: &[u8]) -> Result<(&str, Option<&[u8]>)> {
    let needle = b"<AppendedData";
    if let Some(pos) = find_subslice(bytes, needle) {
        let head = std::str::from_utf8(&bytes[..pos]).map_err(|e| {
            VtkError::ParseError(format!("XML header before <AppendedData> is not UTF-8: {e}"))
        })?;
        let rest = &bytes[pos..];
        let gt = rest
            .iter()
            .position(|&b| b == b'>')
            .ok_or_else(|| VtkError::ParseError("unterminated <AppendedData> tag".into()))?;
        let after_gt = &rest[gt + 1..];
        let underscore = after_gt
            .iter()
            .position(|&b| b == b'_')
            .ok_or_else(|| {
                VtkError::ParseError("missing '_' delimiter inside <AppendedData>".into())
            })?;
        let raw_start = &after_gt[underscore + 1..];
        let end_needle = b"</AppendedData>";
        let raw_end = find_subslice(raw_start, end_needle).ok_or_else(|| {
            VtkError::ParseError("missing closing </AppendedData> tag".into())
        })?;
        Ok((head, Some(&raw_start[..raw_end])))
    } else {
        let head = std::str::from_utf8(bytes)
            .map_err(|e| VtkError::ParseError(format!("VTK XML file is not valid UTF-8: {e}")))?;
        Ok((head, None))
    }
}

fn find_subslice(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() || needle.len() > haystack.len() {
        return None;
    }
    haystack.windows(needle.len()).position(|w| w == needle)
}

fn parse_vtk_header(xml: &str, expected_type: &str) -> Result<VtkHeader> {
    let mut cursor = 0;
    while let Some(tok) = next_tag(xml, &mut cursor)? {
        if matches!(tok.kind, TagKind::Open | TagKind::SelfClosing) && tok.name == "VTKFile" {
            let file_type = require_attr(&tok, "type")?;
            if file_type != expected_type {
                return Err(VtkError::ParseError(format!(
                    "expected VTKFile type='{expected_type}', found '{file_type}'"
                )));
            }
            let little_endian = match find_attr(&tok, "byte_order").unwrap_or("LittleEndian") {
                "LittleEndian" => true,
                "BigEndian" => false,
                other => {
                    return Err(VtkError::ParseError(format!(
                        "unsupported byte_order '{other}'"
                    )));
                }
            };
            let header_is_u64 = match find_attr(&tok, "header_type").unwrap_or("UInt32") {
                "UInt64" => true,
                "UInt32" => false,
                other => {
                    return Err(VtkError::ParseError(format!(
                        "unsupported header_type '{other}'"
                    )));
                }
            };
            return Ok(VtkHeader {
                little_endian,
                header_is_u64,
            });
        }
    }
    Err(VtkError::ParseError("missing <VTKFile> root element".into()))
}

fn next_tag(xml: &str, cursor: &mut usize) -> Result<Option<XmlTag>> {
    let bytes = xml.as_bytes();
    while *cursor < bytes.len() {
        let Some(rel_lt) = xml[*cursor..].find('<') else {
            *cursor = bytes.len();
            return Ok(None);
        };
        let start = *cursor + rel_lt;
        // Skip XML declarations <?...?> and comments <!--...-->
        if xml[start..].starts_with("<?") {
            let end = xml[start + 2..]
                .find("?>")
                .ok_or_else(|| VtkError::ParseError("unterminated XML declaration".into()))?;
            *cursor = start + 2 + end + 2;
            continue;
        }
        if xml[start..].starts_with("<!--") {
            let end = xml[start + 4..]
                .find("-->")
                .ok_or_else(|| VtkError::ParseError("unterminated XML comment".into()))?;
            *cursor = start + 4 + end + 3;
            continue;
        }

        // Find matching '>' outside quotes
        let mut i = start + 1;
        let mut in_quote: Option<u8> = None;
        while i < bytes.len() {
            let b = bytes[i];
            match in_quote {
                Some(q) if b == q => in_quote = None,
                Some(_) => {}
                None if b == b'"' || b == b'\'' => in_quote = Some(b),
                None if b == b'>' => break,
                None => {}
            }
            i += 1;
        }
        if i >= bytes.len() {
            return Err(VtkError::ParseError("unterminated XML tag".into()));
        }
        let inner = xml[start + 1..i].trim();
        *cursor = i + 1;

        if let Some(rest) = inner.strip_prefix('/') {
            let name = rest.trim().to_string();
            return Ok(Some(XmlTag {
                kind: TagKind::Close,
                name,
                attrs: Vec::new(),
            }));
        }

        let (kind, body) = if let Some(stripped) = inner.strip_suffix('/') {
            (TagKind::SelfClosing, stripped.trim())
        } else {
            (TagKind::Open, inner)
        };

        let name_end = body
            .find(|c: char| c.is_ascii_whitespace())
            .unwrap_or(body.len());
        let name = body[..name_end].to_string();
        let attrs = parse_attrs(&body[name_end..])?;
        return Ok(Some(XmlTag { kind, name, attrs }));
    }
    Ok(None)
}

fn parse_attrs(s: &str) -> Result<Vec<(String, String)>> {
    let mut attrs = Vec::new();
    let bytes = s.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        while i < bytes.len() && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if i >= bytes.len() {
            break;
        }
        let key_start = i;
        while i < bytes.len() && bytes[i] != b'=' && !bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        let key = &s[key_start..i];
        while i < bytes.len() && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if i >= bytes.len() || bytes[i] != b'=' {
            return Err(VtkError::ParseError(format!(
                "expected '=' after attribute '{key}'"
            )));
        }
        i += 1;
        while i < bytes.len() && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if i >= bytes.len() || (bytes[i] != b'"' && bytes[i] != b'\'') {
            return Err(VtkError::ParseError(format!(
                "expected quoted value for attribute '{key}'"
            )));
        }
        let quote = bytes[i];
        i += 1;
        let val_start = i;
        while i < bytes.len() && bytes[i] != quote {
            i += 1;
        }
        if i >= bytes.len() {
            return Err(VtkError::ParseError(format!(
                "unterminated quoted value for attribute '{key}'"
            )));
        }
        let val = &s[val_start..i];
        i += 1;
        attrs.push((key.to_string(), val.to_string()));
    }
    Ok(attrs)
}

fn find_attr<'a>(tag: &'a XmlTag, key: &str) -> Option<&'a str> {
    tag.attrs
        .iter()
        .find(|(k, _)| k == key)
        .map(|(_, v)| v.as_str())
}

fn require_attr<'a>(tag: &'a XmlTag, key: &str) -> Result<&'a str> {
    find_attr(tag, key).ok_or_else(|| {
        VtkError::ParseError(format!(
            "missing required attribute '{key}' on <{}>",
            tag.name
        ))
    })
}

fn read_until_close<'a>(xml: &'a str, cursor: &mut usize, tag_name: &str) -> Result<&'a str> {
    let close_pat = format!("</{tag_name}>");
    let rel = xml[*cursor..].find(&close_pat).ok_or_else(|| {
        VtkError::ParseError(format!("missing closing tag </{tag_name}>"))
    })?;
    let body = &xml[*cursor..*cursor + rel];
    *cursor += rel + close_pat.len();
    Ok(body)
}

fn parse_vec3(s: &str) -> Result<[f64; 3]> {
    let parts: Vec<&str> = s.split_whitespace().collect();
    if parts.len() != 3 {
        return Err(VtkError::ParseError(format!(
            "expected 3 floats in '{s}', got {}",
            parts.len()
        )));
    }
    let parse_f = |tok: &str| {
        tok.parse::<f64>()
            .map_err(|_| VtkError::ParseError(format!("invalid float '{tok}'")))
    };
    Ok([parse_f(parts[0])?, parse_f(parts[1])?, parse_f(parts[2])?])
}

fn parse_p_data_array(tag: &XmlTag) -> Result<ArrayDescriptor> {
    let name = find_attr(tag, "Name")
        .map(unescape_xml_attr)
        .unwrap_or_default();
    let data_type = DataType::from_vtk_name(require_attr(tag, "type")?)?;
    let num_components = find_attr(tag, "NumberOfComponents")
        .map(|s| {
            s.parse::<usize>().map_err(|_| {
                VtkError::ParseError(format!("invalid NumberOfComponents '{s}'"))
            })
        })
        .transpose()?
        .unwrap_or(1);
    Ok(ArrayDescriptor {
        name,
        data_type,
        num_components,
    })
}

fn decode_data_array(
    tag: &XmlTag,
    body: &str,
    appended: Option<&[u8]>,
    hdr: &VtkHeader,
) -> Result<DataArray> {
    let name = find_attr(tag, "Name")
        .map(unescape_xml_attr)
        .unwrap_or_default();
    let dtype = DataType::from_vtk_name(require_attr(tag, "type")?)?;
    let num_components = find_attr(tag, "NumberOfComponents")
        .map(|s| {
            s.parse::<usize>().map_err(|_| {
                VtkError::ParseError(format!("invalid NumberOfComponents '{s}'"))
            })
        })
        .transpose()?
        .unwrap_or(1);
    let format = find_attr(tag, "format").unwrap_or("ascii");

    let values = match format {
        "appended" => {
            let raw = appended.ok_or_else(|| {
                VtkError::ParseError("DataArray uses format='appended' without <AppendedData>".into())
            })?;
            let offset = require_attr(tag, "offset")?
                .parse::<usize>()
                .map_err(|_| VtkError::ParseError("invalid DataArray offset".into()))?;
            let (payload, _) = decode_framed_slice(raw, offset, hdr)?;
            DataValues::from_bytes(dtype, payload, hdr.little_endian)?
        }
        "binary" => {
            let decoded = base64_decode(body)?;
            let (payload, _) = decode_framed_slice(&decoded, 0, hdr)?;
            DataValues::from_bytes(dtype, payload, hdr.little_endian)?
        }
        other => {
            return Err(VtkError::ParseError(format!(
                "unsupported DataArray format '{other}' (expected 'appended' or 'binary')"
            )));
        }
    };

    DataArray::new(name, num_components, values)
}

fn decode_framed_slice<'a>(
    buf: &'a [u8],
    offset: usize,
    hdr: &VtkHeader,
) -> Result<(&'a [u8], usize)> {
    let hdr_bytes = if hdr.header_is_u64 { 8 } else { 4 };
    if offset + hdr_bytes > buf.len() {
        return Err(VtkError::ParseError(format!(
            "binary header at offset {offset} exceeds buffer length {}",
            buf.len()
        )));
    }
    let payload_len: usize = if hdr.header_is_u64 {
        let arr: [u8; 8] = buf[offset..offset + 8].try_into().expect("8-byte header");
        let n = if hdr.little_endian {
            u64::from_le_bytes(arr)
        } else {
            u64::from_be_bytes(arr)
        };
        usize::try_from(n).map_err(|_| VtkError::ParseError("payload length overflow".into()))?
    } else {
        let arr: [u8; 4] = buf[offset..offset + 4].try_into().expect("4-byte header");
        let n = if hdr.little_endian {
            u32::from_le_bytes(arr)
        } else {
            u32::from_be_bytes(arr)
        };
        n as usize
    };
    let start = offset + hdr_bytes;
    let end = start.checked_add(payload_len).ok_or_else(|| {
        VtkError::ParseError("binary payload end offset overflow".into())
    })?;
    if end > buf.len() {
        return Err(VtkError::ParseError(format!(
            "binary payload [{start}..{end}] exceeds buffer length {}",
            buf.len()
        )));
    }
    Ok((&buf[start..end], end))
}

fn values_as_i64_vec(values: &DataValues) -> Result<Vec<i64>> {
    match values {
        DataValues::I64(v) => Ok(v.clone()),
        DataValues::I32(v) => Ok(v.iter().map(|&x| x as i64).collect()),
        DataValues::U32(v) => Ok(v.iter().map(|&x| x as i64).collect()),
        DataValues::U64(v) => v
            .iter()
            .map(|&x| {
                i64::try_from(x)
                    .map_err(|_| VtkError::ParseError("u64 connectivity exceeds i64".into()))
            })
            .collect(),
        _ => Err(VtkError::ParseError(
            "connectivity/offsets array must have an integer DataType".into(),
        )),
    }
}
