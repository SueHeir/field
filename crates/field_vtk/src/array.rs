//! Typed VTK data arrays and pure-Rust binary / Base64 encoding.

use std::io::Write;

use crate::error::{Result, VtkError};

/// Encoding used for `<DataArray>` binary payloads in VTK XML files.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum BinaryEncoding {
    /// VTK XML `format="appended"` with `<AppendedData encoding="raw">_...`
    /// using 64-bit little-endian byte-length headers (`header_type="UInt64"`).
    ///
    /// This is the fastest, smallest, zero-overhead binary format supported
    /// natively by ParaView and VTK.
    #[default]
    RawAppended,
    /// VTK XML `format="binary"` with inline Base64-encoded payloads (each
    /// prefixed with its 64-bit little-endian byte-length header).
    ///
    /// Produces strictly valid UTF-8 XML while remaining compact and binary-exact.
    Base64Inline,
}

/// Scalar element type stored inside a VTK [`DataArray`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DataType {
    /// 64-bit IEEE-754 float (`Float64`).
    Float64,
    /// 32-bit IEEE-754 float (`Float32`).
    Float32,
    /// 32-bit signed integer (`Int32`).
    Int32,
    /// 64-bit signed integer (`Int64`).
    Int64,
    /// 8-bit unsigned integer (`UInt8`).
    UInt8,
    /// 32-bit unsigned integer (`UInt32`).
    UInt32,
    /// 64-bit unsigned integer (`UInt64`).
    UInt64,
}

impl DataType {
    /// VTK XML `type="..."` attribute name.
    pub const fn vtk_name(self) -> &'static str {
        match self {
            Self::Float64 => "Float64",
            Self::Float32 => "Float32",
            Self::Int32 => "Int32",
            Self::Int64 => "Int64",
            Self::UInt8 => "UInt8",
            Self::UInt32 => "UInt32",
            Self::UInt64 => "UInt64",
        }
    }

    /// Parse a VTK XML `type="..."` attribute name.
    pub fn from_vtk_name(name: &str) -> Result<Self> {
        match name {
            "Float64" => Ok(Self::Float64),
            "Float32" => Ok(Self::Float32),
            "Int32" => Ok(Self::Int32),
            "Int64" => Ok(Self::Int64),
            "UInt8" => Ok(Self::UInt8),
            "UInt32" => Ok(Self::UInt32),
            "UInt64" => Ok(Self::UInt64),
            other => Err(VtkError::ParseError(format!(
                "unsupported VTK DataArray type '{other}'"
            ))),
        }
    }

    /// Size of a single scalar element in bytes.
    pub const fn byte_size(self) -> usize {
        match self {
            Self::Float64 | Self::Int64 | Self::UInt64 => 8,
            Self::Float32 | Self::Int32 | Self::UInt32 => 4,
            Self::UInt8 => 1,
        }
    }
}

/// Typed contiguous storage for a [`DataArray`].
#[derive(Debug, Clone, PartialEq)]
pub enum DataValues {
    /// `Float64` values (flattened component-major per tuple).
    F64(Vec<f64>),
    /// `Float32` values.
    F32(Vec<f32>),
    /// `Int32` values.
    I32(Vec<i32>),
    /// `Int64` values.
    I64(Vec<i64>),
    /// `UInt8` values.
    U8(Vec<u8>),
    /// `UInt32` values.
    U32(Vec<u32>),
    /// `UInt64` values.
    U64(Vec<u64>),
}

impl DataValues {
    /// Scalar element type of this buffer.
    pub fn data_type(&self) -> DataType {
        match self {
            Self::F64(_) => DataType::Float64,
            Self::F32(_) => DataType::Float32,
            Self::I32(_) => DataType::Int32,
            Self::I64(_) => DataType::Int64,
            Self::U8(_) => DataType::UInt8,
            Self::U32(_) => DataType::UInt32,
            Self::U64(_) => DataType::UInt64,
        }
    }

    /// Total number of scalar values (tuples * components).
    pub fn len_scalars(&self) -> usize {
        match self {
            Self::F64(v) => v.len(),
            Self::F32(v) => v.len(),
            Self::I32(v) => v.len(),
            Self::I64(v) => v.len(),
            Self::U8(v) => v.len(),
            Self::U32(v) => v.len(),
            Self::U64(v) => v.len(),
        }
    }

    /// Returns `true` if the buffer contains no scalar values.
    pub fn is_empty(&self) -> bool {
        self.len_scalars() == 0
    }

    /// Total raw payload length in bytes (excluding the VTK length header).
    pub fn byte_len(&self) -> usize {
        self.len_scalars() * self.data_type().byte_size()
    }

    /// Write raw little-endian bytes (without the length header) to `writer`.
    pub fn write_le_bytes<W: Write>(&self, writer: &mut W) -> Result<()> {
        match self {
            Self::F64(v) => {
                for &x in v {
                    writer.write_all(&x.to_le_bytes())?;
                }
            }
            Self::F32(v) => {
                for &x in v {
                    writer.write_all(&x.to_le_bytes())?;
                }
            }
            Self::I32(v) => {
                for &x in v {
                    writer.write_all(&x.to_le_bytes())?;
                }
            }
            Self::I64(v) => {
                for &x in v {
                    writer.write_all(&x.to_le_bytes())?;
                }
            }
            Self::U8(v) => {
                writer.write_all(v)?;
            }
            Self::U32(v) => {
                for &x in v {
                    writer.write_all(&x.to_le_bytes())?;
                }
            }
            Self::U64(v) => {
                for &x in v {
                    writer.write_all(&x.to_le_bytes())?;
                }
            }
        }
        Ok(())
    }

    /// Serialize to a little-endian `Vec<u8>` prefixed with a `u64` byte-length header.
    pub fn to_framed_le_bytes(&self) -> Vec<u8> {
        let payload_len = self.byte_len();
        let mut out = Vec::with_capacity(8 + payload_len);
        out.extend_from_slice(&(payload_len as u64).to_le_bytes());
        let _ = self.write_le_bytes(&mut out);
        out
    }

    /// Decode raw bytes (without the length header) into typed values.
    pub fn from_bytes(dtype: DataType, bytes: &[u8], little_endian: bool) -> Result<Self> {
        let elem = dtype.byte_size();
        if !bytes.len().is_multiple_of(elem) {
            return Err(VtkError::ParseError(format!(
                "byte length {} is not a multiple of {} byte size {}",
                bytes.len(),
                dtype.vtk_name(),
                elem
            )));
        }
        let n = bytes.len() / elem;
        match dtype {
            DataType::Float64 => {
                let mut v = Vec::with_capacity(n);
                for &arr in bytes.as_chunks::<8>().0 {
                    v.push(if little_endian {
                        f64::from_le_bytes(arr)
                    } else {
                        f64::from_be_bytes(arr)
                    });
                }
                Ok(Self::F64(v))
            }
            DataType::Float32 => {
                let mut v = Vec::with_capacity(n);
                for &arr in bytes.as_chunks::<4>().0 {
                    v.push(if little_endian {
                        f32::from_le_bytes(arr)
                    } else {
                        f32::from_be_bytes(arr)
                    });
                }
                Ok(Self::F32(v))
            }
            DataType::Int32 => {
                let mut v = Vec::with_capacity(n);
                for &arr in bytes.as_chunks::<4>().0 {
                    v.push(if little_endian {
                        i32::from_le_bytes(arr)
                    } else {
                        i32::from_be_bytes(arr)
                    });
                }
                Ok(Self::I32(v))
            }
            DataType::Int64 => {
                let mut v = Vec::with_capacity(n);
                for &arr in bytes.as_chunks::<8>().0 {
                    v.push(if little_endian {
                        i64::from_le_bytes(arr)
                    } else {
                        i64::from_be_bytes(arr)
                    });
                }
                Ok(Self::I64(v))
            }
            DataType::UInt8 => Ok(Self::U8(bytes.to_vec())),
            DataType::UInt32 => {
                let mut v = Vec::with_capacity(n);
                for &arr in bytes.as_chunks::<4>().0 {
                    v.push(if little_endian {
                        u32::from_le_bytes(arr)
                    } else {
                        u32::from_be_bytes(arr)
                    });
                }
                Ok(Self::U32(v))
            }
            DataType::UInt64 => {
                let mut v = Vec::with_capacity(n);
                for &arr in bytes.as_chunks::<8>().0 {
                    v.push(if little_endian {
                        u64::from_le_bytes(arr)
                    } else {
                        u64::from_be_bytes(arr)
                    });
                }
                Ok(Self::U64(v))
            }
        }
    }
}

/// A named VTK `<DataArray>` holding scalar, vector, or tensor data.
#[derive(Debug, Clone, PartialEq)]
pub struct DataArray {
    /// Array name as displayed in ParaView (`Name="..."`).
    pub name: String,
    /// Number of scalar components per tuple (`1` = scalar, `3` = vector, `9` = tensor).
    pub num_components: usize,
    /// Underlying typed scalar values.
    pub values: DataValues,
}

impl DataArray {
    /// Construct a general `DataArray`, validating that `num_components >= 1`
    /// and that `values.len_scalars()` is divisible by `num_components`.
    pub fn new(
        name: impl Into<String>,
        num_components: usize,
        values: DataValues,
    ) -> Result<Self> {
        let name = name.into();
        if num_components == 0 {
            return Err(VtkError::InvalidConfig(format!(
                "DataArray '{name}' must have num_components >= 1"
            )));
        }
        if !values.len_scalars().is_multiple_of(num_components) {
            return Err(VtkError::DimensionMismatch {
                context: format!("DataArray '{name}' with {num_components} components"),
                expected: (values.len_scalars() / num_components) * num_components,
                actual: values.len_scalars(),
            });
        }
        Ok(Self {
            name,
            num_components,
            values,
        })
    }

    /// Create a scalar `Float64` array.
    pub fn scalar_f64(name: impl Into<String>, values: Vec<f64>) -> Self {
        Self {
            name: name.into(),
            num_components: 1,
            values: DataValues::F64(values),
        }
    }

    /// Create a 3-component vector `Float64` array from `[x, y, z]` tuples.
    pub fn vector_f64(name: impl Into<String>, vectors: &[[f64; 3]]) -> Self {
        let mut flat = Vec::with_capacity(vectors.len() * 3);
        for v in vectors {
            flat.extend_from_slice(v);
        }
        Self {
            name: name.into(),
            num_components: 3,
            values: DataValues::F64(flat),
        }
    }

    /// Create a 9-component 3x3 tensor `Float64` array.
    pub fn tensor_f64(name: impl Into<String>, tensors: &[[f64; 9]]) -> Self {
        let mut flat = Vec::with_capacity(tensors.len() * 9);
        for t in tensors {
            flat.extend_from_slice(t);
        }
        Self {
            name: name.into(),
            num_components: 9,
            values: DataValues::F64(flat),
        }
    }

    /// Create a scalar `Float32` array.
    pub fn scalar_f32(name: impl Into<String>, values: Vec<f32>) -> Self {
        Self {
            name: name.into(),
            num_components: 1,
            values: DataValues::F32(values),
        }
    }

    /// Create a 3-component vector `Float32` array.
    pub fn vector_f32(name: impl Into<String>, vectors: &[[f32; 3]]) -> Self {
        let mut flat = Vec::with_capacity(vectors.len() * 3);
        for v in vectors {
            flat.extend_from_slice(v);
        }
        Self {
            name: name.into(),
            num_components: 3,
            values: DataValues::F32(flat),
        }
    }

    /// Create a scalar `Int32` array.
    pub fn scalar_i32(name: impl Into<String>, values: Vec<i32>) -> Self {
        Self {
            name: name.into(),
            num_components: 1,
            values: DataValues::I32(values),
        }
    }

    /// Create a scalar `Int64` array.
    pub fn scalar_i64(name: impl Into<String>, values: Vec<i64>) -> Self {
        Self {
            name: name.into(),
            num_components: 1,
            values: DataValues::I64(values),
        }
    }

    /// Create a scalar `UInt8` array.
    pub fn scalar_u8(name: impl Into<String>, values: Vec<u8>) -> Self {
        Self {
            name: name.into(),
            num_components: 1,
            values: DataValues::U8(values),
        }
    }

    /// Create a scalar `UInt64` array.
    pub fn scalar_u64(name: impl Into<String>, values: Vec<u64>) -> Self {
        Self {
            name: name.into(),
            num_components: 1,
            values: DataValues::U64(values),
        }
    }

    /// Scalar element type.
    pub fn data_type(&self) -> DataType {
        self.values.data_type()
    }

    /// Number of tuples (cells, points, or lines) stored in this array.
    pub fn len_tuples(&self) -> usize {
        self.values.len_scalars() / self.num_components
    }

    /// Returns `true` if the array has zero tuples.
    pub fn is_empty(&self) -> bool {
        self.len_tuples() == 0
    }

    /// Borrow the underlying `f64` slice if this is a `Float64` array.
    pub fn as_f64(&self) -> Option<&[f64]> {
        match &self.values {
            DataValues::F64(v) => Some(v),
            _ => None,
        }
    }

    /// Borrow the underlying `i64` slice if this is an `Int64` array.
    pub fn as_i64(&self) -> Option<&[i64]> {
        match &self.values {
            DataValues::I64(v) => Some(v),
            _ => None,
        }
    }

    /// Borrow the underlying `u64` slice if this is a `UInt64` array.
    pub fn as_u64(&self) -> Option<&[u64]> {
        match &self.values {
            DataValues::U64(v) => Some(v),
            _ => None,
        }
    }
}

/// Metadata-only descriptor used in parallel `.pvti` / `.pvtp` master files
/// (`<PDataArray .../>`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ArrayDescriptor {
    /// Array name (`Name="..."`).
    pub name: String,
    /// Scalar element type (`type="..."`).
    pub data_type: DataType,
    /// Number of components (`NumberOfComponents="..."`).
    pub num_components: usize,
}

impl ArrayDescriptor {
    /// Extract a descriptor from a concrete [`DataArray`].
    pub fn from_array(array: &DataArray) -> Self {
        Self {
            name: array.name.clone(),
            data_type: array.data_type(),
            num_components: array.num_components,
        }
    }
}

/// Escape special characters for double-quoted XML attribute values.
pub(crate) fn escape_xml_attr(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    for ch in input.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&apos;"),
            _ => out.push(ch),
        }
    }
    out
}

/// Unescape standard XML entities in attribute values.
pub(crate) fn unescape_xml_attr(input: &str) -> String {
    input
        .replace("&quot;", "\"")
        .replace("&apos;", "'")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&amp;", "&")
}

/// Write a `<DataArray>` XML tag, queueing its payload into `appended` when
/// using [`BinaryEncoding::RawAppended`], or writing Base64 inline when using
/// [`BinaryEncoding::Base64Inline`].
pub(crate) fn write_data_array_xml<W: Write>(
    writer: &mut W,
    indent: &str,
    name: Option<&str>,
    num_components: usize,
    values: &DataValues,
    encoding: BinaryEncoding,
    appended: &mut Vec<u8>,
) -> Result<()> {
    let dtype = values.data_type().vtk_name();
    write!(writer, "{indent}<DataArray type=\"{dtype}\"")?;
    if let Some(n) = name {
        write!(writer, " Name=\"{}\"", escape_xml_attr(n))?;
    }
    if num_components != 1 {
        write!(writer, " NumberOfComponents=\"{num_components}\"")?;
    }
    match encoding {
        BinaryEncoding::RawAppended => {
            let offset = appended.len();
            let payload_len = values.byte_len() as u64;
            appended.extend_from_slice(&payload_len.to_le_bytes());
            values.write_le_bytes(appended)?;
            writeln!(writer, " format=\"appended\" offset=\"{offset}\"/>")?;
        }
        BinaryEncoding::Base64Inline => {
            let framed = values.to_framed_le_bytes();
            let encoded = base64_encode(&framed);
            writeln!(writer, " format=\"binary\">{encoded}</DataArray>")?;
        }
    }
    Ok(())
}

/// Write the trailing `<AppendedData encoding="raw">_...</AppendedData>` block
/// when [`BinaryEncoding::RawAppended`] is active.
pub(crate) fn write_appended_data<W: Write>(
    writer: &mut W,
    encoding: BinaryEncoding,
    appended: &[u8],
) -> Result<()> {
    if encoding == BinaryEncoding::RawAppended {
        writer.write_all(b"  <AppendedData encoding=\"raw\">\n_")?;
        writer.write_all(appended)?;
        writer.write_all(b"\n  </AppendedData>\n")?;
    }
    Ok(())
}

const B64_TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

/// Pure-Rust RFC 4648 Base64 encoder.
pub fn base64_encode(input: &[u8]) -> String {
    let mut out = String::with_capacity(input.len().div_ceil(3) * 4);
    let (chunks, rem) = input.as_chunks::<3>();
    for chunk in chunks {
        let b0 = chunk[0] as u32;
        let b1 = chunk[1] as u32;
        let b2 = chunk[2] as u32;
        let triple = (b0 << 16) | (b1 << 8) | b2;
        out.push(B64_TABLE[((triple >> 18) & 0x3F) as usize] as char);
        out.push(B64_TABLE[((triple >> 12) & 0x3F) as usize] as char);
        out.push(B64_TABLE[((triple >> 6) & 0x3F) as usize] as char);
        out.push(B64_TABLE[(triple & 0x3F) as usize] as char);
    }
    match rem.len() {
        1 => {
            let b0 = rem[0] as u32;
            out.push(B64_TABLE[((b0 >> 2) & 0x3F) as usize] as char);
            out.push(B64_TABLE[((b0 << 4) & 0x3F) as usize] as char);
            out.push('=');
            out.push('=');
        }
        2 => {
            let b0 = rem[0] as u32;
            let b1 = rem[1] as u32;
            let pair = (b0 << 8) | b1;
            out.push(B64_TABLE[((pair >> 10) & 0x3F) as usize] as char);
            out.push(B64_TABLE[((pair >> 4) & 0x3F) as usize] as char);
            out.push(B64_TABLE[((pair << 2) & 0x3F) as usize] as char);
            out.push('=');
        }
        _ => {}
    }
    out
}

/// Pure-Rust RFC 4648 Base64 decoder (ignores ASCII whitespace).
pub fn base64_decode(input: &str) -> Result<Vec<u8>> {
    fn decode_char(b: u8) -> Option<u8> {
        match b {
            b'A'..=b'Z' => Some(b - b'A'),
            b'a'..=b'z' => Some(b - b'a' + 26),
            b'0'..=b'9' => Some(b - b'0' + 52),
            b'+' => Some(62),
            b'/' => Some(63),
            _ => None,
        }
    }

    let clean: Vec<u8> = input
        .bytes()
        .filter(|b| !b.is_ascii_whitespace())
        .collect();
    if !clean.len().is_multiple_of(4) {
        return Err(VtkError::ParseError(format!(
            "invalid Base64 length {} (must be a multiple of 4)",
            clean.len()
        )));
    }
    let mut out = Vec::with_capacity((clean.len() / 4) * 3);
    for chunk in clean.as_chunks::<4>().0 {
        let a = decode_char(chunk[0])
            .ok_or_else(|| VtkError::ParseError("invalid Base64 character".into()))?;
        let b = decode_char(chunk[1])
            .ok_or_else(|| VtkError::ParseError("invalid Base64 character".into()))?;
        if chunk[2] == b'=' && chunk[3] == b'=' {
            out.push((a << 2) | (b >> 4));
        } else if chunk[3] == b'=' {
            let c = decode_char(chunk[2])
                .ok_or_else(|| VtkError::ParseError("invalid Base64 character".into()))?;
            out.push((a << 2) | (b >> 4));
            out.push((b << 4) | (c >> 2));
        } else {
            let c = decode_char(chunk[2])
                .ok_or_else(|| VtkError::ParseError("invalid Base64 character".into()))?;
            let d = decode_char(chunk[3])
                .ok_or_else(|| VtkError::ParseError("invalid Base64 character".into()))?;
            out.push((a << 2) | (b >> 4));
            out.push((b << 4) | (c >> 2));
            out.push((c << 6) | d);
        }
    }
    Ok(out)
}
