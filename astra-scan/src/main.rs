use std::{
    collections::{BTreeMap, BTreeSet},
    env,
    fs::{self, File},
    io::{self, Read, Seek},
    path::{Path, PathBuf},
};

use anyhow::{bail, Context, Result};
use blake3::Hasher;
use byteorder::{LittleEndian, ReadBytesExt};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use walkdir::WalkDir;
use zip::ZipArchive;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Tensor {
    pub tensor_id: String,
    pub source: String,
    pub path: String,
    pub shape: Vec<u64>,
    pub rank: usize,
    pub dtype: String,
    pub elements: u64,
    pub bytes: u64,
    pub role: String,
    pub parameter_group: String,
    pub producer: Option<String>,
    pub consumer: Option<String>,
    pub offset: Option<u64>,
    pub digest: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Operator {
    pub operator_id: String,
    pub operator_type: String,
    pub input_tensor_ids: Vec<String>,
    pub output_tensor_ids: Vec<String>,
    pub parameters: BTreeMap<String, Value>,
    pub implementation: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CudaKernel {
    pub file: String,
    pub function: String,
    pub inputs: Vec<String>,
    pub outputs: Vec<String>,
    pub grid: Option<String>,
    pub block: Option<String>,
    pub shared_memory: Option<String>,
    pub streams: Vec<String>,
    pub synchronization: Vec<String>,
    pub architecture: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CublasCall {
    pub library: String,
    pub function: String,
    pub a: Option<String>,
    pub b: Option<String>,
    pub c: Option<String>,
    pub dimensions: Option<String>,
    pub transpose: Option<String>,
    pub datatype: Option<String>,
    pub compute_type: Option<String>,
    pub alpha: Option<String>,
    pub beta: Option<String>,
    pub workspace: Option<String>,
    pub math_mode: Option<String>,
    pub source_file: String,
    pub line: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ParseResult {
    pub tensors: Vec<Tensor>,
    pub operators: Vec<Operator>,
    pub cuda_kernels: Vec<CudaKernel>,
    pub cublas_calls: Vec<CublasCall>,
    pub files: Vec<String>,
    pub orphan_tensors: Vec<String>,
    pub unbound_cuda_kernels: Vec<String>,
}

fn digest(bytes: &[u8]) -> String {
    let mut h = Hasher::new();
    h.update(bytes);
    h.finalize().to_hex().to_string()
}

fn tensor_id(source: &str, path: &str) -> String {
    digest(format!("{source}:{path}").as_bytes())
}

fn elements(shape: &[u64]) -> u64 {
    shape.iter().copied().product()
}

fn dtype_size(dtype: &str) -> u64 {
    match dtype.to_ascii_uppercase().as_str() {
        "F64" | "FLOAT64" | "DOUBLE" => 8,
        "F32" | "FLOAT32" | "FLOAT" => 4,
        "F16" | "FLOAT16" | "HALF" | "BF16" | "BFLOAT16" => 2,
        "I64" | "INT64" | "U64" | "UINT64" => 8,
        "I32" | "INT32" | "U32" | "UINT32" => 4,
        "I16" | "INT16" | "U16" | "UINT16" => 2,
        "I8" | "INT8" | "U8" | "UINT8" | "BOOL" => 1,
        _ => 0,
    }
}

fn role(path: &str) -> String {
    let p = path.to_ascii_lowercase();

    if p.contains("embed") {
        "embedding".into()
    } else if p.contains("q_proj") || p.contains("query") {
        "attention_query".into()
    } else if p.contains("k_proj") || p.contains("key") {
        "attention_key".into()
    } else if p.contains("v_proj") || p.contains("value") {
        "attention_value".into()
    } else if p.contains("o_proj") || p.contains("out_proj") {
        "attention_output".into()
    } else if p.contains("norm") {
        "normalization".into()
    } else if p.contains("gate") {
        "mlp_gate".into()
    } else if p.contains("up_proj") {
        "mlp_up".into()
    } else if p.contains("down_proj") {
        "mlp_down".into()
    } else if p.contains("lm_head") {
        "language_model_head".into()
    } else {
        "parameter".into()
    }
}

fn parameter_group(path: &str) -> String {
    let parts: Vec<&str> = path.split('.').collect();

    parts
        .iter()
        .find(|p| p.starts_with("layer"))
        .map(|x| (*x).to_string())
        .unwrap_or_else(|| {
            parts
                .iter()
                .take(2)
                .copied()
                .collect::<Vec<_>>()
                .join(".")
        })
}

fn parse_safetensors(path: &Path) -> Result<Vec<Tensor>> {
    let mut f = File::open(path)?;
    let header_size = f.read_u64::<LittleEndian>()?;

    if header_size > 100 * 1024 * 1024 {
        bail!("invalid safetensors header");
    }

    let mut header = vec![0u8; header_size as usize];
    f.read_exact(&mut header)?;

    let json: Value = serde_json::from_slice(&header)?;
    let object = json
        .as_object()
        .context("safetensors header is not an object")?;

    let mut result = Vec::new();

    for (name, meta) in object {
        if name == "__metadata__" {
            continue;
        }

        let shape = meta
            .get("shape")
            .and_then(Value::as_array)
            .context("missing shape")?
            .iter()
            .map(|x| x.as_u64().context("invalid dimension"))
            .collect::<Result<Vec<_>>>()?;

        let dtype = meta
            .get("dtype")
            .and_then(Value::as_str)
            .unwrap_or("UNKNOWN")
            .to_string();

        let data_offsets = meta
            .get("data_offsets")
            .and_then(Value::as_array)
            .context("missing data_offsets")?;

        let begin = data_offsets
            .first()
            .and_then(Value::as_u64)
            .context("invalid begin")?;

        let end = data_offsets
            .get(1)
            .and_then(Value::as_u64)
            .context("invalid end")?;

        let n = end.saturating_sub(begin);

        result.push(Tensor {
            tensor_id: tensor_id(&path.display().to_string(), name),
            source: "safetensors".into(),
            path: name.clone(),
            shape: shape.clone(),
            rank: shape.len(),
            dtype,
            elements: elements(&shape),
            bytes: n,
            role: role(name),
            parameter_group: parameter_group(name),
            producer: None,
            consumer: None,
            offset: Some(begin),
            digest: digest(format!("{name}:{shape:?}:{begin}:{end}").as_bytes()),
        });
    }

    Ok(result)
}

fn parse_npy_header<R: Read>(mut r: R) -> Result<(String, Vec<u64>, usize)> {
    let mut magic = [0u8; 6];
    r.read_exact(&mut magic)?;

    if &magic != b"\x93NUMPY" {
        bail!("invalid npy magic");
    }

    let major = r.read_u8()?;
    let minor = r.read_u8()?;

    let header_len = if major == 1 {
        r.read_u16::<LittleEndian>()? as usize
    } else {
        r.read_u32::<LittleEndian>()? as usize
    };

    let mut header = vec![0u8; header_len];
    r.read_exact(&mut header)?;

    let s = String::from_utf8_lossy(&header);

    let descr = s
        .split("'descr'")
        .nth(1)
        .and_then(|x| x.split('\'').nth(2))
        .unwrap_or("<unknown>")
        .to_string();

    let shape_start = s.find('(').context("missing shape")?;
    let shape_end = s[shape_start..]
        .find(')')
        .map(|x| shape_start + x)
        .context("missing shape end")?;

    let shape_text = &s[shape_start + 1..shape_end];

    let shape = shape_text
        .split(',')
        .filter_map(|x| x.trim().parse::<u64>().ok())
        .collect::<Vec<_>>();

    let _ = minor;

    Ok((descr, shape, 10 + header_len))
}

fn parse_npz(path: &Path) -> Result<Vec<Tensor>> {
    let f = File::open(path)?;
    let mut archive = ZipArchive::new(f)?;
    let mut result = Vec::new();

    for i in 0..archive.len() {
        let mut entry = archive.by_index(i)?;

        if !entry.name().ends_with(".npy") {
            continue;
        }

        let name = entry.name().trim_end_matches(".npy").to_string();

        let (dtype, shape, _) = parse_npy_header(&mut entry)?;
        let size = dtype_size(
            match dtype.as_str() {
                "<f8" | ">f8" => "F64",
                "<f4" | ">f4" => "F32",
                "<f2" | ">f2" => "F16",
                "<i8" | ">i8" => "I64",
                "<i4" | ">i4" => "I32",
                "<i2" | ">i2" => "I16",
                "|i1" => "I8",
                "|u1" => "U8",
                _ => "UNKNOWN",
            },
        );

        let n = elements(&shape);

        result.push(Tensor {
            tensor_id: tensor_id(&path.display().to_string(), &name),
            source: "npz".into(),
            path: name.clone(),
            shape: shape.clone(),
            rank: shape.len(),
            dtype,
            elements: n,
            bytes: n.saturating_mul(size),
            role: role(&name),
            parameter_group: parameter_group(&name),
            producer: None,
            consumer: None,
            offset: None,
            digest: digest(format!("{name}:{shape:?}").as_bytes()),
        });
    }

    Ok(result)
}

fn parse_gguf(path: &Path) -> Result<Vec<Tensor>> {
    let mut f = File::open(path)?;

    let mut magic = [0u8; 4];
    f.read_exact(&mut magic)?;

    if &magic != b"GGUF" {
        bail!("invalid GGUF");
    }

    let version = f.read_u32::<LittleEndian>()?;
    let tensor_count = f.read_u64::<LittleEndian>()?;
    let metadata_count = f.read_u64::<LittleEndian>()?;

    let mut metadata = BTreeMap::<String, String>::new();

    for _ in 0..metadata_count {
        let key_len = f.read_u64::<LittleEndian>()?;

        let mut key = vec![0u8; key_len as usize];
        f.read_exact(&mut key)?;

        let key = String::from_utf8_lossy(&key).to_string();
        let value_type = f.read_u32::<LittleEndian>()?;

        let value = match value_type {
            0 => f.read_u8()?.to_string(),
            1 => f.read_i8()?.to_string(),
            2 => f.read_u16::<LittleEndian>()?.to_string(),
            3 => f.read_i16::<LittleEndian>()?.to_string(),
            4 => f.read_u32::<LittleEndian>()?.to_string(),
            5 => f.read_i32::<LittleEndian>()?.to_string(),
            6 => f.read_f32::<LittleEndian>()?.to_string(),
            7 => f.read_u8()?.to_string(),
            8 => {
                let n = f.read_u64::<LittleEndian>()?;
                let mut v = vec![0u8; n as usize];
                f.read_exact(&mut v)?;
                String::from_utf8_lossy(&v).to_string()
            }
            _ => "ARRAY_OR_UNKNOWN".into(),
        };

        metadata.insert(key, value);
    }

    let mut tensors = Vec::new();

    for _ in 0..tensor_count {
        let name_len = f.read_u64::<LittleEndian>()?;

        let mut name = vec![0u8; name_len as usize];
        f.read_exact(&mut name)?;

        let name = String::from_utf8_lossy(&name).to_string();

        let dimensions = f.read_u32::<LittleEndian>()?;
        let mut shape = Vec::with_capacity(dimensions as usize);

        for _ in 0..dimensions {
            shape.push(f.read_u64::<LittleEndian>()?);
        }

        let dtype_code = f.read_u32::<LittleEndian>()?;
        let offset = f.read_u64::<LittleEndian>()?;

        let dtype = format!("GGML_TYPE_{dtype_code}");
        let n = elements(&shape);

        tensors.push(Tensor {
            tensor_id: tensor_id(&path.display().to_string(), &name),
            source: format!("gguf:v{version}"),
            path: name.clone(),
            shape: shape.clone(),
            rank: shape.len(),
            dtype,
            elements: n,
            bytes: 0,
            role: role(&name),
            parameter_group: parameter_group(&name),
            producer: None,
            consumer: None,
            offset: Some(offset),
            digest: digest(format!("{name}:{shape:?}:{dtype_code}:{offset}").as_bytes()),
        });
    }

    Ok(tensors)
}

fn scan_cuda(path: &Path) -> Result<(Vec<CudaKernel>, Vec<CublasCall>)> {
    let source = fs::read_to_string(path)?;
    let mut kernels = Vec::new();
    let mut calls = Vec::new();

    let lines: Vec<&str> = source.lines().collect();

    for (line_no, line) in lines.iter().enumerate() {
        let trimmed = line.trim();

        if trimmed.contains("__global__") || trimmed.contains("__device__") {
            if let Some(name) = extract_function_name(trimmed) {
                kernels.push(CudaKernel {
                    file: path.display().to_string(),
                    function: name,
                    inputs: extract_arguments(trimmed),
                    outputs: Vec::new(),
                    grid: None,
                    block: None,
                    shared_memory: None,
                    streams: Vec::new(),
                    synchronization: Vec::new(),
                    architecture: detect_architecture(&source),
                });
            }
        }

        if trimmed.contains("cublas") || trimmed.contains("cublasLt") {
            calls.push(CublasCall {
                library: if trimmed.contains("cublasLt") {
                    "cuBLASLt".into()
                } else {
                    "cuBLAS".into()
                },
                function: extract_cublas_function(trimmed),
                a: None,
                b: None,
                c: None,
                dimensions: None,
                transpose: None,
                datatype: None,
                compute_type: None,
                alpha: None,
                beta: None,
                workspace: None,
                math_mode: None,
                source_file: path.display().to_string(),
                line: line_no + 1,
            });
        }
    }

    Ok((kernels, calls))
}

fn extract_function_name(line: &str) -> Option<String> {
    let open = line.find('(')?;
    let before = &line[..open];

    before
        .split_whitespace()
        .last()
        .map(|x| x.trim_matches('*').to_string())
}

fn extract_arguments(line: &str) -> Vec<String> {
    let Some(start) = line.find('(') else {
        return Vec::new();
    };

    let Some(end) = line.rfind(')') else {
        return Vec::new();
    };

    line[start + 1..end]
        .split(',')
        .filter_map(|x| x.split_whitespace().last())
        .map(|x| x.trim_matches('*').to_string())
        .collect()
}

fn extract_cublas_function(line: &str) -> String {
    line.split(|c: char| !c.is_ascii_alphanumeric() && c != '_')
        .find(|x| x.starts_with("cublas"))
        .unwrap_or("unknown")
        .to_string()
}

fn detect_architecture(source: &str) -> Vec<String> {
    let mut result = BTreeSet::new();

    for token in source.split(|c: char| !c.is_ascii_alphanumeric() && c != '_') {
        if token.starts_with("sm_") {
            result.insert(token.to_string());
        }

        if token.starts_with("compute_") {
            result.insert(token.to_string());
        }
    }

    result.into_iter().collect()
}

fn walk(root: &Path) -> Result<ParseResult> {
    let mut files = Vec::new();
    let mut tensors = Vec::new();
    let mut operators = Vec::new();
    let mut cuda_kernels = Vec::new();
    let mut cublas_calls = Vec::new();

    for entry in WalkDir::new(root)
        .follow_links(false)
        .into_iter()
        .filter_map(|x| x.ok())
    {
        if !entry.file_type().is_file() {
            continue;
        }

        let path = entry.path();
        let rel = path.strip_prefix(root).unwrap_or(path);
        let rel_string = rel.display().to_string();

        files.push(rel_string.clone());

        match path
            .extension()
            .and_then(|x| x.to_str())
            .unwrap_or("")
            .to_ascii_lowercase()
            .as_str()
        {
            "safetensors" => {
                tensors.extend(parse_safetensors(path)?);
            }

            "npz" => {
                tensors.extend(parse_npz(path)?);
            }

            "gguf" => {
                tensors.extend(parse_gguf(path)?);
            }

            "cu" | "cuh" => {
                let (k, c) = scan_cuda(path)?;
                cuda_kernels.extend(k);
                cublas_calls.extend(c);
            }

            _ => {}
        }
    }

    let mut tensor_names = BTreeMap::<String, String>::new();

    for t in &tensors {
        tensor_names.insert(t.path.clone(), t.tensor_id.clone());
    }

    for t in &tensors {
        let implementation = if t.role.starts_with("attention") {
            Some("CUDA_ATTENTION".into())
        } else if t.role.starts_with("mlp") {
            Some("CUDA_MLP".into())
        } else if t.role == "normalization" {
            Some("CUDA_NORMALIZATION".into())
        } else {
            None
        };

        if let Some(implementation) = implementation {
            operators.push(Operator {
                operator_id: digest(
                    format!("{}:{}", t.tensor_id, implementation).as_bytes(),
                ),
                operator_type: t.role.clone(),
                input_tensor_ids: vec![t.tensor_id.clone()],
                output_tensor_ids: Vec::new(),
                parameters: BTreeMap::new(),
                implementation: Some(implementation),
            });
        }
    }

    let referenced_cuda = cuda_kernels
        .iter()
        .map(|x| x.function.clone())
        .collect::<BTreeSet<_>>();

    let mut orphan_tensors = Vec::new();

    for t in &tensors {
        let referenced = operators.iter().any(|o| {
            o.input_tensor_ids.contains(&t.tensor_id)
                || o.output_tensor_ids.contains(&t.tensor_id)
        });

        if !referenced {
            orphan_tensors.push(t.tensor_id.clone());
        }
    }

    let unbound_cuda_kernels = cuda_kernels
        .iter()
        .filter(|k| {
            !operators
                .iter()
                .any(|o| o.implementation.as_deref() == Some(k.function.as_str()))
        })
        .map(|k| k.function.clone())
        .collect::<Vec<_>>();

    let _ = tensor_names;
    let _ = referenced_cuda;

    Ok(ParseResult {
        tensors,
        operators,
        cuda_kernels,
        cublas_calls,
        files,
        orphan_tensors,
        unbound_cuda_kernels,
    })
}

fn main() -> Result<()> {
    let root = env::args()
        .nth(1)
        .map(PathBuf::from)
        .unwrap_or(env::current_dir()?);

    let result = walk(&root)?;

    let output = serde_json::to_string_pretty(&result)?;

    println!("{output}");

    Ok(())
}
