# CVE-2026-7482 (Bleeding Llama) Detection Tools

Security research tools for detecting the critical Ollama heap OOB read vulnerability (CVSS 9.1).

## Background

CVE-2026-7482 is an unauthenticated heap out-of-bounds read vulnerability in Ollama versions before 0.17.1. When a malicious GGUF model file is processed via `/api/create` with `quantize=F32`, the quantization path reads past the end of the source buffer, leaking process memory (environment variables, API keys, user chats) into the output model.

**Attack Vector:** Attacker uploads malicious GGUF → `/api/create` with `quantize=F32` → `ConvertToF32` OOB read → `/api/push` exfiltration

**Affected:** ~300,000 internet-exposed Ollama servers running with `OLLAMA_HOST=0.0.0.0`

**Fix:** Ollama 0.17.1+

---

## POC Generator: `gguf_cve2026_7482_poc.py`

Generates 4 malicious GGUF files demonstrating different exploitation patterns:

| File | Tensor | Declared | Actual | OOB Window | Type |
|------|--------|----------|--------|------------|------|
| `poc_basic_shape_mismatch.gguf` | token_embd.weight | 1,024 B | 128 B | 896 B | Basic mismatch |
| `poc_bleeding_llama.gguf` | blk.0.attn_q.weight | 8,192 B | 256 B | 7,936 B | Full attack chain |
| `poc_multi_tensor.gguf` | blk.0.ffn_up.weight | 16,384 B | 512 B | 15,360 B | Hidden among legit tensors |
| `poc_offset_overlap.gguf` | tensor_b | 8,192 B | 1,536 B | 6,656 B | Offset overlap variant |

```bash
python3 gguf_cve2026_7482_poc.py
```

---

## Detection Tool: `gguf_cve2026_7482_detector.py`

Full GGUF v3 parser with a 6-rule detection engine. Analyzes any GGUF file for structural anomalies that could indicate exploitation attempts or corrupted files.

### Usage

```bash
# Detailed report on a single file
python3 gguf_cve2026_7482_detector.py model.gguf

# Quick scan of multiple files
python3 gguf_cve2026_7482_detector.py *.gguf --quiet

# JSON output for CI/CD integration
python3 gguf_cve2026_7482_detector.py model.gguf --json -o report.json
```

### Detection Rules Explained

#### SHAPE_MISMATCH (CRITICAL)

**What it is:** The tensor's declared size (shape × type_size) is larger than the actual file-backed data available.

**Why it's flagged:** This is the primary trigger for CVE-2026-7482. The metadata says "this tensor contains X bytes" but the file only contains Y bytes. When Ollama's quantization code converts F16→F32, it trusts the shape and attempts to read X bytes from a Y-byte buffer, reading past the end into heap memory.

**Example:** A tensor declares shape=[4096] with F16 type = 8,192 bytes, but the file only contains 256 bytes after the tensor's offset. The remaining 7,936 bytes would be uninitialized heap memory.

**Security impact:** Direct exploit path for memory disclosure in vulnerable Ollama versions.

---

#### EXCEEDS_FILE (CRITICAL/HIGH)

**What it is:** The tensor's absolute end position (data_offset + tensor_offset + declared_size) extends past the end of the file.

**Why it's flagged:** The tensor's declared range literally doesn't fit within the file. This is a stronger form of SHAPE_MISMATCH that considers absolute positioning.

**Example:** File is 1,000 bytes total. A tensor at offset 900 declares 1,024 bytes of data. End = 1,924 > 1,000.

**Security impact:** When combined with SHAPE_MISMATCH, confirms exploitability. Alone, indicates severe structural corruption.

---

#### OFFSET_OVERLAP (HIGH)

**What it is:** Two tensors have declared ranges that overlap each other.

**Why it's flagged:** In a valid GGUF file, tensor data regions should not overlap. Overlapping ranges indicate the file was manually crafted or corrupted. The ggml C++ loader explicitly rejects non-monotonic offsets (gguf.cpp line 747), but Ollama's Go rewrite may not enforce this check.

**Example:** Tensor A at offset 0 declares 1,024 bytes. Tensor B at offset 512 declares 1,024 bytes. Bytes 512-1023 are claimed by both.

**Security impact:** Structural anomaly that could cause undefined behavior in loaders. May indicate tampering.

---

#### NON_MONOTONIC_OFFSET (MEDIUM)

**What it is:** Tensor offsets are not in strictly increasing order.

**Why it's flagged:** The GGUF format expects tensors to be stored sequentially. A later tensor having a smaller offset than an earlier one violates this assumption. The ggml C++ loader checks `ti.offset != ctx->size` to enforce sequential layout.

**Example:** Tensor 0 has offset 1000, Tensor 1 has offset 500. This is non-monotonic.

**Security impact:** Indicates file structure tampering. May cause parsing errors or incorrect tensor data association in some loaders.

---

#### ZERO_DIMENSION (HIGH)

**What it is:** A tensor has a dimension value of zero.

**Why it's flagged:** A zero dimension makes the tensor mathematically invalid (zero elements). While technically possible in some edge cases, this is usually a sign of corrupted metadata or an intentionally malformed file.

**Example:** Shape = [768, 0, 768] → 768 × 0 × 768 = 0 elements, but metadata may still declare a non-zero byte size.

**Security impact:** Invalid tensors that could cause division-by-zero, allocation issues, or parsing failures in downstream consumers.

---

#### INVALID_BLOCK_ALIGNMENT (HIGH)

**What it is:** A quantized block-type tensor (Q4_0, Q4_K, etc.) has an element count not divisible by its block size.

**Why it's flagged:** Block quantization types require elements to be organized into fixed-size blocks. For example, Q4_0 uses 32-element blocks. A tensor with 100 elements cannot be encoded as Q4_0 (100 % 32 != 0).

**Example:** 1,000 elements declared as Q4_K (block size 256). 1000 % 256 = 232 ≠ 0.

**Security impact:** Indicates malformed quantization metadata. Decoding would fail or produce incorrect results.

---

### Output Examples

**Quiet mode:**
```
  CRITICAL     bleeding-llama.gguf (1 critical, 0 high, 1 tensors)
  SAFE         legitimate-model.gguf  (0 critical, 0 high, 287 tensors)
```

**JSON output structure:**
```json
{
  "filepath": "model.gguf",
  "overall_risk": "CRITICAL",
  "cve_2026_7482_vulnerable": true,
  "summary": {"critical": 1, "high": 0, "total_tensors": 1},
  "tensors": [...],
  "findings": [...]
}
```

---

## Technical Details

### Why ggml C++ is Safe, Ollama Go Was Vulnerable

The ggml C++ loader maintains a `nbytes_remain` invariant initialized from the real file length. Every read through `gguf_reader::read()` checks against this counter and fails cleanly if exhausted. The bulk tensor read `gr.read(data->data, ctx->size)` simply cannot read past EOF.

Ollama's Go rewrite uses `io.SectionReader` which silently EOF-clamps reads. When code pre-allocates a buffer based on declared metadata and then performs an unbounded read, the unread portion of the buffer remains uninitialized, containing whatever was previously on the heap (environment variables, API keys, other user data).

### GGUF Format Structure

```
+--------+----------+-------------------+
| Header | Metadata | Tensor Info Array |
+--------+----------+-------------------+
              |
              v
         (padding to alignment)
              |
              v
+-------------------------------------+
|           Tensor Data Blob          |
+-------------------------------------+
```

The vulnerability exists because the tensor metadata (shape, type, offset) is not validated against the actual file size before being used for buffer allocation and copying.

---

## References

- [CVE-2026-7482 - cvefeed.io](https://cvefeed.io/vuln/detail/CVE-2026-7482)
- [Bleeding Llama - Cyera Research](https://www.cyera.com/research/bleeding-llama-critical-unauthenticated-memory-leak-in-ollama)
- [NYU Shanghai RITS - Bleeding Llama](https://rits.shanghai.nyu.edu/ai/bleeding-llama-critical-unauthenticated-memory-leak-hits-300000-ollama-servers)
- [Ollama Security Advisory](https://github.com/ollama/ollama/security)
