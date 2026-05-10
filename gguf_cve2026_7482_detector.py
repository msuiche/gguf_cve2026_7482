#!/usr/bin/env python3
"""
GGUF CVE-2026-7482 (Bleeding Llama) Detection & Audit Tool

Parses a GGUF file and evaluates every tensor against the exploitation
criteria for the Ollama heap OOB read vulnerability:

  CVE-2026-7482: A tensor's declared shape × type_size exceeds the
  actual on-disk data backing it. When Ollama's quantization path
  calls ConvertToF32(src, srcType, Elements()), Elements() is derived
  from the untrusted shape, causing a heap OOB read that leaks process
  memory (env vars, API keys, user chats) into the quantized output.

Detection criteria (any one is sufficient to flag):
  1. SHAPE_MISMATCH: declared_nbytes (shape × type_size) > file-backed
     bytes for that tensor. This is the primary CVE trigger.
  2. OFFSET_OVERLAP: a tensor's offset range overlaps with another
     tensor's declared range. The ggml C++ loader rejects this, but
     Ollama's Go rewrite may not.
  3. NON_MONOTONIC_OFFSET: tensor offsets are not strictly increasing,
     indicating structural tampering (gguf.cpp line 747 catches this).
  4. EXCEEDS_FILE: the tensor's declared extent (data_offset + offset +
     declared_nbytes) exceeds the file size.
  5. ZERO_DIMENSION: a tensor has a zero-valued dimension, indicating
     an invalid or corrupted tensor descriptor.

Risk levels:
  CRITICAL  — Primary exploitation condition (shape mismatch + exceeds file)
  HIGH      — Structural anomaly that could enable exploitation
  MEDIUM    — Inconsistency that may cause issues in some consumers
  LOW       — Informational; not directly exploitable
  SAFE      — Tensor passes all checks
"""

import struct
import sys
import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from enum import Enum
from typing import Optional

# ── GGUF constants ──────────────────────────────────────────────────────────

GGUF_MAGIC = 0x46554747
GGUF_VERSION_CURRENT = 3
GGUF_DEFAULT_ALIGNMENT = 32

GGUF_VALUE_TYPE_NAMES = {
    0: "UINT8", 1: "INT8", 2: "UINT16", 3: "INT16",
    4: "UINT32", 5: "INT32", 6: "FLOAT32", 7: "BOOL",
    8: "STRING", 9: "ARRAY", 10: "UINT64", 11: "INT64",
    12: "FLOAT64",
}

GGML_TYPE_NAMES = {
    0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 6: "Q5_0", 7: "Q5_1",
    8: "Q8_0", 9: "Q8_1", 10: "Q2_K", 11: "Q3_K", 12: "Q4_K",
    13: "Q5_K", 14: "Q6_K", 15: "Q8_K", 16: "IQ2_XXS", 17: "IQ2_XS",
    18: "IQ3_XXS", 19: "IQ1_S", 20: "IQ4_NL", 21: "IQ3_S", 22: "IQ2_S",
    23: "IQ4_XS", 24: "I8", 25: "I16", 26: "I32", 27: "I64", 28: "F64",
    29: "IQ1_M", 30: "BF16", 34: "TQ1_0", 35: "TQ2_0",
}

SIMPLE_TYPE_SIZES = {0: 4, 1: 2, 24: 1, 25: 2, 26: 4, 27: 8, 28: 8, 30: 2}
BLOCK_TYPE_SIZES = {
    2: (32, 18), 3: (32, 20), 6: (32, 22), 7: (32, 24),
    8: (32, 34), 9: (32, 40), 10: (256, 84), 11: (256, 110),
    12: (256, 144), 13: (256, 176), 14: (256, 210), 15: (256, 292),
}


class RiskLevel(Enum):
    SAFE = 0
    LOW = 1
    MEDIUM = 2
    HIGH = 3
    CRITICAL = 4

    def __str__(self):
        return self.name


# ── Data classes ────────────────────────────────────────────────────────────

@dataclass
class TensorInfo:
    name: str
    n_dimensions: int
    dimensions: list[int]  # as stored in file (reversed from logical)
    qtype: int
    offset: int  # relative to data_offset
    # Computed
    n_elements: int = 0
    declared_nbytes: int = 0
    type_name: str = ""

    def __post_init__(self):
        self.n_elements = 1
        for d in self.dimensions:
            self.n_elements *= d
        self.declared_nbytes = self._compute_nbytes()
        self.type_name = GGML_TYPE_NAMES.get(self.qtype, f"UNKNOWN({self.qtype})")

    def _compute_nbytes(self) -> int:
        if self.qtype in SIMPLE_TYPE_SIZES:
            return self.n_elements * SIMPLE_TYPE_SIZES[self.qtype]
        if self.qtype in BLOCK_TYPE_SIZES:
            block_size, bytes_per_block = BLOCK_TYPE_SIZES[self.qtype]
            if self.n_elements % block_size != 0:
                return -1  # Invalid: not aligned to block size
            return (self.n_elements // block_size) * bytes_per_block
        return -1  # Unknown type


@dataclass
class TensorFinding:
    tensor_name: str
    risk: RiskLevel
    flags: list[str] = field(default_factory=list)
    details: dict = field(default_factory=dict)


@dataclass
class GGUFAuditResult:
    filepath: str
    file_size: int
    magic_valid: bool
    version: int
    tensor_count: int
    metadata_kv_count: int
    alignment: int
    data_offset: int
    metadata: dict
    tensors: list[TensorInfo]
    findings: list[TensorFinding]
    overall_risk: RiskLevel = RiskLevel.SAFE

    def critical_count(self) -> int:
        return sum(1 for f in self.findings if f.risk == RiskLevel.CRITICAL)

    def high_count(self) -> int:
        return sum(1 for f in self.findings if f.risk == RiskLevel.HIGH)

    def any_issues(self) -> bool:
        return any(f.risk != RiskLevel.SAFE for f in self.findings)


# ── GGUF Parser ────────────────────────────────────────────────────────────

class GGUFParser:
    def __init__(self, filepath: str):
        self.filepath = filepath
        self.file_size = os.path.getsize(filepath)
        with open(filepath, "rb") as f:
            self.data = f.read()
        self.pos = 0
        self.endianness = "<"  # little-endian by default

    def _read(self, fmt: str) -> tuple:
        size = struct.calcsize(fmt)
        if self.pos + size > len(self.data):
            raise EOFError(f"Unexpected EOF at pos {self.pos}, need {size} bytes")
        result = struct.unpack_from(self.endianness + fmt, self.data, self.pos)
        self.pos += size
        return result

    def _read_uint32(self) -> int:
        return self._read("I")[0]

    def _read_uint64(self) -> int:
        return self._read("Q")[0]

    def _read_int32(self) -> int:
        return self._read("i")[0]

    def _read_string(self) -> str:
        length = self._read_uint64()
        if self.pos + length > len(self.data):
            raise EOFError(
                f"String read at pos {self.pos}: length={length} exceeds file"
            )
        s = self.data[self.pos : self.pos + length].decode("utf-8", errors="replace")
        self.pos += length
        return s

    def _read_metadata_value(self, vtype: int):
        if vtype == 0:  # UINT8
            return self._read("B")[0]
        elif vtype == 1:  # INT8
            return self._read("b")[0]
        elif vtype == 2:  # UINT16
            return self._read("H")[0]
        elif vtype == 3:  # INT16
            return self._read("h")[0]
        elif vtype == 4:  # UINT32
            return self._read_uint32()
        elif vtype == 5:  # INT32
            return self._read_int32()
        elif vtype == 6:  # FLOAT32
            return self._read("f")[0]
        elif vtype == 7:  # BOOL
            return bool(self._read("B")[0])
        elif vtype == 8:  # STRING
            return self._read_string()
        elif vtype == 9:  # ARRAY
            elem_type = self._read_uint32()
            arr_len = self._read_uint64()
            return [self._read_metadata_value(elem_type) for _ in range(arr_len)]
        elif vtype == 10:  # UINT64
            return self._read_uint64()
        elif vtype == 11:  # INT64
            return self._read("q")[0]
        elif vtype == 12:  # FLOAT64
            return self._read("d")[0]
        else:
            raise ValueError(f"Unknown metadata value type: {vtype}")

    def parse(self) -> GGUFAuditResult:
        # ── Header ──────────────────────────────────────────────────────
        magic = self._read_uint32()
        magic_valid = magic == GGUF_MAGIC

        if not magic_valid:
            # Try big-endian
            if struct.pack(">I", magic) == b"GGUF":
                self.endianness = ">"
                magic_valid = True

        version = self._read_uint32()

        # Endianness detection (v3 upper 16 bits)
        if version > 0xFFFF:
            endian_flag = version >> 16
            version = version & 0xFFFF
            if endian_flag == 1:
                self.endianness = ">"
            else:
                self.endianness = "<"

        tensor_count = self._read_uint64()
        metadata_kv_count = self._read_uint64()

        # ── Metadata ────────────────────────────────────────────────────
        metadata = {}
        alignment = GGUF_DEFAULT_ALIGNMENT
        for _ in range(metadata_kv_count):
            key = self._read_string()
            vtype = self._read_uint32()
            value = self._read_metadata_value(vtype)
            metadata[key] = value
            if key == "general.alignment" and isinstance(value, int):
                alignment = value

        # ── Tensor Info ─────────────────────────────────────────────────
        tensors = []
        for _ in range(tensor_count):
            name = self._read_string()
            n_dims = self._read_uint32()
            dims = [self._read_uint64() for _ in range(n_dims)]
            qtype = self._read_uint32()
            offset = self._read_uint64()
            tensors.append(TensorInfo(
                name=name, n_dimensions=n_dims, dimensions=dims,
                qtype=qtype, offset=offset,
            ))

        data_offset = self._current_aligned_pos(alignment)

        return GGUFAuditResult(
            filepath=self.filepath,
            file_size=self.file_size,
            magic_valid=magic_valid,
            version=version,
            tensor_count=tensor_count,
            metadata_kv_count=metadata_kv_count,
            alignment=alignment,
            data_offset=data_offset,
            metadata=metadata,
            tensors=tensors,
            findings=[],
        )

    def _current_aligned_pos(self, alignment: int) -> int:
        """Compute the data_offset by padding current position to alignment."""
        return ((self.pos + alignment - 1) // alignment) * alignment


# ── Detection Engine ────────────────────────────────────────────────────────

def detect_cve_2026_7482(result: GGUFAuditResult) -> GGUFAuditResult:
    """
    Apply all CVE-2026-7482 detection rules to the parsed GGUF file.
    """
    findings: list[TensorFinding] = []
    file_size = result.file_size
    data_offset = result.data_offset
    alignment = result.alignment

    # Track tensor ranges for overlap detection
    tensor_ranges: list[tuple[str, int, int]] = []  # (name, abs_start, abs_end)

    for t in result.tensors:
        flags = []
        details: dict = {}
        abs_start = data_offset + t.offset
        declared_end = abs_start + t.declared_nbytes
        file_backed_bytes = max(0, file_size - abs_start)

        # ── Check 1: Shape mismatch (PRIMARY CVE trigger) ──────────────
        if t.declared_nbytes < 0:
            flags.append("INVALID_BLOCK_ALIGNMENT")
            details["block_alignment_error"] = (
                f"n_elements={t.n_elements} not divisible by block_size "
                f"for type {t.type_name}"
            )
        elif t.declared_nbytes > file_backed_bytes:
            oob_window = t.declared_nbytes - file_backed_bytes
            flags.append("SHAPE_MISMATCH")
            details["declared_nbytes"] = t.declared_nbytes
            details["file_backed_bytes"] = file_backed_bytes
            details["oob_read_window"] = oob_window
            details["shape"] = t.dimensions
            details["qtype"] = t.type_name
            details["n_elements"] = t.n_elements
            details["exploitation"] = (
                f"ConvertToF32 would read {t.n_elements} elements × "
                f"{SIMPLE_TYPE_SIZES.get(t.qtype, '?')} bytes = "
                f"{t.declared_nbytes} bytes from a {file_backed_bytes}-byte "
                f"buffer, leaking {oob_window} bytes of heap memory"
            )

        # ── Check 2: Exceeds file ──────────────────────────────────────
        if declared_end > file_size and t.declared_nbytes >= 0:
            flags.append("EXCEEDS_FILE")
            details["declared_end"] = declared_end
            details["file_size"] = file_size
            details["overflow_bytes"] = declared_end - file_size

        # ── Check 3: Zero dimension ────────────────────────────────────
        if any(d == 0 for d in t.dimensions):
            flags.append("ZERO_DIMENSION")
            details["zero_dim_idx"] = [
                i for i, d in enumerate(t.dimensions) if d == 0
            ]

        # ── Check 4: Unknown type ──────────────────────────────────────
        if t.declared_nbytes < 0 and "INVALID_BLOCK_ALIGNMENT" not in flags:
            flags.append("UNKNOWN_TYPE")
            details["qtype"] = t.qtype

        # Track range for overlap check
        if t.declared_nbytes >= 0:
            tensor_ranges.append((t.name, abs_start, declared_end))

        # ── Determine risk level ───────────────────────────────────────
        if "SHAPE_MISMATCH" in flags and "EXCEEDS_FILE" in flags:
            risk = RiskLevel.CRITICAL
        elif "SHAPE_MISMATCH" in flags:
            risk = RiskLevel.CRITICAL
        elif "EXCEEDS_FILE" in flags:
            risk = RiskLevel.HIGH
        elif "INVALID_BLOCK_ALIGNMENT" in flags:
            risk = RiskLevel.HIGH
        elif "ZERO_DIMENSION" in flags:
            risk = RiskLevel.HIGH
        elif "UNKNOWN_TYPE" in flags:
            risk = RiskLevel.MEDIUM
        else:
            risk = RiskLevel.SAFE

        findings.append(TensorFinding(
            tensor_name=t.name, risk=risk, flags=flags, details=details,
        ))

    # ── Check 5: Offset overlap (cross-tensor) ─────────────────────────
    for i, (name_i, start_i, end_i) in enumerate(tensor_ranges):
        for j, (name_j, start_j, end_j) in enumerate(tensor_ranges):
            if i >= j:
                continue
            # Overlap if ranges intersect
            if start_i < end_j and start_j < end_i:
                overlap_start = max(start_i, start_j)
                overlap_end = min(end_i, end_j)
                overlap_bytes = overlap_end - overlap_start

                # Add finding to both tensors
                for fi in findings:
                    if fi.tensor_name == name_i:
                        fi.flags.append("OFFSET_OVERLAP")
                        fi.details["overlap_with"] = name_j
                        fi.details["overlap_bytes"] = overlap_bytes
                        if fi.risk.value < RiskLevel.HIGH.value:
                            fi.risk = RiskLevel.HIGH
                    if fi.tensor_name == name_j:
                        fi.flags.append("OFFSET_OVERLAP")
                        fi.details["overlap_with"] = name_i
                        fi.details["overlap_bytes"] = overlap_bytes
                        if fi.risk.value < RiskLevel.HIGH.value:
                            fi.risk = RiskLevel.HIGH

    # ── Check 6: Non-monotonic offsets ─────────────────────────────────
    for i in range(1, len(result.tensors)):
        if result.tensors[i].offset < result.tensors[i - 1].offset:
            for fi in findings:
                if fi.tensor_name == result.tensors[i].name:
                    fi.flags.append("NON_MONOTONIC_OFFSET")
                    fi.details["expected_offset_gte"] = result.tensors[i - 1].offset
                    fi.details["actual_offset"] = result.tensors[i].offset
                    if fi.risk.value < RiskLevel.MEDIUM.value:
                        fi.risk = RiskLevel.MEDIUM

    # ── Overall risk ────────────────────────────────────────────────────
    if findings:
        result.overall_risk = max(findings, key=lambda f: f.risk.value).risk
    result.findings = findings

    return result


# ── Reporting ───────────────────────────────────────────────────────────────

RISK_COLORS = {
    RiskLevel.SAFE:    "\033[92m",   # green
    RiskLevel.LOW:     "\033[94m",   # blue
    RiskLevel.MEDIUM:  "\033[93m",   # yellow
    RiskLevel.HIGH:    "\033[91m",   # red
    RiskLevel.CRITICAL: "\033[1;91m", # bold red
}
RESET = "\033[0m"


def color_risk(risk: RiskLevel) -> str:
    return f"{RISK_COLORS[risk]}{risk.name}{RESET}"


def print_audit_report(result: GGUFAuditResult):
    """Print a human-readable audit report to stdout."""
    print()
    print("=" * 78)
    print("  GGUF CVE-2026-7482 (Bleeding Llama) Detection Report")
    print("=" * 78)
    print()

    # File overview
    print(f"  File:             {result.filepath}")
    print(f"  File size:        {result.file_size:,} bytes")
    print(f"  Magic valid:      {'YES' if result.magic_valid else 'NO - NOT A GGUF FILE'}")
    print(f"  Version:          {result.version}")
    print(f"  Alignment:        {result.alignment}")
    print(f"  Data offset:      {result.data_offset:,}")
    print(f"  Tensor count:     {result.tensor_count}")
    print(f"  Metadata KV pairs: {result.metadata_kv_count}")
    print(f"  Overall risk:     {color_risk(result.overall_risk)} {result.overall_risk.name}")
    print()

    if not result.magic_valid:
        print("  ⛔ NOT A VALID GGUF FILE — cannot proceed with analysis.")
        return

    # Per-tensor findings
    if not result.findings:
        print("  No tensors found in file.")
        return

    print("  " + "-" * 74)
    print("  TENSOR ANALYSIS")
    print("  " + "-" * 74)

    for i, (tensor, finding) in enumerate(
        zip(result.tensors, result.findings)
    ):
        abs_offset = result.data_offset + tensor.offset
        print()
        print(f"  Tensor [{i}]: {tensor.name}")
        print(f"    Type:          {tensor.type_name} (qtype={tensor.qtype})")
        print(f"    Shape:         {tensor.dimensions}")
        print(f"    Elements:      {tensor.n_elements:,}")
        print(f"    Declared size: {tensor.declared_nbytes:,} bytes")
        print(f"    Offset:        {tensor.offset:,} (abs: {abs_offset:,})")

        if finding.risk == RiskLevel.SAFE:
            print(f"    Risk:          {color_risk(finding.risk)} ✓")
        else:
            print(f"    Risk:          {color_risk(finding.risk)}")
            print(f"    Flags:         {', '.join(finding.flags)}")
            for key, val in finding.details.items():
                print(f"    ├ {key}: {val}")

    # Summary
    print()
    print("  " + "-" * 74)
    print("  SUMMARY")
    print("  " + "-" * 74)
    print()

    by_risk = {}
    for f in result.findings:
        by_risk.setdefault(f.risk, []).append(f)

    for risk in [RiskLevel.CRITICAL, RiskLevel.HIGH, RiskLevel.MEDIUM,
                 RiskLevel.LOW, RiskLevel.SAFE]:
        count = len(by_risk.get(risk, []))
        if count > 0:
            print(f"    {color_risk(risk):20s} {count} tensor(s)")

    critical = result.critical_count()
    high = result.high_count()

    print()
    if critical > 0:
        print(f"  ⛔ {critical} tensor(s) match the CVE-2026-7482 exploitation criteria.")
        print(f"     These tensors declare shapes that exceed their on-disk data,")
        print(f"     enabling heap OOB reads via Ollama's quantization path.")
        print()
        print(f"     Attack vector: /api/create (quantize: F32) → ConvertToF32 OOB")
        print(f"     Exfiltration:  /api/push to attacker-controlled registry")
        print()
        print(f"     AFFECTED VERSIONS: Ollama < 0.17.1 with OLLAMA_HOST=0.0.0.0")
    elif high > 0:
        print(f"  ⚠ {high} tensor(s) have structural anomalies that could enable")
        print(f"    exploitation under certain conditions.")
    else:
        print(f"  ✓ No CVE-2026-7482 exploitation criteria detected.")
        print(f"    All tensor declarations are consistent with on-disk data.")

    # ggml C++ loader comparison
    print()
    print("  " + "-" * 74)
    print("  GGML C++ LOADER COMPARISON (gguf.cpp commit a056a26)")
    print("  " + "-" * 74)
    print()

    has_overlap = any("OFFSET_OVERLAP" in f.flags for f in result.findings)
    has_non_monotonic = any(
        "NON_MONOTONIC_OFFSET" in f.flags for f in result.findings
    )
    has_shape_mismatch = any(
        "SHAPE_MISMATCH" in f.flags for f in result.findings
    )

    if has_shape_mismatch:
        print("  • gguf.cpp would REJECT this file: the bulk read")
        print("    gr.read(data->data, ctx->size) would fail because ctx->size")
        print("    (derived from shape × type_size) exceeds nbytes_remain (real")
        print("    file length). The loader returns nullptr cleanly — no leak.")
        print()
        print("  • Ollama's Go rewrite uses io.SectionReader which EOF-clamps")
        print("    reads silently. Pre-allocated buffers retain heap data in the")
        print("    unread tail. This is the root cause of CVE-2026-7482.")

    if has_overlap:
        print()
        print("  • gguf.cpp line 747 (ti.offset != ctx->size) would REJECT this")
        print("    file for non-sequential offsets. Ollama's Go loader has no")
        print("    equivalent monotonic offset check.")

    if has_non_monotonic:
        print()
        print("  • Non-monotonic tensor offsets detected. gguf.cpp validates")
        print("    this invariant; Ollama's Go rewrite does not.")

    if not has_shape_mismatch and not has_overlap and not has_non_monotonic:
        print("  • Both ggml C++ loader and Ollama's Go loader would accept")
        print("    this file. No structural differences in handling detected.")

    print()
    print("=" * 78)


def audit_to_json(result: GGUFAuditResult) -> str:
    """Export audit results as JSON for programmatic consumption."""

    def risk_str(r: RiskLevel) -> str:
        return r.name

    def finding_to_dict(f: TensorFinding) -> dict:
        return {
            "tensor_name": f.tensor_name,
            "risk": risk_str(f.risk),
            "flags": f.flags,
            "details": f.details,
        }

    output = {
        "filepath": result.filepath,
        "file_size": result.file_size,
        "magic_valid": result.magic_valid,
        "version": result.version,
        "alignment": result.alignment,
        "data_offset": result.data_offset,
        "tensor_count": result.tensor_count,
        "metadata_kv_count": result.metadata_kv_count,
        "overall_risk": risk_str(result.overall_risk),
        "tensors": [
            {
                "name": t.name,
                "type": t.type_name,
                "qtype": t.qtype,
                "shape": t.dimensions,
                "n_elements": t.n_elements,
                "declared_nbytes": t.declared_nbytes,
                "offset": t.offset,
            }
            for t in result.tensors
        ],
        "findings": [finding_to_dict(f) for f in result.findings],
        "cve_2026_7482_vulnerable": result.critical_count() > 0,
        "summary": {
            "critical": result.critical_count(),
            "high": result.high_count(),
            "total_tensors": len(result.tensors),
            "safe_tensors": sum(
                1 for f in result.findings if f.risk == RiskLevel.SAFE
            ),
        },
    }
    return json.dumps(output, indent=2)


# ── CLI ─────────────────────────────────────────────────────────────────────

def main():
    import argparse

    parser = argparse.ArgumentParser(
        description="GGUF CVE-2026-7482 (Bleeding Llama) Detection Tool",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Audit a single GGUF file
  python gguf_cve2026_7482_detector.py model.gguf

  # Audit and export JSON report
  python gguf_cve2026_7482_detector.py model.gguf --json -o report.json

  # Audit multiple files
  python gguf_cve2026_7482_detector.py *.gguf

  # Audit POC files from the generator
  python gguf_cve2026_7482_detector.py poc_*.gguf
""",
    )
    parser.add_argument(
        "files", nargs="+", help="GGUF file(s) to audit"
    )
    parser.add_argument(
        "--json", action="store_true",
        help="Output results as JSON"
    )
    parser.add_argument(
        "-o", "--output", type=str, default=None,
        help="Write JSON output to file (use with --json)"
    )
    parser.add_argument(
        "--quiet", action="store_true",
        help="Only print risk summary, skip detailed per-tensor output"
    )

    args = parser.parse_args()

    all_results = []

    for filepath in args.files:
        path = Path(filepath)
        if not path.exists():
            print(f"Error: file not found: {filepath}", file=sys.stderr)
            continue

        try:
            parser_instance = GGUFParser(str(path))
            result = parser_instance.parse()
            result = detect_cve_2026_7482(result)
            all_results.append(result)

            if not args.json:
                if args.quiet:
                    risk_emoji = {
                        RiskLevel.SAFE: "✓",
                        RiskLevel.LOW: "ℹ",
                        RiskLevel.MEDIUM: "⚠",
                        RiskLevel.HIGH: "⚠",
                        RiskLevel.CRITICAL: "⛔",
                    }
                    print(
                        f"  {risk_emoji.get(result.overall_risk, '?')} "
                        f"{result.overall_risk.name:10s} "
                        f"{path.name} "
                        f"({result.critical_count()} critical, "
                        f"{result.high_count()} high, "
                        f"{len(result.tensors)} tensors)"
                    )
                else:
                    print_audit_report(result)

        except EOFError as e:
            print(f"  ⛔ {path.name}: TRUNCATED FILE — {e}", file=sys.stderr)
        except Exception as e:
            print(f"  ⛔ {path.name}: PARSE ERROR — {e}", file=sys.stderr)

    if args.json:
        json_output = json.dumps(
            [
                json.loads(audit_to_json(r))
                for r in all_results
            ],
            indent=2,
        )
        if args.output:
            with open(args.output, "w") as f:
                f.write(json_output)
            print(f"JSON report written to: {args.output}")
        else:
            print(json_output)


if __name__ == "__main__":
    main()
