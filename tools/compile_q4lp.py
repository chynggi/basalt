#!/usr/bin/env python3
"""Compile .q4lp v4 UTF-8 byte-DFA language policy tables directly from a .basalt pack + UCD 17.0.

Adapted from Burntgogi/qwen4-35B-lang-output (Apache-2.0).

Example:
    python3 tools/compile_q4lp.py \\
        --model models/Qwen4-35B-A3B-Heretic-v3-KO-Gate-Ada.basalt \\
        --out-dir data/q4lp \\
        --profiles ko,ko-cjk,en,ja,ru,zh-Hans,zh-Hant
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re
import struct
import subprocess
import sys
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from serve.engine.modelfile import ModelFile

(CP_FORBIDDEN, CP_NEUTRAL, CP_BASE_GENERAL, CP_BASE_KANA, CP_BASE_CYRL,
 CP_COMB_GENERAL, CP_COMB_KANA, CP_COMB_CYRL) = range(8)

PINNED_UCD17_SHA256 = "8b8c633595741bfa859cf4ac655d26c4ddbe15c44b2d144cd77362cb9b1515fc"
DEFAULT_UCD_DIR = ROOT / "data" / "ucd17"

_CJK_STRUCTURAL = ((0x2FF0, 0x2FFF), (0x31C0, 0x31EF))
_TECH_SYMBOLS = np.array([0x00B5, 0x03BC, 0x2126, 0x03A9, 0x03C0, 0x0394, 0x03A3], dtype=np.int32)
_EMOJI_JOIN_COMB = np.array([0x200D, 0xFE0E, 0xFE0F], dtype=np.int32)
_CJK_PUNCT = frozenset(("Hani", "Hira", "Kana", "Hang", "Bopo"))
_KANA_ONLY_COMB = (0x3099, 0x309A)
_LINE_RE = re.compile(r"^([0-9A-Fa-f]+)(?:\.\.([0-9A-Fa-f]+))?\s*;\s*([^#]+?)(?:\s*#\s*([A-Za-z][A-Za-z&]).*)?$")
_HEX_BYTE_RE = re.compile(r"^<0x([0-9A-Fa-f]{2})>$")


@dataclass(frozen=True)
class ProfileSpec:
    name: str
    allowed_scripts: frozenset[str]
    allow_cjk_punct: bool = False
    allow_kana_base: bool = False
    allow_cyrl_base: bool = False
    allow_tech_symbols: bool = True


PROFILES: dict[str, ProfileSpec] = {
    "ko": ProfileSpec("ko", frozenset(("Hang", "Latn")), allow_cjk_punct=True),
    "ko-cjk": ProfileSpec("ko-cjk", frozenset(("Hang", "Hani", "Hira", "Kana", "Latn")), allow_cjk_punct=True, allow_kana_base=True),
    **{k: ProfileSpec(k, frozenset(("Latn",))) for k in ("en", "de", "fr", "es", "pl", "vi", "sr-Latn")},
    **{k: ProfileSpec(k, frozenset(("Cyrl", "Latn")), allow_cyrl_base=True) for k in ("ru", "uk", "sr-Cyrl")},
    "ru-strict-script": ProfileSpec("ru-strict-script", frozenset(("Cyrl",)), allow_cyrl_base=True),
    "ja": ProfileSpec("ja", frozenset(("Hani", "Hira", "Kana", "Latn")), allow_cjk_punct=True, allow_kana_base=True),
    "zh-Hans": ProfileSpec("zh-Hans", frozenset(("Hani", "Latn")), allow_cjk_punct=True),
    "zh-Hant": ProfileSpec("zh-Hant", frozenset(("Hani", "Bopo", "Latn")), allow_cjk_punct=True),
}


def _gpt2_char_to_byte() -> dict[str, int]:
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = list(bs)
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


def load_ucd(ucd_dir: Path):
    pva, sc_raw, scx_raw = ((ucd_dir / f).read_bytes() for f in ("PropertyValueAliases.txt", "Scripts.txt", "ScriptExtensions.txt"))
    digest = hashlib.sha256(pva + sc_raw + scx_raw).hexdigest()
    if digest != PINNED_UCD17_SHA256:
        raise ValueError(f"UCD 17.0 digest mismatch: got {digest}, expected {PINNED_UCD17_SHA256}")

    short_by_long: dict[str, str] = {}
    for line in pva.decode("utf-8").splitlines():
        if line.startswith(("sc ;", "sc;")):
            parts = [p.strip() for p in line.split(";")]
            if len(parts) >= 3:
                short_by_long[parts[2]] = short_by_long[parts[1]] = parts[1]

    codes, code_to_id = ["Zzzz"], {"Zzzz": 0}
    sc_id = np.zeros(0x110000, dtype=np.uint16)
    gk = np.zeros(0x110000, dtype=np.uint8)
    for line in sc_raw.decode("utf-8").splitlines():
        m = _LINE_RE.match(line) if line and line[0] != "#" else None
        if not m:
            continue
        lo, hi = int(m.group(1), 16), int(m.group(2) or m.group(1), 16)
        sc = short_by_long.get(m.group(3).strip(), m.group(3).strip())
        sid = code_to_id.setdefault(sc, len(codes))
        if sid == len(codes):
            codes.append(sc)
        sc_id[lo : hi + 1] = sid
        gc = m.group(4) or ""
        gk[lo : hi + 1] = (
            2 if gc in ("Mn", "Mc", "Me") else
            1 if gc in ("Cc", "Cf", "Cs", "Co") else
            3 if gc[:1] in ("Z", "P") else 4
        )

    scx_ranges = []
    for line in scx_raw.decode("utf-8").splitlines():
        m = _LINE_RE.match(line) if line and line[0] != "#" else None
        if m:
            scx_ranges.append((int(m.group(1), 16), int(m.group(2) or m.group(1), 16), frozenset(m.group(3).split())))

    return tuple(codes), sc_id, gk, sc_id * np.uint16(5) + gk, tuple(scx_ranges)


def build_cp_class_table(profile_name: str, ucd_db) -> tuple[np.ndarray, int]:
    spec = PROFILES[profile_name]
    codes, sc_id, gk, sc_gk_key, scx_ranges = ucd_db
    common_id, inh_id = codes.index("Zyyy"), codes.index("Zinh")

    lut = np.zeros(len(codes) * 5, dtype=np.uint8)
    for sid, code in enumerate(codes):
        if code in spec.allowed_scripts or code == "Zyyy":
            if spec.allow_cyrl_base and code == "Cyrl":
                lut[sid * 5 + 2] = CP_COMB_CYRL
                lut[sid * 5 + 3] = CP_NEUTRAL
                lut[sid * 5 + 4] = CP_BASE_CYRL
            elif spec.allow_kana_base and code in ("Hira", "Kana"):
                lut[sid * 5 + 2] = CP_COMB_KANA
                lut[sid * 5 + 3] = CP_NEUTRAL
                lut[sid * 5 + 4] = CP_BASE_KANA
            else:
                lut[sid * 5 + 2] = CP_COMB_GENERAL
                lut[sid * 5 + 3] = CP_NEUTRAL
                lut[sid * 5 + 4] = CP_BASE_GENERAL
        elif code == "Zinh":
            lut[sid * 5 + 2] = CP_COMB_GENERAL

    cls = lut[sc_gk_key].copy()
    for lo, hi, scx in scx_ranges:
        sl_sc = sc_id[lo : hi + 1]
        sl_gk = gk[lo : hi + 1]
        is_ci = (sl_sc == common_id) | (sl_sc == inh_id)
        if not (scx & spec.allowed_scripts):
            if spec.allow_cjk_punct and (scx & _CJK_PUNCT):
                cls[lo : hi + 1][is_ci & (sl_gk != 3)] = CP_FORBIDDEN
            else:
                cls[lo : hi + 1][is_ci] = CP_FORBIDDEN
        elif spec.allow_cyrl_base and scx == frozenset(("Cyrl",)):
            cls[lo : hi + 1][is_ci & (sl_gk == 2)] = CP_COMB_CYRL

    for cp in _KANA_ONLY_COMB:
        cls[cp] = CP_COMB_KANA if spec.allow_kana_base else CP_FORBIDDEN
    if spec.allow_tech_symbols:
        cls[_TECH_SYMBOLS] = CP_BASE_GENERAL
    cls[_EMOJI_JOIN_COMB] = CP_COMB_GENERAL

    cls[0x00:0x20] = CP_FORBIDDEN
    cls[[0x09, 0x0A, 0x0D]] = CP_NEUTRAL
    cls[0x7F:0xA0] = CP_FORBIDDEN
    cls[0xD800:0xE000] = CP_FORBIDDEN
    cls[0xFFFD] = CP_FORBIDDEN
    for lo, hi in _CJK_STRUCTURAL:
        cls[lo : hi + 1] = CP_FORBIDDEN

    num_roots = 2 + (1 if spec.allow_kana_base else 0) + (1 if spec.allow_cyrl_base else 0)
    return cls, num_roots


def load_pack_vocab(model_path: Path, explicit_eos: list[int] | None):
    mf = ModelFile(str(model_path))
    vocab_map: dict[str, int] = json.loads(mf.read("tokenizer/vocab.json"))
    tok_types_list: list[int] = json.loads(mf.read("tokenizer/token_type.json"))
    n_vocab = len(tok_types_list)

    id_to_piece = [""] * n_vocab
    for piece, tid in vocab_map.items():
        if 0 <= tid < n_vocab:
            id_to_piece[tid] = piece

    c2b = _gpt2_char_to_byte()
    offsets = np.zeros(n_vocab + 1, dtype=np.uint32)
    chunks: list[bytes] = []
    cur = 0
    for tid in range(n_vocab):
        ty = tok_types_list[tid]
        piece = id_to_piece[tid]
        raw = b""
        if ty == 1:
            ba = bytearray()
            for ch in piece:
                b = c2b.get(ch)
                if b is not None:
                    ba.append(b)
                else:
                    ba.extend(ch.encode("utf-8"))
            raw = bytes(ba)
        elif ty == 6:
            m = _HEX_BYTE_RE.match(piece)
            raw = bytes([int(m.group(1), 16)]) if m else b""
        offsets[tid] = cur
        if raw:
            chunks.append(raw)
            cur += len(raw)
    offsets[n_vocab] = cur
    all_bytes = b"".join(chunks)
    tok_types = np.array(tok_types_list, dtype=np.uint8)

    if explicit_eos:
        eos_ids = sorted(set(explicit_eos))
    else:
        eos_ids = sorted(
            vocab_map[k] for k in ("<|im_end|>", "<|endoftext|>", "<eos>", "</s>", "<|eot_id|>")
            if k in vocab_map and 0 <= vocab_map[k] < n_vocab
        )
    if not eos_ids:
        raise ValueError("could not auto-detect EOS token IDs; pass --eos id1,id2")
    return n_vocab, eos_ids, offsets, all_bytes, tok_types


def main() -> int:
    ap = argparse.ArgumentParser(description="Compile .q4lp v4 language policy tables from a .basalt pack.")
    ap.add_argument("--model", required=True, help="Path to .basalt model pack")
    ap.add_argument("--out-dir", required=True, help="Output directory for <profile>.q4lp files")
    ap.add_argument("--profiles", default="ko,ko-cjk,en,ja,ru,zh-Hans,zh-Hant",
                    help="Comma-separated profile names or 'all'")
    ap.add_argument("--ucd-dir", default=str(DEFAULT_UCD_DIR), help="Directory containing UCD 17.0 txt files")
    ap.add_argument("--compiler", default=str(ROOT / "build" / "basalt-q4lp"),
                    help="Path to basalt-q4lp compiler binary")
    ap.add_argument("--eos", default="", help="Optional comma-separated EOS token IDs (auto-detected if omitted)")
    args = ap.parse_args()

    compiler = Path(args.compiler)
    if not compiler.is_file():
        raise FileNotFoundError(f"basalt-q4lp binary not found at {compiler}; build it with: cmake --build build --target basalt-q4lp")

    profiles = list(PROFILES.keys()) if args.profiles.strip() == "all" else [
        p.strip() for p in args.profiles.split(",") if p.strip()
    ]
    for p in profiles:
        if p not in PROFILES:
            raise ValueError(f"unknown profile {p!r}; available: {', '.join(sorted(PROFILES))}")

    explicit_eos = [int(x) for x in args.eos.split(",") if x.strip()] if args.eos else None
    n_vocab, eos_ids, offsets, all_bytes, tok_types = load_pack_vocab(Path(args.model), explicit_eos)
    ucd_db = load_ucd(Path(args.ucd_dir))

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    eos_arr = np.array(eos_ids, dtype=np.uint32)

    with tempfile.TemporaryDirectory() as tmp:
        tmp_in = Path(tmp) / "policy_in.bin"
        for name in profiles:
            cp_class, num_roots = build_cp_class_table(name, ucd_db)
            hdr = struct.pack("<IIII", n_vocab, len(eos_ids), len(all_bytes), num_roots)
            with open(tmp_in, "wb") as f:
                f.write(hdr)
                f.write(cp_class.tobytes())
                f.write(eos_arr.tobytes())
                f.write(offsets.tobytes())
                f.write(all_bytes)
                f.write(tok_types.tobytes())
            out_path = out_dir / f"{name}.q4lp"
            subprocess.run([str(compiler), str(tmp_in), str(out_path)], check=True)

    print(f"Compiled {len(profiles)} .q4lp tables into {out_dir} (vocab={n_vocab}, eos={eos_ids})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
