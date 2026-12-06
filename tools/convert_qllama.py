#!/usr/bin/env python3
"""Converts Karpathy llama2.c (.bin) or HuggingFace Llama/SmolLM2 (.safetensors)
models into Q4_0 .zym files (ZYM_MODEL_QLLAMA = 4) for ZygAIPod (A1367 iOS 6).
"""
import argparse
import json
import os
import struct
import subprocess
import tempfile
import zlib

ZYM_HEADER_SIZE = 64
ZYM_VERSION = 1
ZYM_MODEL_QLLAMA = 4
QLM_FLAG_TIED = 1 << 0
QLM_FLAG_NEOX = 1 << 1


def gpt2_unicode_to_byte():
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("\xa1"), ord("\xac") + 1))
        + list(range(ord("\xae"), ord("\xff") + 1))
    )
    cs = list(bs)
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


def pad4(b: bytes) -> bytes:
    rem = len(b) & 3
    return b if rem == 0 else (b + b"\x00" * (4 - rem))


def build_qtkn_section(pieces, scores, bos_id, eos_id, tok_type, byte_to_id):
    vocab_size = len(pieces)
    max_len = max((len(p) for p in pieces), default=0)

    offsets = [0]
    pool = bytearray()
    for p in pieces:
        pool.extend(p)
        offsets.append(len(pool))

    sorted_ids = sorted(range(vocab_size), key=lambda i: pieces[i])

    out = bytearray()
    out.extend(struct.pack("<5I", vocab_size, bos_id, eos_id, tok_type, max_len))
    out.extend(struct.pack("<256I", *byte_to_id))
    out.extend(struct.pack(f"<{vocab_size + 1}I", *offsets))
    out.extend(struct.pack(f"<{vocab_size}i", *scores))
    out.extend(struct.pack(f"<{vocab_size}I", *sorted_ids))
    out.extend(pad4(bytes(pool)))
    return bytes(out)


def write_zym(out_path, name, meta_lines, qtkn_bytes, qlm_hdr_bytes, qlm_weights_path):
    meta_bytes = pad4("\n".join(meta_lines).encode("ascii") + b"\n")
    qtkn_padded = pad4(qtkn_bytes)
    weights_size = os.path.getsize(qlm_weights_path)
    qlm_total = len(qlm_hdr_bytes) + weights_size
    assert (qlm_total & 3) == 0

    sections = [
        (b"META", len(meta_bytes)),
        (b"QTKN", len(qtkn_padded)),
        (b"QLM1", qlm_total),
    ]
    n_sec = len(sections)
    sec_table_size = 16 * n_sec
    off = ZYM_HEADER_SIZE + sec_table_size

    sec_table = bytearray()
    for tag, sz in sections:
        sec_table.extend(struct.pack("<4sIII", tag, off, sz, 0))
        off += sz
    total_size = off

    # Compute CRC-32 incrementally over everything after the 64-byte header
    crc = 0
    crc = zlib.crc32(sec_table, crc)
    crc = zlib.crc32(meta_bytes, crc)
    crc = zlib.crc32(qtkn_padded, crc)
    crc = zlib.crc32(qlm_hdr_bytes, crc)
    with open(qlm_weights_path, "rb") as wf:
        while True:
            blk = wf.read(1 << 20)
            if not blk:
                break
            crc = zlib.crc32(blk, crc)
    crc &= 0xFFFFFFFF

    name_b = name.encode("ascii")[:24].ljust(24, b"\x00")
    hdr = struct.pack(
        "<4sHHIIHHI24s16s",
        b"ZYGM",
        ZYM_VERSION,
        ZYM_MODEL_QLLAMA,
        total_size,
        crc,
        n_sec,
        ZYM_HEADER_SIZE,
        0,
        name_b,
        b"\x00" * 16,
    )
    assert len(hdr) == ZYM_HEADER_SIZE

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "wb") as f:
        f.write(hdr)
        f.write(sec_table)
        f.write(meta_bytes)
        f.write(qtkn_padded)
        f.write(qlm_hdr_bytes)
        with open(qlm_weights_path, "rb") as wf:
            while True:
                blk = wf.read(1 << 20)
                if not blk:
                    break
                f.write(blk)
    print(f"Wrote {out_path} ({total_size / (1024 * 1024):.2f} MB, CRC=0x{crc:08x})")


def run_quantizer(quant_bin, commands, out_weights_path):
    proc = subprocess.run(
        [quant_bin, out_weights_path],
        input="\n".join(commands).encode("utf-8"),
        check=True,
    )
    assert proc.returncode == 0


def convert_llama2c(bin_path, tok_path, out_path, name, quant_bin):
    with open(bin_path, "rb") as f:
        dim, hidden_dim, n_layers, n_heads, n_kv_heads, vocab_raw, seq_len = struct.unpack(
            "<7i", f.read(28)
        )
    tied = vocab_raw > 0
    vocab_size = abs(vocab_raw)
    head_dim = dim // n_heads
    kv_dim = n_kv_heads * head_dim

    # Load Karpathy tokenizer.bin
    pieces = []
    scores = []
    byte_to_id = [0xFFFFFFFF] * 256
    with open(tok_path, "rb") as f:
        _max_tok_len = struct.unpack("<i", f.read(4))[0]
        for i in range(vocab_size):
            sc_raw = struct.unpack("<i", f.read(4))[0]
            plen = struct.unpack("<i", f.read(4))[0]
            p = f.read(plen)
            # Decode SentencePiece <0xXX> byte tokens to actual single bytes
            if len(p) == 6 and p.startswith(b"<0x") and p.endswith(b">"):
                try:
                    bval = int(p[3:5], 16)
                    byte_to_id[bval] = i
                    p = bytes([bval])
                except ValueError:
                    pass
            elif len(p) == 1 and byte_to_id[p[0]] == 0xFFFFFFFF:
                byte_to_id[p[0]] = i
            pieces.append(p)
            scores.append(sc_raw)

    qtkn = build_qtkn_section(pieces, scores, bos_id=1, eos_id=2, tok_type=0, byte_to_id=byte_to_id)

    # Calculate byte offsets in stories15M.bin (all FP32)
    off = 28
    def take(n):
        nonlocal off
        o = off
        off += n * 4
        return o

    off_emb = take(vocab_size * dim)
    off_rms_att = take(n_layers * dim)
    off_wq = take(n_layers * dim * dim)
    off_wk = take(n_layers * kv_dim * dim)
    off_wv = take(n_layers * kv_dim * dim)
    off_wo = take(n_layers * dim * dim)
    off_rms_ffn = take(n_layers * dim)
    off_w1 = take(n_layers * hidden_dim * dim)
    off_w2 = take(n_layers * dim * hidden_dim)
    off_w3 = take(n_layers * hidden_dim * dim)
    off_rms_final = take(dim)
    _off_freq_re = take(seq_len * head_dim // 2)
    _off_freq_im = take(seq_len * head_dim // 2)
    off_wcls = None if tied else take(vocab_size * dim)

    cmds = [f"Q4_FP32 {bin_path} {off_emb} {vocab_size * dim}"]
    for l in range(n_layers):
        cmds.append(f"F32_FP32 {bin_path} {off_rms_att + l * dim * 4} {dim}")
        cmds.append(f"Q4_FP32 {bin_path} {off_wq + l * dim * dim * 4} {dim * dim}")
        cmds.append(f"Q4_FP32 {bin_path} {off_wk + l * kv_dim * dim * 4} {kv_dim * dim}")
        cmds.append(f"Q4_FP32 {bin_path} {off_wv + l * kv_dim * dim * 4} {kv_dim * dim}")
        cmds.append(f"Q4_FP32 {bin_path} {off_wo + l * dim * dim * 4} {dim * dim}")
        cmds.append(f"F32_FP32 {bin_path} {off_rms_ffn + l * dim * 4} {dim}")
        cmds.append(f"Q4_FP32 {bin_path} {off_w1 + l * hidden_dim * dim * 4} {hidden_dim * dim}")
        cmds.append(f"Q4_FP32 {bin_path} {off_w3 + l * hidden_dim * dim * 4} {hidden_dim * dim}")
        cmds.append(f"Q4_FP32 {bin_path} {off_w2 + l * dim * hidden_dim * 4} {dim * hidden_dim}")
    cmds.append(f"F32_FP32 {bin_path} {off_rms_final} {dim}")
    if off_wcls is not None:
        cmds.append(f"Q4_FP32 {bin_path} {off_wcls} {vocab_size * dim}")

    flags = QLM_FLAG_TIED if tied else 0
    qlm_hdr = struct.pack(
        "<8Iff6I",
        dim, hidden_dim, n_layers, n_heads, n_kv_heads, vocab_size, seq_len, flags,
        10000.0, 1e-5, 32, 0, 0, 0, 0, 0,
    )
    assert len(qlm_hdr) == 64

    meta = [
        "style=story",
        "default_temp=0.70",
    ]

    with tempfile.NamedTemporaryFile(delete=False) as tf:
        wpath = tf.name
    try:
        run_quantizer(quant_bin, cmds, wpath)
        write_zym(out_path, name, meta, qtkn, qlm_hdr, wpath)
    finally:
        if os.path.exists(wpath):
            os.remove(wpath)


def convert_hf_smollm(src_dir, out_path, name, seq_len, quant_bin):
    with open(os.path.join(src_dir, "config.json"), "r") as f:
        cfg = json.load(f)
    with open(os.path.join(src_dir, "tokenizer.json"), "r") as f:
        tok = json.load(f)

    dim = cfg["hidden_size"]
    hidden_dim = cfg["intermediate_size"]
    n_layers = cfg["num_hidden_layers"]
    n_heads = cfg["num_attention_heads"]
    n_kv_heads = cfg.get("num_key_value_heads", n_heads)
    vocab_size = cfg["vocab_size"]
    tied = bool(cfg.get("tie_word_embeddings", True))
    rope_theta = float(cfg.get("rope_theta", 10000.0))
    rms_eps = float(cfg.get("rms_norm_eps", 1e-5))
    bos_id = int(cfg.get("bos_token_id", 1))
    eos_id = int(cfg.get("eos_token_id", 2))

    u2b = gpt2_unicode_to_byte()
    vocab_map = tok["model"]["vocab"]
    added_map = {a["id"]: a["content"] for a in tok.get("added_tokens", [])}
    merges = tok["model"].get("merges", [])

    # Build raw byte pieces for every vocab ID
    pieces = [b""] * vocab_size
    special_ids = set(added_map.keys())
    for token_str, tid in vocab_map.items():
        if tid < vocab_size:
            if tid in special_ids:
                pieces[tid] = b""  # special tokens emit no visible text
            else:
                pieces[tid] = bytes(u2b[ch] for ch in token_str)
    for tid in special_ids:
        if tid < vocab_size:
            pieces[tid] = b""

    # Direct single-byte token lookup
    byte_to_id = [0xFFFFFFFF] * 256
    for b in range(256):
        # Find the unicode char representing byte b
        for ch, bv in u2b.items():
            if bv == b and ch in vocab_map:
                byte_to_id[b] = vocab_map[ch]
                break

    # Assign merge rank score (-rank - 1, higher = earlier merge) to each merged token
    scores = [-2147483648] * vocab_size
    for rank, m in enumerate(merges):
        if isinstance(m, list):
            merged_str = m[0] + m[1]
        else:
            p0, p1 = m.split(" ", 1)
            merged_str = p0 + p1
        tid = vocab_map.get(merged_str)
        if tid is not None and tid < vocab_size and scores[tid] == -2147483648:
            scores[tid] = -(rank + 1)

    qtkn = build_qtkn_section(pieces, scores, bos_id=bos_id, eos_id=eos_id, tok_type=1, byte_to_id=byte_to_id)

    st_path = os.path.join(src_dir, "model.safetensors")
    with open(st_path, "rb") as f:
        hlen = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hlen))
    data_base = 8 + hlen

    def tcmd(prefix, key):
        info = hdr[key]
        dtype = info["dtype"]
        off0, off1 = info["data_offsets"]
        n_el = 1
        for d in info["shape"]:
            n_el *= d
        sfx = "BF16" if dtype == "BF16" else "FP32"
        return f"{prefix}_{sfx} {st_path} {data_base + off0} {n_el}"

    cmds = [tcmd("Q4", "model.embed_tokens.weight")]
    for l in range(n_layers):
        p = f"model.layers.{l}"
        cmds.append(tcmd("F32", f"{p}.input_layernorm.weight"))
        cmds.append(tcmd("Q4", f"{p}.self_attn.q_proj.weight"))
        cmds.append(tcmd("Q4", f"{p}.self_attn.k_proj.weight"))
        cmds.append(tcmd("Q4", f"{p}.self_attn.v_proj.weight"))
        cmds.append(tcmd("Q4", f"{p}.self_attn.o_proj.weight"))
        cmds.append(tcmd("F32", f"{p}.post_attention_layernorm.weight"))
        cmds.append(tcmd("Q4", f"{p}.mlp.gate_proj.weight"))
        cmds.append(tcmd("Q4", f"{p}.mlp.up_proj.weight"))
        cmds.append(tcmd("Q4", f"{p}.mlp.down_proj.weight"))
    cmds.append(tcmd("F32", "model.norm.weight"))
    if not tied and "lm_head.weight" in hdr:
        cmds.append(tcmd("Q4", "lm_head.weight"))

    flags = QLM_FLAG_NEOX | (QLM_FLAG_TIED if tied else 0)
    qlm_hdr = struct.pack(
        "<8Iff6I",
        dim, hidden_dim, n_layers, n_heads, n_kv_heads, vocab_size, seq_len, flags,
        rope_theta, rms_eps, 32, 0, 0, 0, 0, 0,
    )
    assert len(qlm_hdr) == 64

    meta = [
        "style=chatml",
        "default_temp=0.60",
        "system_prompt=You are ZygAIPod, a concise helpful AI assistant running offline on an iPod touch.",
    ]

    with tempfile.NamedTemporaryFile(delete=False) as tf:
        wpath = tf.name
    try:
        run_quantizer(quant_bin, cmds, wpath)
        write_zym(out_path, name, meta, qtkn, qlm_hdr, wpath)
    finally:
        if os.path.exists(wpath):
            os.remove(wpath)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quant-bin", default="build/host/quantize_q4")
    sub = ap.add_subparsers(dest="kind", required=True)

    p1 = sub.add_parser("llama2c")
    p1.add_argument("--bin", required=True)
    p1.add_argument("--tok", required=True)
    p1.add_argument("--out", required=True)
    p1.add_argument("--name", required=True)

    p2 = sub.add_parser("smollm")
    p2.add_argument("--dir", required=True)
    p2.add_argument("--out", required=True)
    p2.add_argument("--name", required=True)
    p2.add_argument("--seq-len", type=int, default=384)

    args = ap.parse_args()
    if args.kind == "llama2c":
        convert_llama2c(args.bin, args.tok, args.out, args.name, args.quant_bin)
    else:
        convert_hf_smollm(args.dir, args.out, args.name, args.seq_len, args.quant_bin)


if __name__ == "__main__":
    main()
