# c2dv bitstream format (v0.1)

c2dv is a low-latency 2D video codec for cloud gaming. This document describes
the wire format produced by the v0.1 encoder. All multi-byte integers are
**little-endian**. Floats are IEEE-754 binary32 in little-endian byte order.

> Numeric note: the transforms are floating-point and **not** guaranteed
> bit-identical across platforms or builds. Encoder and decoder share one
> reconstruction path so the inter-prediction loop stays in sync within a single
> build. Cross-platform bit-exactness is an explicit non-goal.

## Coded frame

A coded frame is: **fixed header → tile directory → concatenated tile bodies.**

### Frame header (40 bytes)

| Offset | Size | Field |
|-------:|-----:|-------|
| 0  | 4 | magic `"C2DF"` |
| 4  | 1 | version major |
| 5  | 1 | version minor |
| 6  | 1 | profile (0 baseline, 1 main, 2 high) |
| 7  | 1 | frame flags (low byte of encode flags) |
| 8  | 4 | width (px) |
| 12 | 4 | height (px) |
| 16 | 1 | bit depth (8/10/12) |
| 17 | 1 | channel count |
| 18 | 1 | frame type (0 IDR, 1 inter) |
| 19 | 1 | GDR band index (forced-INTRA tile column this frame) |
| 20 | 4 | frame id |
| 24 | 4 | base quantizer step (f32) |
| 28 | 2 | global motion dx (i16) |
| 30 | 2 | global motion dy (i16) |
| 32 | 4 | tiles_x |
| 36 | 4 | tiles_y |

### Tile directory (`tiles_x*tiles_y` entries, 18 bytes each)

Tiles are row-major. Each entry:

| Size | Field |
|-----:|-------|
| 1 | mode (0 SKIP, 1 INTRA, 2 DELTA, 3 INTER, 4 RAW) |
| 1 | reference id |
| 1 | LOD-layer count in this body |
| 1 | chroma format (0 4:2:0, 1 4:4:4) |
| 2 | motion vector dx (i16) |
| 2 | motion vector dy (i16) |
| 4 | body offset (absolute, from start of frame) |
| 4 | body length |
| 2 | reserved (0) |

Each tile is an **independently decodable unit**: its body offset/length make it
relocatable and packetizable, and its coding never depends on another tile in
the same frame (only on the reference frame). This is what enables tile-parallel
decode, MTU packetization, and per-tile loss recovery.

### Tile body

Concatenated per-channel coded bodies (channel count from the header). Per
channel, by mode:

- **SKIP** — empty (reconstruct = motion-compensated reference, zero MV).
- **INTRA** — `LOD-layer count` coefficient layers, **coarse → fine**:
  - layer 0: LL subband → LOD 5 (4×4)
  - layer 1: level-5 detail (HL,LH,HH) → LOD 4 (8×8)
  - … layer 5: level-1 detail → LOD 0 (128×128, full res)

  A decoder that wants LOD *k* decodes layers `0..(N_LODS-1-k)` and **skips** the
  rest (each layer is self-framed, so skipping keeps the next channel aligned).
  Coefficients past the decoded layers are zero-filled — a clean
  lower-resolution reconstruction.
- **DELTA / INTER** — a single coefficient layer: the 8×8 integer-DCT of the
  residual (`tile − reference`, zero-MV for DELTA, MV-shifted for INTER).
- **RAW** — a single coefficient layer of transform-skipped (directly quantized)
  pixels or residual; for sharp UI/text where the wavelet would ring.

### Coefficient layer

Quantized coefficients are mapped to a 65-symbol alphabet (64 direct zigzag
values + 1 escape; overflow stored as LEB128 in a side stream) and entropy-coded
with interleaved rANS. Layer framing:

| Size | Field |
|-----:|-------|
| 1 | nonzero freq-table entry count |
| … | that many `(u8 symbol, u16 freq)` pairs (freqs sum to 4096) |
| 4 | rANS byte length |
| … | rANS bytes (4-way interleaved, 12-bit prob, byte renorm) |
| 4 | escape-stream byte length |
| … | LEB128 escape overflow values |

rANS is **per-layer / per-channel / per-tile independent** — no shared entropy
state across tiles, so decode is embarrassingly parallel (one tile per CPU
thread or GPU workgroup) and a lost tile is isolated.

## Network packet (`"C2DP"`, 21-byte header)

`c2dv_packetize` fragments a coded frame to MTU-sized packets:

| Offset | Size | Field |
|-------:|-----:|-------|
| 0  | 4 | magic `"C2DP"` |
| 4  | 4 | frame id |
| 8  | 2 | sequence (packet index in frame) |
| 10 | 2 | total packets in frame |
| 12 | 1 | flags (bit0 = last/marker, bit1 = header packet) |
| 13 | 4 | payload offset within the coded frame |
| 17 | 4 | payload length |
| 21 | … | payload bytes |

The first packet (seq 0) carries the frame header + tile directory, so a
receiver detects missing fragments from the first packet onward and can request
targeted recovery (NACK/LRR) — re-INTRA of specific lost tiles via
`c2dv_encoder_feedback`, rather than a full keyframe.

## Streaming behavior

- **Gradual decoder refresh (GDR):** with `C2DV_FLAG_GDR`, one tile column is
  forced INTRA each frame, refreshing the whole frame over `tiles_x` frames —
  no keyframe bitrate spike.
- **Capped-VBR rate control:** leaky-bucket budget per frame, lookahead-free,
  feedback-corrected; `c2dv_encoder_set_bitrate` retargets mid-stream for
  congestion control.
- **Long-term reference (LTR):** with `C2DV_FLAG_LTR`, an acked frame is kept as
  a recovery reference.
