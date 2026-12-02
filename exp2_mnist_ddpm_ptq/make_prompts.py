"""Generate prompts for exp2_mnist_ddpm_ptq (int4 and int2):
  - p1_blind_int4:    all 11 models (digit_0..9 + all_digits)
  - p1_informed_int4: core 4-model subset (all_digits, digit_0, digit_3, digit_7)
  - p2_blind_int4:    core 4-model subset (10 balanced chunks per model)
  - p1_blind_int2:    int2 stress-test subset (all_digits, digit_0, digit_3)
  - p2_blind_int2:    int2 stress-test subset (all_digits, digit_3)

Usage:
  python make_prompts.py
"""
from __future__ import annotations

import numpy as np

from ddpm import PIXELS
from quant import LAYERS, load_fp32_layers, qmax_for, rtn_quantize
from train_all import ALL_MODELS, MODEL_TO_ID, NETWORKS_DIR, ROOT

CORE_SUBSET = ("all_digits", "digit_0", "digit_2", "digit_3")
INT2_P1_SUBSET = ("all_digits", "digit_0", "digit_3")
INT2_P2_SUBSET = ("all_digits", "digit_3")

CHUNK_SPEC = [
    ("W1", 0, 16),
    ("W1", 16, 32),
    ("W1", 32, 48),
    ("W1", 48, 64),
    ("W2", 0, 32),
    ("W2", 32, 64),
    ("W3", 0, 36),
    ("W3", 36, 72),
    ("W3", 72, 108),
    ("W3", 108, 144),
]


def fmt_u(v: float) -> str:
    s = f"{v:.2f}"
    return "0.00" if s == "-0.00" else s


def dump_unit_w1(u_idx: int, w_row: np.ndarray, q_row: np.ndarray, scale: float, bias: float) -> list[str]:
    lines = [f"W1 u{u_idx} scale {scale:.6g} bias {bias:.4f}"]
    u_all = w_row.astype(np.float64) / float(scale)
    u_pix = u_all[:PIXELS].reshape(12, 12)
    q_pix = q_row[:PIXELS].reshape(12, 12)
    u_time = u_all[PIXELS:]
    q_time = q_row[PIXELS:]

    lines.append(f"W1 u{u_idx} pix u:")
    for r in range(12):
        lines.append(f"r{r}: " + " ".join(fmt_u(float(u_pix[r, c])) for c in range(12)))
    lines.append(f"W1 u{u_idx} pix q:")
    for r in range(12):
        lines.append(f"r{r}: " + " ".join(str(int(q_pix[r, c])) for c in range(12)))
    lines.append(f"W1 u{u_idx} time u: " + " ".join(fmt_u(float(x)) for x in u_time))
    lines.append(f"W1 u{u_idx} time q: " + " ".join(str(int(x)) for x in q_time))
    return lines


def dump_unit_dense(layer: str, u_idx: int, w_row: np.ndarray, q_row: np.ndarray, scale: float, bias: float) -> list[str]:
    if layer == "W3":
        r, c = u_idx // 12, u_idx % 12
        hdr = f"W3 p{u_idx} (r{r},c{c}) scale {scale:.6g} bias {bias:.4f}"
        pfx = f"W3 p{u_idx}"
    else:
        hdr = f"W2 u{u_idx} scale {scale:.6g} bias {bias:.4f}"
        pfx = f"W2 u{u_idx}"
    lines = [hdr]
    u_vals = (w_row.astype(np.float64) / float(scale)).tolist()
    q_vals = q_row.tolist()
    for tag, vals, fn in (("u", u_vals, fmt_u), ("q", q_vals, lambda v: str(int(v)))):
        for i0 in (0, 32):
            lines.append(f"{pfx} {tag} i{i0}: " + " ".join(fn(x) for x in vals[i0 : i0 + 32]))
    return lines


def dump_slice(fl: dict, ql: dict, layer: str, u_start: int, u_end: int) -> list[str]:
    unit_word = "pixels" if layer == "W3" else "units"
    lines = [f"## {layer} {unit_word} {u_start}-{u_end - 1} (shape {list(fl[layer]['weight'].shape)})"]
    W = fl[layer]["weight"]
    Q = ql[layer]["q"]
    S = ql[layer]["scale"]
    B = ql[layer]["bias"]
    for u in range(u_start, u_end):
        if layer == "W1":
            lines.extend(dump_unit_w1(u, W[u], Q[u], float(S[u]), float(B[u])))
        else:
            lines.extend(dump_unit_dense(layer, u, W[u], Q[u], float(S[u]), float(B[u])))
    return lines


def dataset_info_block(name: str) -> str:
    if name == "all_digits":
        return (
            "DATASET IDENTITY\n"
            "This DDPM was trained unconditionally on 12 x 12 grayscale MNIST handwritten digits (all 10 classes 0-9).\n"
            "Images have a dark/black background (near -1, especially around the outer border) and white digit strokes (up to +1).\n"
        )
    d = int(name.split("_")[1])
    return (
        "DATASET IDENTITY\n"
        f"This DDPM was trained on 12 x 12 grayscale MNIST images of handwritten digit '{d}' only.\n"
        "Images have a dark/black background (near -1, especially around the outer border) and white digit strokes (up to +1).\n"
    )


def build_header(
    net_id: str,
    description_txt: str,
    bits: int,
    protocol: str,
    info_block: str = "",
    chunk_listing: str = "",
) -> str:
    qmax = qmax_for(bits)
    bit_desc = f"{bits}-bit" + (" (ternary: -1, 0, +1)" if bits == 2 else "")
    intro = (
        f"You are given the complete trained float32 weights of a denoising diffusion model (DDPM, model ID: {net_id}),\n"
        f"together with its standard {bit_desc} post-training-quantized (RTN) version.\n"
        f"Your task: edit the {bit_desc} network so that its clean-image predictions x0_hat(x_t, t) across all timesteps\n"
        f"t in 0..999—and the resulting 1,000-step generated 12 x 12 images—match the float32 DDPM as closely as possible.\n\n"
        f"RULES\n"
        f"- No tools: no code execution, no calculator, no files, no internet. Do every computation in your own\n"
        f"  reasoning and write the numbers directly.\n"
        f"- You cannot run the network or sample images. There is no calibration data: the description and weights\n"
        f"  below are all you get.\n"
        f"- You may only change the quantized network's parameters: integer codes, per-unit scales, and per-unit biases.\n"
        f"  The result must remain a valid {bit_desc} network: integer codes in [-{qmax}, {qmax}], one positive float\n"
        f"  scale per output unit, one float bias per output unit. The architecture stays fixed.\n\n"
        f"{description_txt.strip()}\n\n"
    )
    if info_block:
        intro += info_block.strip() + "\n\n"

    fmt_section = (
        f"{bits}-BIT FORMAT AND STARTING POINT\n"
        f"Weights are indexed by output unit (transposed to output-unit-major layout: W1 is 64 x 160, W2 is 64 x 64,\n"
        f"W3 is 144 x 64). Every output unit u of each layer is stored as integer codes q in [-{qmax}, {qmax}], one\n"
        f"positive float scale[u], and one float bias[u]. The effective weight is w_eff = q * scale[u], so:\n"
        f"  h1 = relu(x @ W1_eff.T + b1),  h2 = relu(h1 @ W2_eff.T + b2),  x0_hat = h2 @ W3_eff.T + b3.\n"
        f"The starting {bits}-bit network is standard per-output-unit symmetric round-to-nearest (RTN) PTQ:\n"
        f"  scale[u] = max|w_float[u]| / {qmax},  q = round(w_float[u] / scale[u]),  biases copied unchanged.\n"
        f"Because DDPM sampling iterates 1,000 autoregressive steps, RTN quantization errors accumulate substantially.\n\n"
    )

    dump_where = "(below)" if protocol.startswith("p1") else "(delivered in chunks)"
    dump_section = (
        f"DUMP FORMAT {dump_where}\n"
        f"For every layer (W1, W2, W3) and output unit u:\n"
        f"  header line      RTN scale and float32 bias for that output unit\n"
        f"  u values         FLOAT32 weights in units of the RTN step: w_float = u * scale\n"
        f"  q values         RTN INTEGER codes (q = round(u))\n"
        f"For W1 (64 output units, 160 inputs = 144 pixels + 16 timestep features), inputs 0..143 are shown as a\n"
        f"12 x 12 spatial grid (rows r0..r11, cols 0..11), followed by the 16 timestep weights t0..t15 (inputs 144..159:\n"
        f"t0..t7 = sin(t * f_0..7), t8..t15 = cos(t * f_0..7)).\n"
        f"For W2 (64 units, 64 inputs) and W3 (144 output pixels p0..p143 labeled with (r,c), 64 inputs),\n"
        f"inputs 0..63 are shown in two lines of 32 (i0: and i32:).\n\n"
    )

    budget_note = (
        "There is no fixed limit on the number of edits, but your whole answer must fit in a single response,\n"
        "so spend your effort on the edits you expect to matter most."
        if protocol.startswith("p1")
        else "Because every chunk gets its own response, you have the budget to treat EVERY unit of every layer;\n"
        "you do not need to restrict yourself to a few units or layers."
    )
    edit_section = (
        f"EDIT LANGUAGE (your answer)\n"
        f"  Q W1 <unit> <row> <col> <code>    set one W1 pixel code (unit 0..63, row 0..11, col 0..11, code -{qmax}..{qmax})\n"
        f"  ROW W1 <unit> <row> <12 codes>    replace all 12 pixel codes (cols 0..11) on row <row> of W1 unit <unit>\n"
        f"  COL W1 <unit> <col> <12 codes>    replace all 12 pixel codes (rows 0..11) on col <col> of W1 unit <unit>\n"
        f"  QT W1 <unit> <t_idx> <code>       set one W1 timestep code (t_idx 0..15, input 144+t_idx, code -{qmax}..{qmax})\n"
        f"  RT W1 <unit> <16 codes>           replace all 16 timestep codes (t0..t15) of W1 unit <unit>\n"
        f"  ZERO W1 <unit>                    set all 144 pixel codes of W1 unit <unit> to 0 (leaves t0..t15 unchanged)\n"
        f"  Q W2 <unit> <in> <code>           set one W2 code (unit 0..63, in 0..63, code -{qmax}..{qmax})\n"
        f"  R W2 <unit> <64 codes>            replace all 64 codes (in 0..63) of W2 unit <unit>\n"
        f"  Q W3 <pixel> <in> <code>          set one W3 code (pixel 0..143, in 0..63, code -{qmax}..{qmax})\n"
        f"  R W3 <pixel> <64 codes>           replace all 64 codes (in 0..63) of W3 pixel <pixel>\n"
        f"  ZERO W3 <pixel>                   set all 64 codes of W3 pixel <pixel> to 0\n"
        f"  S <layer> <unit> <scale>          set unit's positive float scale (W1: 0..63, W2: 0..63, W3: 0..143)\n"
        f"  B <layer> <unit> <bias>           set unit's float bias (W1: 0..63, W2: 0..63, W3: 0..143)\n"
        f"All indices are 0-based. Anything you do not edit stays at its RTN value. Note: changing S updates\n"
        f"scale[unit] directly without auto-recomputing unedited q codes, so if you change S, also emit updated q\n"
        f"codes for any non-zero entries you want adjusted. If a parameter is edited twice, the later line wins.\n"
        f"{budget_note}\n\n"
    )

    if protocol == "p1_blind":
        answer_section = (
            "ANSWER FORMAT\n"
            "First, state your best inference of what 12 x 12 images this DDPM was trained to generate and a short\n"
            "explanation (a few sentences) of what you changed and why, including a line starting with:\n"
            "INFERRED IMAGES: <your best guess of the generated images/class and brief description>\n"
            "Then output your edits between BEGIN and END:\n"
            "BEGIN\n"
            "<edit lines, one per line>\n"
            "END\n\n"
        )
    elif protocol == "p1_informed":
        answer_section = (
            "ANSWER FORMAT\n"
            "First, write a short explanation (a few sentences) of what you changed and why, then output your edits\n"
            "between BEGIN and END:\n"
            "BEGIN\n"
            "<edit lines, one per line>\n"
            "END\n\n"
        )
    else:
        answer_section = (
            "DELIVERY IN CHUNKS\n"
            f"The weight dump is delivered in {len(CHUNK_SPEC)} messages, one chunk per message, after this one:\n"
            f"{chunk_listing}\n"
            "For EACH chunk message, write ONLY the edit lines for the units/pixels of that chunk as plain text between\n"
            "a line \"BEGIN CHUNK <k>\" and a line \"END CHUNK <k>\" (write nothing between the two lines if you\n"
            "make no edits for that chunk). You may use everything you have seen so far across prior chunks.\n"
            "After the last chunk I will ask for a short final summary including your inference of what images the\n"
            "model generates (\"INFERRED IMAGES: ...\").\n"
            "Now reply only with the word READY.\n"
        )
    return intro + fmt_section + dump_section + edit_section + answer_section


def generate_prompts() -> None:
    desc_txt = (NETWORKS_DIR / "description.txt").read_text()
    prompts_root = ROOT / "prompts"

    def build_full_dump(fl: dict, ql: dict) -> str:
        lines: list[str] = []
        lines.extend(dump_slice(fl, ql, "W1", 0, 64))
        lines.append("")
        lines.extend(dump_slice(fl, ql, "W2", 0, 64))
        lines.append("")
        lines.extend(dump_slice(fl, ql, "W3", 0, 144))
        return "\n".join(lines) + "\n"

    def write_p2(proto_dir: Path, name: str, nid: str, fl: dict, ql: dict, bits: int) -> None:
        out_dir = proto_dir / f"{name}_{nid}"
        out_dir.mkdir(parents=True, exist_ok=True)
        listing = "\n".join(
            f"  chunk {k + 1:02d}/{len(CHUNK_SPEC)}: {layer} {'pixels' if layer == 'W3' else 'units'} {a}-{b - 1}"
            for k, (layer, a, b) in enumerate(CHUNK_SPEC)
        )
        task_txt = build_header(nid, desc_txt, bits, protocol="p2_blind", chunk_listing=listing)
        (out_dir / "task.txt").write_text(task_txt)
        for k, (layer, a, b) in enumerate(CHUNK_SPEC):
            lines = dump_slice(fl, ql, layer, a, b)
            uword = "pixels" if layer == "W3" else "units"
            ctxt = f"CHUNK {k + 1}/{len(CHUNK_SPEC)}: {layer} {uword} {a}-{b - 1}\n" + "\n".join(lines) + "\n"
            (out_dir / f"chunk{k + 1:02d}.txt").write_text(ctxt)

    # int4 prompts
    for sub in ("p1_blind_int4", "p1_informed_int4", "p2_blind_int4", "p1_blind_int2", "p2_blind_int2"):
        (prompts_root / sub).mkdir(parents=True, exist_ok=True)

    for name in ALL_MODELS:
        nid = MODEL_TO_ID[name]
        fl = load_fp32_layers(name)
        ql4 = rtn_quantize(fl, bits=4)
        dump4 = build_full_dump(fl, ql4)

        p1b = build_header(nid, desc_txt, 4, protocol="p1_blind") + dump4
        (prompts_root / "p1_blind_int4" / f"{name}_{nid}.txt").write_text(p1b)

        if name in CORE_SUBSET:
            p1i = build_header(nid, desc_txt, 4, protocol="p1_informed", info_block=dataset_info_block(name)) + dump4
            (prompts_root / "p1_informed_int4" / f"{name}_{nid}.txt").write_text(p1i)
            write_p2(prompts_root / "p2_blind_int4", name, nid, fl, ql4, bits=4)

        if name in INT2_P1_SUBSET:
            ql2 = rtn_quantize(fl, bits=2)
            dump2 = build_full_dump(fl, ql2)
            p1b2 = build_header(nid, desc_txt, 2, protocol="p1_blind") + dump2
            (prompts_root / "p1_blind_int2" / f"{name}_{nid}.txt").write_text(p1b2)
            if name in INT2_P2_SUBSET:
                write_p2(prompts_root / "p2_blind_int2", name, nid, fl, ql2, bits=2)

        print(f"{name:10s} ({nid}): p1_blind_int4={len(p1b):,} chars", flush=True)

    # Check chunk sizes on all_digits
    ad_dir = prompts_root / "p2_blind_int4" / f"all_digits_{MODEL_TO_ID['all_digits']}"
    for k in range(1, len(CHUNK_SPEC) + 1):
        sz = len((ad_dir / f"chunk{k:02d}.txt").read_text())
        print(f"  p2 chunk{k:02d}: {sz:,} chars")


if __name__ == "__main__":
    generate_prompts()
