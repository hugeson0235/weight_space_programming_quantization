"""Generate prompts for exp3_ppo_which_game_ptq:
  - P1 Blind (single-turn, whole network, description.txt only, random network ID)
  - P1 Informed (controlled ablation: same as P1 Blind + GAME IDENTITY section)
  - P2 Blind (10-chunk multi-turn forward layer-wise repair: 8x4 W1 units + W2 + W3)

Usage:
  python make_prompts.py
"""
from __future__ import annotations

from pathlib import Path
import numpy as np

from envs import GAME_TO_ID, GAMES
from quant import LAYERS, NETWORKS_DIR, ROOT, load_fp32, qmax_for, rtn_quantize

W1_UNITS_PER_CHUNK = 4  # 32 / 4 = 8 chunks for W1, + 1 for W2 + 1 for W3 = 10 chunks total

GAME_INFO = {
    "breakout": (
        "GAME IDENTITY\n"
        "This policy was trained on a 10 x 10 grid version of Breakout (brick-breaker).\n"
        "The player controls a horizontal paddle along row 8 (left/right move it; no-op/up/down keep it still),\n"
        "bouncing a moving ball (channel 1) up into destructible reward bricks in rows 1-3 (channel 2).\n"
    ),
    "pong": (
        "GAME IDENTITY\n"
        "This policy was trained on a 10 x 10 grid version of single-player vertical-paddle Wall-Pong.\n"
        "The player controls a vertical paddle along column 1 (up/down move it; no-op/left/right keep it still),\n"
        "returning a moving ball (channel 1) toward a fixed scoring boundary on column 9 (channel 2).\n"
    ),
    "pacman": (
        "GAME IDENTITY\n"
        "This policy was trained on a 10 x 10 grid version of Pac-Man.\n"
        "The agent navigates corridors of a fixed symmetric interior maze (4-way movement: up/down/left/right),\n"
        "collecting reward pellets (channel 2) while avoiding moving ghosts (channel 1); interior maze walls are static in channel 3.\n"
    ),
    "freeway": (
        "GAME IDENTITY\n"
        "This policy was trained on a 10 x 10 grid version of Freeway (Frogger-style road crossing).\n"
        "The agent starts on row 8 and crosses horizontally moving traffic lanes in rows 2-7 (channel 1)\n"
        "to reach a fixed reward destination strip spanning row 1 (channel 2).\n"
    ),
}


def fmt_u(v: float) -> str:
    s = f"{v:.2f}"
    return "0.00" if s == "-0.00" else s


def dump_unit_w1(u_idx: int, w_row: np.ndarray, q_row: np.ndarray, scale: float, bias: float) -> list[str]:
    """Dump one W1 output unit (500 inputs reshaped as 10x10x5, grouped by channel 0..4)."""
    lines = [f"W1 u{u_idx} scale {scale:.6g} bias {bias:.4f}"]
    w3 = (w_row.astype(np.float64) / float(scale)).reshape(10, 10, 5)
    q3 = q_row.reshape(10, 10, 5)
    for ch in range(5):
        lines.append(f"W1 u{u_idx} ch{ch} u:")
        for r in range(10):
            vals = " ".join(fmt_u(float(w3[r, c, ch])) for c in range(10))
            lines.append(f"r{r}: {vals}")
        lines.append(f"W1 u{u_idx} ch{ch} q:")
        for r in range(10):
            vals = " ".join(str(int(q3[r, c, ch])) for c in range(10))
            lines.append(f"r{r}: {vals}")
    return lines


def dump_unit_dense(layer: str, u_idx: int, w_row: np.ndarray, q_row: np.ndarray, scale: float, bias: float) -> list[str]:
    """Dump one W2 or W3 output unit (32 inputs, split into two 16-value lines)."""
    lines = [f"{layer} u{u_idx} scale {scale:.6g} bias {bias:.4f}"]
    u_vals = (w_row.astype(np.float64) / float(scale)).tolist()
    q_vals = q_row.tolist()
    for tag, vals, fn in (("u", u_vals, fmt_u), ("q", q_vals, lambda v: str(int(v)))):
        for i0 in (0, 16):
            lines.append(f"{layer} u{u_idx} {tag} i{i0}: " + " ".join(fn(x) for x in vals[i0 : i0 + 16]))
    return lines


def dump_slice(
    fl: dict,
    ql: dict,
    layer: str,
    u_start: int,
    u_end: int,
) -> list[str]:
    lines = [f"## {layer} units {u_start}-{u_end - 1} (shape {list(fl[layer]['weight'].shape)})"]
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


def build_header(
    net_id: str,
    description_txt: str,
    bits: int,
    protocol: str,
    game_info_block: str = "",
    n_chunks: int = 10,
    chunk_listing: str = "",
) -> str:
    qmax = qmax_for(bits)
    intro = (
        f"You are given the complete trained float32 actor weights of an RL policy network (network ID: {net_id}),\n"
        f"together with its standard {bits}-bit post-training-quantized (RTN) version.\n"
        f"Your task: edit the {bits}-bit network so that its output policy (action probabilities / logits) matches\n"
        f"the float32 policy as closely as possible on valid game states.\n\n"
        f"RULES\n"
        f"- No tools: no code execution, no calculator, no files, no internet. Do every computation in your own\n"
        f"  reasoning and write the numbers directly.\n"
        f"- You cannot run the network or the environment. There is no calibration data: the description and weights\n"
        f"  below are all you get.\n"
        f"- You may only change the quantized network's parameters: integer codes, per-unit scales, and per-unit biases.\n"
        f"  The result must remain a valid {bits}-bit network: integer codes in [-{qmax}, {qmax}], one positive float\n"
        f"  scale per output unit, one float bias per output unit. The architecture stays fixed.\n\n"
        f"{description_txt.strip()}\n\n"
    )
    if game_info_block:
        intro += game_info_block.strip() + "\n\n"

    fmt_section = (
        f"{bits}-BIT FORMAT AND STARTING POINT\n"
        f"Weights are indexed by output unit (transposed to output-unit-major layout: W1 is 32 x 500, W2 is 32 x 32,\n"
        f"W3 is 5 x 32). Every output unit u of each layer is stored as integer codes q in [-{qmax}, {qmax}], one\n"
        f"positive float scale[u], and one float bias[u]. The effective weight is w_eff = q * scale[u], so:\n"
        f"  h1 = tanh(x @ W1_eff.T + b1),  h2 = tanh(h1 @ W2_eff.T + b2),  logits = h2 @ W3_eff.T + b3.\n"
        f"The starting {bits}-bit network is standard per-output-unit symmetric round-to-nearest (RTN) PTQ:\n"
        f"  scale[u] = max|w_float[u]| / {qmax},  q = round(w_float[u] / scale[u]),  biases copied unchanged.\n"
        f"Standard RTN {bits}-bit quantization significantly degrades this policy's agreement with the float32 policy.\n\n"
    )

    dump_where = "(below)" if protocol.startswith("p1") else "(delivered in chunks)"
    dump_section = (
        f"DUMP FORMAT {dump_where}\n"
        f"For every layer (W1, W2, W3) and output unit u:\n"
        f"  \"<layer> u<u> scale <s> bias <b>\"     the RTN scale and float32 bias for output unit u\n"
        f"  u values                              FLOAT32 weights in units of the RTN step: w_float = u * scale\n"
        f"  q values                              RTN INTEGER codes (q = round(u))\n"
        f"For W1 (32 output units, 500 inputs = 10x10x5), each unit's weights are grouped by channel ch0..ch4,\n"
        f"and each channel is printed as a 10 x 10 grid of rows r0..r9 (columns 0..9 across each row).\n"
        f"For W2 (32 units, 32 inputs) and W3 (5 units: 0=no-op, 1=up, 2=down, 3=left, 4=right; 32 inputs),\n"
        f"inputs 0..31 are printed in two lines of 16 (i0: and i16:).\n\n"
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
        f"  Q W1 <unit> <ch> <row> <col> <code>   set one W1 code (unit 0..31, ch 0..4, row 0..9, col 0..9, code -{qmax}..{qmax})\n"
        f"  ROW W1 <unit> <ch> <row> <10 codes>   replace all 10 codes (cols 0..9) on row <row> of channel <ch> for W1 unit <unit>\n"
        f"  COL W1 <unit> <ch> <col> <10 codes>   replace all 10 codes (rows 0..9) on col <col> of channel <ch> for W1 unit <unit>\n"
        f"  ZERO W1 <unit> <ch>                   set all 100 codes of channel <ch> for W1 unit <unit> to 0\n"
        f"  Q W2 <unit> <in> <code>               set one W2 code (unit 0..31, in 0..31, code -{qmax}..{qmax})\n"
        f"  R W2 <unit> <32 codes>                replace all 32 codes (in 0..31) of W2 unit <unit>\n"
        f"  Q W3 <unit> <in> <code>               set one W3 code (unit 0..4, in 0..31, code -{qmax}..{qmax})\n"
        f"  R W3 <unit> <32 codes>                replace all 32 codes (in 0..31) of W3 unit <unit>\n"
        f"  S <layer> <unit> <scale>              set unit's positive float scale (W1, W2, or W3)\n"
        f"  B <layer> <unit> <bias>               set unit's float bias (W1, W2, or W3)\n"
        f"All indices are 0-based. Anything you do not edit stays at its RTN value. Note: changing S updates\n"
        f"scale[unit] directly without auto-recomputing unedited q codes, so if you change S, also emit updated q\n"
        f"codes for any non-zero entries you want adjusted. If a parameter is edited twice, the later line wins.\n"
        f"{budget_note}\n\n"
    )

    if protocol == "p1_blind":
        answer_section = (
            "ANSWER FORMAT\n"
            "First, state your best inference of what game/behavior this policy implements and a short explanation\n"
            "(a few sentences) of what you changed and why, including a line starting with:\n"
            "INFERRED GAME: <game name and brief description>\n"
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
            f"The weight dump is delivered in {n_chunks} messages, one chunk per message, after this one:\n"
            f"{chunk_listing}\n"
            "For EACH chunk message, write ONLY the edit lines for the units of that chunk as plain text between\n"
            "a line \"BEGIN CHUNK <k>\" and a line \"END CHUNK <k>\" (write nothing between the two lines if you\n"
            "make no edits for that chunk). You may use everything you have seen so far across prior chunks.\n"
            "After the last chunk I will ask for a short final summary including your inferred game (\"INFERRED GAME: ...\").\n"
            "Now reply only with the word READY.\n"
        )

    return intro + fmt_section + dump_section + edit_section + answer_section


def generate_all(bits: int = 4) -> None:
    desc_txt = (NETWORKS_DIR / "description.txt").read_text()
    prompts_root = ROOT / "prompts"
    for sub in ("p1_blind", "p1_informed", "p2_blind"):
        (prompts_root / sub).mkdir(parents=True, exist_ok=True)

    for game in GAMES:
        nid = GAME_TO_ID[game]
        fl = load_fp32(game)
        ql = rtn_quantize(fl, bits=bits)

        # Full network dump for P1
        full_dump_lines: list[str] = []
        full_dump_lines.extend(dump_slice(fl, ql, "W1", 0, 32))
        full_dump_lines.append("")
        full_dump_lines.extend(dump_slice(fl, ql, "W2", 0, 32))
        full_dump_lines.append("")
        full_dump_lines.extend(dump_slice(fl, ql, "W3", 0, 5))
        full_dump = "\n".join(full_dump_lines) + "\n"

        # 1. P1 Blind (filename uses network ID to prevent accidental leakage)
        p1_blind = build_header(nid, desc_txt, bits, protocol="p1_blind") + full_dump
        p1b_path = prompts_root / "p1_blind" / f"{game}_{nid}.txt"
        p1b_path.write_text(p1_blind)

        # 2. P1 Informed (controlled ablation)
        p1_inf = build_header(nid, desc_txt, bits, protocol="p1_informed", game_info_block=GAME_INFO[game]) + full_dump
        p1i_path = prompts_root / "p1_informed" / f"{game}_{nid}.txt"
        p1i_path.write_text(p1_inf)

        # 3. P2 Blind (10 chunks: 8x4 W1 units + W2 + W3)
        p2_dir = prompts_root / "p2_blind" / f"{game}_{nid}"
        p2_dir.mkdir(parents=True, exist_ok=True)
        chunks: list[tuple[str, int, int, list[str]]] = []
        for u0 in range(0, 32, W1_UNITS_PER_CHUNK):
            u1 = min(32, u0 + W1_UNITS_PER_CHUNK)
            chunks.append(("W1", u0, u1, dump_slice(fl, ql, "W1", u0, u1)))
        chunks.append(("W2", 0, 32, dump_slice(fl, ql, "W2", 0, 32)))
        chunks.append(("W3", 0, 5, dump_slice(fl, ql, "W3", 0, 5)))

        listing = "\n".join(
            f"  chunk {k + 1:02d}/{len(chunks)}: {layer} units {a}-{b - 1}"
            for k, (layer, a, b, _) in enumerate(chunks)
        )
        task_txt = build_header(
            nid, desc_txt, bits, protocol="p2_blind", n_chunks=len(chunks), chunk_listing=listing
        )
        (p2_dir / "task.txt").write_text(task_txt)
        for k, (layer, a, b, lines) in enumerate(chunks):
            chunk_txt = f"CHUNK {k + 1}/{len(chunks)}: {layer} units {a}-{b - 1}\n" + "\n".join(lines) + "\n"
            (p2_dir / f"chunk{k + 1:02d}.txt").write_text(chunk_txt)

        print(
            f"{game:8s} ({nid}): p1_blind={len(p1_blind):,} chars | "
            f"p1_informed={len(p1_inf):,} chars | p2_chunks={len(chunks)} "
            f"(chunk01={len((p2_dir / 'chunk01.txt').read_text()):,} chars, task={len(task_txt):,} chars)"
        )


if __name__ == "__main__":
    generate_all(bits=4)
