"""Exp N2 (DGX plan Step 3, H3) — degraded-input preparation + loss/WER harness. Program B3a.

Subcommands
    prepare    --stages raw,manifest,masks,inputs [--seed S] [--workers N]
    run        --model {stub,w1,w2} --seed S [--limit N] [--retry-errors]
    summarize  --model M --seed S [--out CSV]
    utmos_check [--wav FILE] [--out FILE]        (frozen Step 5)
    opus_probe  [--out FILE]                     (libopus/DRED capability probe)

Frozen definitions implemented here (verbatim sources in brackets):
  * Tick = 80 ms (1280 samples @ 16 kHz). [P_B3a_n2_prepare.md Step 3]
  * Masks per clip: `ge_P{P}_L{L}_seed{S}`, P in {0,2,5,10,15} %, L in {2,5,8} ticks,
    seed 1 for the first pass; Gilbert-Elliott with zero loss in the good state,
    100 % in the bad state, parameters chosen so the stationary bad-state average is
    P and the mean bad run length is L (r = 1/L, p = (P/100)*r/(1-P/100)); drawn with
    Python `random.Random(seed)` in a fixed order (P ascending, L ascending, fresh
    Random(seed) per mask, one uniform draw per tick for the transition after the
    current bit is emitted). Plus `w0_<label>` for every W0 client CSV in
    `experiments/traces/w0/` (label = file stem minus the `w0_` prefix), bit list =
    the CSV `lost` column tiled from the start to the clip length. Masks are JSON
    bit lists at <root>/masks/<clip>/<mask>.json. [Step 3]
  * Recovery modes: clean; arq_stall (RTT in {80,150} ms; lost tick retransmitted
    after one RTT while the playout clock waits; a burst of k lost ticks stalls
    k*80 ms + RTT then the stream resumes intact; if the burst's required stall
    exceeds 250 ms only floor((250-RTT)/80) ticks of the burst are retransmitted and
    the remaining lost ticks are dropped and filled with silence, no PLC; per case
    sidecar JSON with stall_ms_per_min and deadline_miss_pct where every shifted or
    retransmitted tick counts as a deadline miss); opus_plc (Opus 16 kbps, 20 ms
    frames, 4 per tick; lost ticks are not decoded and libopus conceals them, deep
    PLC off); opus_dred (libopus >= 1.5 DRED; encoder DRED duration = largest the
    build supports up to 20 ms = 2 x 10-ms frames; lost ticks recovered by the DRED
    decoder); erasure_mask (lost ticks -> digital silence, clock never stalls);
    fallback fec_prev (every tick carries a copy of the previous tick; a lost tick is
    rendered as the previous tick's audio, tick 0 -> silence) only if opus_dred is
    unavailable. [Step 3]
  * Deep-PLC off/on implementation fact: libopus v1.5.2 (dsow-base:2026-12-16, A1)
    has no OPUS_SET_DEEP_PLC ctl; the decoder gates deep PLC on complexity
    (`st->DecControl.enable_deep_plc = st->complexity >= 5;` in src/opus_decoder.c of
    the vendored source). So opus_plc runs the decoder at complexity 4 (deep PLC off,
    standard LPC PLC) and opus_dred at complexity 9 (default; deep PLC + DRED FEC on)
    with the encoder at OPUS_SET_DRED_DURATION = min(largest accepted, 2) 10-ms
    frames [header line: "maximum number of 10-ms redundant frames", requests 4050/
    4051; verified in-container 2026-12-16].
  * Clip manifest: first 100 Full-Duplex-Bench v1.5 overlapping-speech samples and
    first 200 Big Bench Audio clips, 16 kHz mono WAV, capped at 15 s from the start.
    Dataset order (recorded in manifest.json): FDB v1.5 = the four official subsets
    in the official dataset README table order (user_interruption,
    user_backchannel, talking_to_other, background_speech), sample dirs sorted by
    natural id inside each subset, first 100 overall; BBA = `metadata.jsonl` line
    order (id ascending), first 200. [Step 2, plan lines 38-51]
  * R1 decision rule applied: the FDB official behavior metric calls the OpenAI API
    (eval_behavior.py, gpt-4o-2024-08-06) -> dropped, recorded NOT-MEASURABLE; WER is
    computed only where a reference transcript exists (FDB v1.5 metadata.json
    `current_turn_text`; BBA ships none); no external judge anywhere in this harness.
    [Step 1]

Model runners follow B1's proven canonical paths exactly:
  * W2: experiments/harnesses/w2_smoke.py (Qwen3-Omni-30B-A3B-Instruct, thinker-only,
    model card audio->text; transcription prompt frozen verbatim: "Transcribe the
    audio verbatim."; spoken-QA second call with an answer-the-audio-question prompt
    — BBA ships no question text, disclosed in the B3a report).
  * W1: experiments/harnesses/w1_smoke.py (moshiko-pytorch-bf16 streaming via mimi +
    LMGen, the repo's run_inference.py path); reply audio kept as <cond>.reply.wav
    next to the case JSON; readouts utmos (if utmos_check made it available, else
    null + utmos_available=false) and nonsilent_ratio.

Case JSONs: <cases>/<model>/<clip>/<cond>.json with runtime_s, peak_mem_gb,
readouts, error. `run` skips any case whose result JSON exists (use
--retry-errors to rerun JSONs whose completed=false). Stub runner returns fixed
values with no model. B3b runs seeds 2/3 by calling
`prepare --stages masks,inputs --seed S` before `run --seed S`.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import math
import os
import random
import re
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

os.environ.setdefault("SHELL", "/bin/bash")

# --------------------------------------------------------------------------------------
# Frozen constants
# --------------------------------------------------------------------------------------

TICK_MS = 80.0
SR = 16000
TICK_SAMPLES = int(SR * TICK_MS / 1000)  # 1280
OPUS_FRAME_MS = 20
OPUS_FRAME_SAMPLES = SR * OPUS_FRAME_MS // 1000  # 320
FRAMES_PER_TICK = 4
CLIP_CAP_S = 15.0
GE_P = [0, 2, 5, 10, 15]
GE_L = [2, 5, 8]
SEED_FIRST_PASS = 1
ARQ_RTTS_MS = [80, 150]
ARQ_STALL_CAP_MS = 250.0
BBA_COUNT = 200
FDB_COUNT = 100
BBA_REPO = "ArtificialAnalysis/big_bench_audio"  # official, MIT, ungated
FDB_MIRROR_REPO = "Ssshangfu/Full-Duplex-Bench-Data"  # mirror of the official Google Drive folder (drive.google.com unreachable from box and Mac; layout verified against the official dataset README)
FDB_SUBSET_ORDER = ["user_interruption", "user_backchannel", "talking_to_other", "background_speech"]
FDB_OFFICIAL_DRIVE = "https://drive.google.com/drive/folders/1DtoxMVO9_Y_nDs2peZtx3pw-U2qYgpd3"
TRANSCRIBE_PROMPT = "Transcribe the audio verbatim."  # frozen verbatim
QA_PROMPT = "Answer the question that is asked in this audio."  # implementation choice (BBA ships no question text; recorded in the B3a report)
W2_MODEL_PATH = "Qwen/Qwen3-Omni-30B-A3B-Instruct"
W2_MAX_NEW_TOKENS = 256
W1_REPO = "kyutai/moshiko-pytorch-bf16"
UTMOS_HUB_FROZEN = ("sarulab-speech/utmos22_strong", "utmos22_strong")  # frozen literal (repo does not exist upstream; error recorded)
UTMOS_HUB_DOCS = ("tarepan/SpeechMOS:v1.2.0", "utmos22_strong")  # the documented torch.hub distribution of utmos22-strong (its README: predictor(wave, sr), 16 kHz (Batch, Time))
UTMOS_HF_OFFLINE = ("Blinorot/UTMOS-PyTorch", "utmos_scripted.pt")  # fairseq-free TorchScript from the model card; scores match the original per its card

DRED_DURATION_MAX_FRAMES_10MS = 2  # frozen cap: "largest the build supports up to 20 ms"

# libopus request constants (from /usr/local/include/opus/opus_defines.h, libopus v1.5.2 in dsow-base:2026-12-16)
OPUS_SET_BITRATE_REQUEST = 4002
OPUS_SET_COMPLEXITY_REQUEST = 4010
OPUS_APPLICATION_AUDIO = 2049
OPUS_SET_DRED_DURATION_REQUEST = 4050  # verified in-container
OPUS_GET_DRED_DURATION_REQUEST = 4051  # verified in-container

ROOT = Path(os.environ.get("N2_ROOT", str(Path.home() / "dsow_data" / "n2")))
CASES = Path(os.environ.get("N2_CASES", str(Path.home() / "dsow_data" / "results" / "N2" / "cases")))
RESULTS_N2 = Path(os.environ.get("N2_RESULTS", str(Path.home() / "dsow_data" / "results" / "N2")))
W0_DIR = Path(os.environ.get("N2_W0", str(ROOT / "w0_traces")))
RAW = ROOT / "raw"
CLIPS = ROOT / "clips"
MASKS = ROOT / "masks"
INPUTS = ROOT / "inputs"
MANIFEST_PATH = ROOT / "manifest.json"
INPUTS_META = ROOT / "inputs_meta.json"
UTMOS_CHECK = Path(os.environ.get("N2_UTMOS", str(RESULTS_N2 / "utmos_check.txt")))

FROZEN_SUMMARY_COLUMNS = [
    "model", "seed", "clip_id", "dataset", "subset", "cond", "mode", "mask", "rtt_ms",
    "wer", "ans_match_clean", "ans_match_ref", "utmos", "nonsilent_ratio",
    "stall_ms_per_min", "deadline_miss_pct", "runtime_s", "peak_mem_gb", "error",
]


# --------------------------------------------------------------------------------------
# Small shared utilities
# --------------------------------------------------------------------------------------

def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def norm_text(s: str) -> str:
    """Frozen normalization: lowercase, punctuation stripped."""
    s = s.lower()
    s = re.sub(r"[^\w\s]", " ", s, flags=re.UNICODE)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def levenshtein(a: list, b: list) -> int:
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def wer(ref: str | None, hyp: str | None) -> float | None:
    """Normalized Levenshtein WER (lowercase, punctuation stripped), normalized by
    reference word count. None when no reference exists (frozen rule)."""
    if ref is None:
        return None
    r = norm_text(ref).split()
    h = norm_text(hyp or "").split()
    if not r:
        return 0.0 if not h else 1.0
    return levenshtein(r, h) / len(r)


def exact_match(a: str | None, b: str | None) -> float | None:
    if a is None or b is None:
        return None
    return 1.0 if norm_text(a) == norm_text(b) else 0.0


def load_manifest() -> dict:
    if not MANIFEST_PATH.exists():
        raise SystemExit(f"manifest missing at {MANIFEST_PATH} — run `prepare --stages raw,manifest` first")
    return json.loads(MANIFEST_PATH.read_text())


def mask_names(manifest: dict, seed: int) -> list[str]:
    """Frozen mask-name order: GE grid (P asc, L asc) with this seed, then W0 masks."""
    names = [f"ge_P{p}_L{l}_seed{seed}" for p in GE_P for l in GE_L]
    names += [m["name"] for m in manifest["frozen"]["w0_masks"]]
    return names


def conditions(manifest: dict, seed: int) -> list[tuple[str, str, str]]:
    """Frozen fixed condition order: clean; arq_stall (rtt asc outer, mask order);
    opus_plc; opus_dred (or the recorded fallback); erasure_mask."""
    names = mask_names(manifest, seed)
    dred_mode = manifest["frozen"].get("dred_mode", "opus_dred")
    conds: list[tuple[str, str, str]] = [("clean", "none", "none")]
    for rtt in ARQ_RTTS_MS:
        for m in names:
            conds.append(("arq_stall", m, str(rtt)))
    for m in names:
        conds.append(("opus_plc", m, "none"))
    for m in names:
        conds.append((dred_mode, m, "none"))
    for m in names:
        conds.append(("erasure_mask", m, "none"))
    return conds


def cond_str(mode: str, mask: str, rtt: str) -> str:
    return f"{mode}__{mask}__{rtt}"


def write_json_atomically(path: Path, obj: dict) -> None:
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    tmp.write_text(json.dumps(obj, indent=1))
    os.replace(tmp, path)


# --------------------------------------------------------------------------------------
# opus via ctypes (libopus v1.5.2 from dsow-base:2026-12-16; A1 verified resolution)
# --------------------------------------------------------------------------------------

class OpusError(RuntimeError):
    pass


def _load_opus() -> ctypes.CDLL:
    for path in ("libopus.so.0", "/usr/local/lib/libopus.so.0"):
        try:
            return ctypes.CDLL(path)
        except OSError:
            continue
    raise OpusError("libopus.so.0 not loadable (run inside dsow-base container)")


class Opus:
    """Minimal libopus encoder/decoder wrapper for one (clip, cond) render."""

    def __init__(self, dred_frames: int = 0, decoder_complexity: int = 9):
        lib = _load_opus()
        self.lib = lib
        lib.opus_encoder_create.restype = ctypes.c_void_p
        lib.opus_encoder_create.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_int)]
        lib.opus_decoder_create.restype = ctypes.c_void_p
        lib.opus_decoder_create.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_int)]
        lib.opus_encoder_ctl.restype = ctypes.c_int
        lib.opus_encoder_ctl.argtypes = None  # variadic
        lib.opus_decoder_ctl.restype = ctypes.c_int
        lib.opus_decoder_ctl.argtypes = None  # variadic
        lib.opus_encode.restype = ctypes.c_int
        lib.opus_encode.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int16), ctypes.c_int,
                                    ctypes.POINTER(ctypes.c_ubyte), ctypes.c_int]
        lib.opus_decode.restype = ctypes.c_int
        lib.opus_decode.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_ubyte), ctypes.c_int,
                                    ctypes.POINTER(ctypes.c_int16), ctypes.c_int, ctypes.c_int]
        lib.opus_get_version_string.restype = ctypes.c_char_p
        err = ctypes.c_int()
        self.version = lib.opus_get_version_string().decode()
        self.enc = lib.opus_encoder_create(SR, 1, OPUS_APPLICATION_AUDIO, ctypes.byref(err))
        if not self.enc or err.value != 0:
            raise OpusError(f"opus_encoder_create failed err={err.value}")
        self.dec = lib.opus_decoder_create(SR, 1, ctypes.byref(err))
        if not self.dec or err.value != 0:
            raise OpusError(f"opus_decoder_create failed err={err.value}")
        self.ectl(OPUS_SET_BITRATE_REQUEST, 16000)
        self.dectl(OPUS_SET_COMPLEXITY_REQUEST, decoder_complexity)  # >=5: deep PLC on; <5: off
        self.dred_frames = 0
        if dred_frames > 0:
            self.ectl(OPUS_SET_DRED_DURATION_REQUEST, dred_frames)
            got = ctypes.c_int()
            self.ectl_ptr(OPUS_GET_DRED_DURATION_REQUEST, ctypes.byref(got))
            self.dred_frames = got.value

    def ectl(self, request: int, value: int) -> int:
        rc = self.lib.opus_encoder_ctl(self.enc, ctypes.c_int(request), ctypes.c_int(value))
        if rc < 0:
            raise OpusError(f"encoder ctl request={request} failed rc={rc}")
        return rc

    def ectl_ptr(self, request: int, ptr) -> int:
        rc = self.lib.opus_encoder_ctl(self.enc, ctypes.c_int(request), ptr)
        if rc < 0:
            raise OpusError(f"encoder ctl request={request} failed rc={rc}")
        return rc

    def dectl(self, request: int, value: int) -> int:
        rc = self.lib.opus_decoder_ctl(self.dec, ctypes.c_int(request), ctypes.c_int(value))
        if rc < 0:
            raise OpusError(f"decoder ctl request={request} failed rc={rc}")
        return rc

    def encode(self, pcm_i16: "np.ndarray") -> list[bytes]:
        """pcm_i16: 1-D int16, length multiple of 320 -> one 20-ms packet per frame."""
        if len(pcm_i16) % OPUS_FRAME_SAMPLES != 0:
            raise OpusError(f"pcm length {len(pcm_i16)} not a multiple of {OPUS_FRAME_SAMPLES}")
        buf = (ctypes.c_ubyte * 4000)()
        out = []
        for off in range(0, len(pcm_i16), OPUS_FRAME_SAMPLES):
            frame = pcm_i16[off:off + OPUS_FRAME_SAMPLES]  # contiguous view
            ptr = frame.ctypes.data_as(ctypes.POINTER(ctypes.c_int16))
            nbytes = self.lib.opus_encode(self.enc, ptr, OPUS_FRAME_SAMPLES, buf, 4000)
            if nbytes < 0:
                raise OpusError(f"opus_encode failed rc={nbytes} at frame {off // OPUS_FRAME_SAMPLES}")
            out.append(bytes(bytearray(buf[:nbytes])))
        return out

    def decode_packet(self, packet: bytes | None) -> "np.ndarray":
        out = (ctypes.c_int16 * OPUS_FRAME_SAMPLES)()
        if packet is None:
            rc = self.lib.opus_decode(self.dec, None, 0, out, OPUS_FRAME_SAMPLES, 0)  # libopus PLC (uses DRED/deep PLC per decoder state)
        else:
            buf = (ctypes.c_ubyte * len(packet)).from_buffer_copy(packet)
            rc = self.lib.opus_decode(self.dec, buf, len(packet), out, OPUS_FRAME_SAMPLES, 0)
        if rc != OPUS_FRAME_SAMPLES:
            raise OpusError(f"opus_decode returned {rc}")
        return np.frombuffer(out, dtype=np.int16).copy()

    def close(self) -> None:
        if getattr(self, "enc", None):
            self.lib.opus_encoder_destroy(self.enc)
            self.enc = None
        if getattr(self, "dec", None):
            self.lib.opus_decoder_destroy(self.dec)
            self.dec = None


def dred_frames_supported() -> int:
    """Largest DRED duration (10-ms frames) this build accepts, probed by setting
    increasing values and reading back; frozen usage caps at 20 ms = 2 frames."""
    probe = Opus(dred_frames=0)
    try:
        best = 0
        for v in (1, 2, 3, 4, 6, 8, 10, 12):
            try:
                probe.ectl(OPUS_SET_DRED_DURATION_REQUEST, v)
                got = ctypes.c_int()
                probe.ectl_ptr(OPUS_GET_DRED_DURATION_REQUEST, ctypes.byref(got))
                if got.value == v:
                    best = v
                else:
                    break
            except OpusError:
                break
        return best
    finally:
        probe.close()


# --------------------------------------------------------------------------------------
# Mask generation (frozen)
# --------------------------------------------------------------------------------------

def ge_mask(n_ticks: int, p_pct: int, length: int, seed: int) -> list[int]:
    """Gilbert-Elliott: good state = 0% loss, bad state = 100% loss. Stationary bad
    fraction = p/(p+r) = P/100; mean bad run = 1/r = L."""
    rng = random.Random(seed)
    r = 1.0 / length
    p = 0.0 if p_pct == 0 else (p_pct / 100.0) * r / (1.0 - p_pct / 100.0)
    bad = False
    bits = []
    for _ in range(n_ticks):
        bits.append(1 if bad else 0)
        if bad:
            if rng.random() < r:
                bad = False
        else:
            if rng.random() < p:
                bad = True
    return bits


def w0_mask(n_ticks: int, csv_path: Path) -> list[int]:
    """`lost` column of the W0 client CSV, tiled from the start to n_ticks."""
    import csv

    col = []
    with csv_path.open() as f:
        for row in csv.DictReader(f):
            col.append(int(row["lost"]))
    if not col:
        raise SystemExit(f"empty W0 trace {csv_path}")
    return [col[i % len(col)] for i in range(n_ticks)]


def stage_masks(manifest: dict, seed: int) -> int:
    names = mask_names(manifest, seed)
    w0_by_name = {m["name"]: Path(m["client_csv"]) for m in manifest["frozen"]["w0_masks"]}
    count = 0
    for clip in manifest["clips"]:
        n = clip["n_ticks"]
        outdir = MASKS / clip["clip_id"]
        outdir.mkdir(parents=True, exist_ok=True)
        for name in names:
            path = outdir / f"{name}.json"
            if path.exists():
                count += 1
                continue
            if name.startswith("w0_"):
                bits = w0_mask(n, w0_by_name[name])
            else:
                m = re.fullmatch(r"ge_P(\d+)_L(\d+)_seed(\d+)", name)
                bits = ge_mask(n, int(m.group(1)), int(m.group(2)), int(m.group(3)))
            path.write_text(json.dumps(bits))  # JSON bit list
            count += 1
    log(f"masks: {count} mask files across {len(manifest['clips'])} clips (seed {seed})")
    return count


# --------------------------------------------------------------------------------------
# Degraded-input rendering (frozen modes)
# --------------------------------------------------------------------------------------

def pad_to_ticks(pcm: "np.ndarray", n_ticks: int) -> "np.ndarray":
    need = n_ticks * TICK_SAMPLES
    if len(pcm) < need:
        pcm = np.concatenate([pcm, np.zeros(need - len(pcm), dtype=pcm.dtype)])
    elif len(pcm) > need:
        pcm = pcm[:need]
    return pcm


def render_arq(pcm: "np.ndarray", mask: list[int], rtt_ms: float):
    """Exact two-pass: pre-compute every burst's stall, allocate the output to the
    sample, then fill (playout timeline = nominal ticks + inserted stall gaps)."""
    n = len(mask)
    bursts = []  # (start_i, k, j_max, stall_ms)
    i = 0
    while i < n:
        if mask[i] == 0:
            i += 1
            continue
        j = i
        while j < n and mask[j] == 1:
            j += 1
        k = j - i
        j_max = min(k, int(max(0.0, ARQ_STALL_CAP_MS - rtt_ms) // TICK_MS))  # ticks retransmittable within the 250 ms cap
        stall_ms = j_max * TICK_MS + rtt_ms
        bursts.append((i, k, j_max, stall_ms))
        i = j
    total_stall_samples = int(round(sum(ms / 1000.0 * SR for _, _, _, ms in bursts)))
    out = np.zeros(n * TICK_SAMPLES + total_stall_samples, dtype=pcm.dtype)
    pos = 0
    retrans = 0
    dropped = 0
    first_stall = None
    # fill: walk nominal ticks; on a burst start insert its gap, then jump over the burst's ticks
    burst_by_start = {b[0]: b for b in bursts}
    tick = 0
    while tick < n:
        b = burst_by_start.get(tick)
        if b is None:
            out[pos:pos + TICK_SAMPLES] = pcm[tick * TICK_SAMPLES:(tick + 1) * TICK_SAMPLES]
            pos += TICK_SAMPLES
            tick += 1
            continue
        start_i, k, j_max, stall_ms = b
        gap = int(round(stall_ms / 1000.0 * SR))
        pos += gap  # the playout clock waits: silence gap (buffer pre-zeroed)
        retrans += j_max
        dropped += k - j_max
        if first_stall is None:
            first_stall = start_i
        out[pos:pos + j_max * TICK_SAMPLES] = pcm[start_i * TICK_SAMPLES:(start_i + j_max) * TICK_SAMPLES]  # retransmitted
        pos += j_max * TICK_SAMPLES
        pos += (k - j_max) * TICK_SAMPLES  # dropped ticks: silence, no PLC
        tick += k
    stall_ms_total = sum(ms for _, _, _, ms in bursts)
    dur_min = (n * TICK_MS) / 60000.0
    missed = (n - first_stall) if first_stall is not None else 0  # every shifted or retransmitted tick counts
    stats = {
        "stall_ms_per_min": round(stall_ms_total / dur_min, 3),
        "deadline_miss_pct": round(100.0 * missed / n, 4),
        "stall_ms_total_ms": round(stall_ms_total, 3),
        "bursts": len(bursts),
        "retransmitted_ticks": retrans,
        "dropped_ticks": dropped,
        "deadline_missed_ticks": missed,
        "rtt_ms": rtt_ms,
    }
    return out[:pos], stats


def render_erasure(pcm, mask):
    out = pcm.copy()
    for i, bit in enumerate(mask):
        if bit:
            out[i * TICK_SAMPLES:(i + 1) * TICK_SAMPLES] = 0
    return out, {}


def render_fec_prev(pcm, mask):
    """fec_prev fallback: every tick carries a copy of the previous tick; a lost tick
    is rendered as the previous tick's audio (tick 0 -> silence). No clock stall."""
    out = pcm.copy()
    for i, bit in enumerate(mask):
        if bit:
            if i > 0:
                out[i * TICK_SAMPLES:(i + 1) * TICK_SAMPLES] = pcm[(i - 1) * TICK_SAMPLES:i * TICK_SAMPLES]
            else:
                out[i * TICK_SAMPLES:(i + 1) * TICK_SAMPLES] = 0
    return out, {}


def render_opus(pcm, mask, dred: bool, dred_frames: int):
    """Opus 16 kbps, 20 ms frames, 4 per tick. opus_plc: no DRED encoded, decoder
    complexity 4 -> deep PLC off (standard LPC PLC). opus_dred: encoder DRED duration
    = dred_frames (10-ms units), decoder complexity 9 -> deep PLC + DRED FEC on."""
    n = len(mask)
    dec_cx = 4 if not dred else 9
    op = Opus(dred_frames=dred_frames if dred else 0, decoder_complexity=dec_cx)
    try:
        packets = op.encode(pcm)  # n*4 frames
        if len(packets) != n * FRAMES_PER_TICK:
            raise OpusError(f"encoded {len(packets)} frames, expected {n * FRAMES_PER_TICK}")
        out = np.zeros(n * TICK_SAMPLES, dtype=np.int16)
        for t in range(n):
            for f in range(FRAMES_PER_TICK):
                idx = t * FRAMES_PER_TICK + f
                dec = op.decode_packet(None) if mask[t] else op.decode_packet(packets[idx])
                out[idx * OPUS_FRAME_SAMPLES:(idx + 1) * OPUS_FRAME_SAMPLES] = dec
        return out, {"opus_version": op.version, "decoder_complexity": dec_cx, "dred_frames": op.dred_frames}
    finally:
        op.close()


def render_case(task) -> str:
    """Worker: render one (clip, cond) WAV. Returns a status line."""
    (clip_id, clean_wav, cond, mode, mask_name, rtt) = task
    out_wav = INPUTS / clip_id / f"{cond}.wav"
    out_json = INPUTS / clip_id / f"{cond}.json"
    complete = out_wav.exists() and out_wav.stat().st_size > 44
    if mode == "arq_stall":
        complete = complete and out_json.exists()
    if complete:
        return f"skip {clip_id}/{cond}"
    import soundfile as sf

    if mode != "clean":
        mask = json.loads((MASKS / clip_id / f"{mask_name}.json").read_text())
    else:
        mask = []
    pcm, sr = sf.read(clean_wav, dtype="int16")
    if sr != SR:
        raise SystemExit(f"{clean_wav}: sr={sr}")
    if mask:
        pcm = pad_to_ticks(pcm, len(mask))
    stats: dict = {}
    if mode == "clean":
        out = pcm
    elif mode == "arq_stall":
        out, stats = render_arq(pcm, mask, float(rtt))
    elif mode == "erasure_mask":
        out, stats = render_erasure(pcm, mask)
    elif mode == "fec_prev":
        out, stats = render_fec_prev(pcm, mask)
    elif mode in ("opus_plc", "opus_dred"):
        meta = json.loads(INPUTS_META.read_text())
        out, stats = render_opus(pcm, mask, mode == "opus_dred", int(meta.get("dred_frames", 0)))
    else:
        raise SystemExit(f"unknown mode {mode}")
    outdir = INPUTS / clip_id
    outdir.mkdir(parents=True, exist_ok=True)
    sf.write(str(out_wav), out, SR, subtype="PCM_16")
    if mode == "arq_stall":
        write_json_atomically(out_json, stats)
    return f"ok {clip_id}/{cond} bytes={out_wav.stat().st_size}"


def stage_inputs(manifest: dict, seed: int, workers: int) -> None:
    meta = json.loads(INPUTS_META.read_text())
    conds = conditions(manifest, seed)
    tasks = []
    for clip in manifest["clips"]:
        for (mode, mask_name, rtt) in conds:
            tasks.append((clip["clip_id"], clip["clean_wav"], cond_str(mode, mask_name, rtt), mode, mask_name, rtt))
    log(f"inputs: {len(tasks)} conditions over {len(manifest['clips'])} clips "
        f"(dred_mode={meta.get('dred_mode')}, dred_frames={meta.get('dred_frames')}), {workers} workers")
    t0 = time.time()
    done = 0
    n_fail = 0
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futs = [pool.submit(render_case, t) for t in tasks]
        for fut in as_completed(futs):
            try:
                line = fut.result()
            except Exception as exc:  # noqa: BLE001
                line = f"FAIL {type(exc).__name__}: {exc}"
            done += 1
            if line.startswith("FAIL"):
                n_fail += 1
            if line.startswith(("FAIL", "ok")):
                log(f"{done}/{len(tasks)} {line}")
    log(f"inputs done in {time.time() - t0:.0f}s ({n_fail} failures)")
    if n_fail:
        raise SystemExit(f"{n_fail} input renders failed")


# --------------------------------------------------------------------------------------
# prepare --stages raw,manifest
# --------------------------------------------------------------------------------------

def _natural_key(s: str):
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", s)]


def _curl_fetch(url: str, dest: Path, min_size: int = 10240, attempts: int = 6) -> None:
    """Resumable plain-HTTP fetch through the HF mirror (direct resolve URLs; no
    hub-API metadata churn, which hf-mirror rate-limits). Skips files already
    present above min_size; treats an HTTP 416 (range fully satisfied) as done;
    rejects undersized bodies (hf-mirror sometimes serves error pages with 200)."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size >= min_size:
        return
    for a in range(attempts):
        rc = subprocess.run(
            ["curl", "-fsSL", "--retry", "2", "-C", "-", "--connect-timeout", "20",
             "--speed-time", "30", "--speed-limit", "10000", "-o", str(dest), url],
            timeout=1800,
        ).returncode
        size = dest.stat().st_size if dest.exists() else 0
        if rc in (0, 22) and size >= min_size:
            return
        if rc in (0, 22) and 0 < size < min_size:
            dest.unlink()  # error page served with HTTP 200; retry
        time.sleep(20)
    raise SystemExit(f"download failed after {attempts} attempts: {url}")


def stage_raw() -> None:
    """One download job at a time (net class). BBA from the official HF repo; FDB
    v1.5 from the verified mirror (official Google Drive unreachable from box and
    Mac — recorded in manifest provenance). Direct resumable fetches through
    hf-mirror.com resolve URLs: only the metadata + the manifest's 200 BBA clips
    (ids 0..199) are downloaded; hf-mirror rate-limits hub-API/xet endpoints, so
    snapshot_download/hf_xet are not used."""
    base_bba = f"https://hf-mirror.com/datasets/{BBA_REPO}/resolve/main"
    base_fdb = f"https://hf-mirror.com/datasets/{FDB_MIRROR_REPO}/resolve/main"
    log("raw: Big Bench Audio metadata + clips 0..199 (official repo, via mirror) ...")
    _curl_fetch(f"{base_bba}/metadata.jsonl", RAW / "bba" / "metadata.jsonl")
    for i in range(BBA_COUNT):
        _curl_fetch(f"{base_bba}/data/question_{i}.mp3", RAW / "bba" / "data" / f"question_{i}.mp3")
        if (i + 1) % 50 == 0:
            log(f"raw: bba {i + 1}/{BBA_COUNT} clips")
    for subset in FDB_SUBSET_ORDER:
        fname = f"v1.5/{subset}.zip"
        log(f"raw: downloading {FDB_MIRROR_REPO} {fname} ...")
        p = RAW / "fdb" / fname
        _curl_fetch(f"{base_fdb}/{fname}", p, min_size=10_000_000)
        if subprocess.run(["unzip", "-tqq", str(p)], capture_output=True).returncode != 0:
            p.unlink(missing_ok=True)
            _curl_fetch(f"{base_fdb}/{fname}", p, min_size=10_000_000)
        dest = RAW / "fdb" / "unz"
        dest.mkdir(parents=True, exist_ok=True)
        if not list(dest.rglob(subset)):
            subprocess.run(["unzip", "-q", "-o", str(p), "-d", str(dest)], check=True, timeout=3600)
    log("raw: downloads complete")


def fdb_v15_samples() -> dict[str, list[Path]]:
    base = RAW / "fdb" / "unz"
    roots = list(base.rglob("user_interruption"))
    if not roots:
        raise SystemExit(f"no v1.5 subsets found under {base}")
    v15 = roots[0].parent
    out = {}
    for subset in FDB_SUBSET_ORDER:
        d = v15 / subset
        samples = sorted([p for p in d.iterdir() if p.is_dir()], key=lambda p: _natural_key(p.name)) if d.exists() else []
        out[subset] = samples
    return out


def to_clean_wav(src: Path, clip_id: str) -> dict:
    """16 kHz mono s16 WAV capped at 15 s from the start (ffmpeg; image ships 6.1.1)."""
    outdir = CLIPS / clip_id
    outdir.mkdir(parents=True, exist_ok=True)
    out = outdir / "clean.wav"
    if not (out.exists() and out.stat().st_size > 44):
        subprocess.run(
            ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", str(src),
             "-vn", "-ac", "1", "-ar", str(SR), "-sample_fmt", "s16", "-t", str(CLIP_CAP_S), str(out)],
            check=True, timeout=300,
        )
    import soundfile as sf

    info = sf.info(str(out))
    frames = int(info.frames)
    return {
        "clean_wav": str(out),
        "sr": SR,
        "frames": frames,
        "duration_s": round(frames / SR, 4),
        "n_ticks": int(math.ceil(frames / TICK_SAMPLES)),
    }


def stage_manifest() -> None:
    clips = []
    fdb = fdb_v15_samples()
    taken = 0
    for subset in FDB_SUBSET_ORDER:
        for sample in fdb[subset]:
            if taken >= FDB_COUNT:
                break
            meta_p = sample / "metadata.json"
            inp = sample / "input.wav"
            if not (meta_p.exists() and inp.exists()):
                continue
            meta = json.loads(meta_p.read_text())
            clip_id = f"fdb_{subset}_{sample.name}"
            info = to_clean_wav(inp, clip_id)
            clips.append({
                "clip_id": clip_id,
                "dataset": "fdb_v15",
                "subset": subset,
                "dataset_id": sample.name,
                "src_path": str(inp),
                "clean_input_path": str(sample / "clean_input.wav"),
                "transcript": meta.get("current_turn_text"),
                "context_text": meta.get("context_text"),
                "current_turn_text": meta.get("current_turn_text"),
                "overlap_window_s": meta.get("timestamps"),
                "question": None,
                "official_answer": None,
                **info,
            })
            taken += 1
        if taken >= FDB_COUNT:
            break
    fdb_real = taken

    meta_lines = (RAW / "bba" / "metadata.jsonl").read_text().strip().splitlines()
    bba_real = 0
    for line in meta_lines[:BBA_COUNT]:
        rec = json.loads(line)
        src = RAW / "bba" / rec["file_name"]
        if not src.exists():
            log(f"bba: missing {src}, skipping")
            continue
        clip_id = f"bba_question_{rec['id']}"
        info = to_clean_wav(src, clip_id)
        clips.append({
            "clip_id": clip_id,
            "dataset": "bba",
            "subset": rec["category"],
            "dataset_id": str(rec["id"]),
            "src_path": str(src),
            "clean_input_path": None,
            "transcript": None,  # BBA ships no transcript (R1: WER not computable)
            "context_text": None,
            "current_turn_text": None,
            "overlap_window_s": None,
            "question": None,  # BBA ships no question text; the QA call uses the audio itself
            "official_answer": rec.get("official_answer"),
            **info,
        })
        bba_real += 1

    w0_masks = []
    for csv_path in sorted(W0_DIR.glob("*.csv")):
        label = csv_path.stem
        if label.startswith("w0_"):
            label = label[len("w0_"):]
        w0_masks.append({"name": f"w0_{label}", "client_csv": str(csv_path), "trace_label": label})
    if not w0_masks:
        raise SystemExit(f"no W0 client CSVs in {W0_DIR} — copy experiments/traces/w0/w0_*.csv there first")

    manifest = {
        "program": "B3a",
        "goal": "G3",
        "frozen": {
            "tick_ms": TICK_MS,
            "sr": SR,
            "clip_cap_s": CLIP_CAP_S,
            "ge_grid": {"P": GE_P, "L": GE_L, "seed_first_pass": SEED_FIRST_PASS,
                        "name_template": "ge_P{P}_L{L}_seed{S}"},
            "w0_masks": w0_masks,
            "modes": ["clean", "arq_stall", "opus_plc", "opus_dred", "erasure_mask"],
            "dred_mode": "opus_dred",  # set to fec_prev by opus_probe when DRED is unavailable
            "arq": {"rtts_ms": ARQ_RTTS_MS, "stall_cap_ms": ARQ_STALL_CAP_MS},
            "counts": {"fdb": FDB_COUNT, "bba": BBA_COUNT},
        },
        "dataset_order": {
            "fdb": "v1.5 subsets in official README table order "
                   f"{FDB_SUBSET_ORDER}, sample dirs sorted by natural id, first {FDB_COUNT} overall",
            "bba": f"metadata.jsonl line order (id ascending), first {BBA_COUNT}",
        },
        "provenance": {
            "bba": {"repo": BBA_REPO, "url": f"https://huggingface.co/datasets/{BBA_REPO}",
                    "license": "MIT", "official": True},
            "fdb": {"official_page": "https://github.com/DanielLin94144/Full-Duplex-Bench/tree/main/v1_v1.5",
                    "official_data": FDB_OFFICIAL_DRIVE,
                    "used_mirror": f"hf.co/datasets/{FDB_MIRROR_REPO}",
                    "mirror_reason": "drive.google.com unreachable from both the DGX box and the Mac "
                                     "(curl http_code 000); mirror zip layout verified against the "
                                     "official dataset README "
                                     "(v1_5/{subset}/{ID}/{input.wav,clean_input.wav,metadata.json})",
                    "license": "see official dataset README (gated CANDOR subsets excluded; only the four open v1.5 subsets used)"},
            "wer_rule": "WER only where a reference transcript exists: FDB v1.5 current_turn_text "
                        "(transcript of the overlap turn; the clip audio also contains context speech, "
                        "recorded as a caveat); BBA has none -> wer null.",
            "fdb_official_metrics": "behavior/categorical metric calls the OpenAI API (gpt-4o-2024-08-06) "
                                    "-> NOT-MEASURABLE offline per the frozen R1 rule and dropped; offline "
                                    "official code exists for timing latency + prosodic adaptation "
                                    "(utmosv2/wpm/pitch/intensity) — recorded here, not wired into the harness.",
        },
        "counts_real": {"fdb": fdb_real, "bba": bba_real},
        "clips": clips,
    }
    write_json_atomically(MANIFEST_PATH, manifest)
    log(f"manifest: {len(clips)} clips written ({fdb_real} fdb + {bba_real} bba) -> {MANIFEST_PATH}")


# --------------------------------------------------------------------------------------
# opus_probe
# --------------------------------------------------------------------------------------

def cmd_opus_probe(args) -> int:
    lines = []
    dred_frames = 0
    dred_ok = False
    try:
        probe = Opus(dred_frames=0)
        lines.append(f"opus_version: {probe.version}")
        supported = dred_frames_supported()
        lines.append(f"dred_max_frames_10ms_accepted: {supported}")
        dred_frames = min(supported, DRED_DURATION_MAX_FRAMES_10MS)
        op = Opus(dred_frames=dred_frames, decoder_complexity=9)
        lines.append(f"dred_frames_used: {dred_frames}")
        lines.append(f"dred_encoder_readback_frames: {op.dred_frames}")
        op.close()
        probe.close()
        dred_ok = dred_frames >= 1
    except Exception as exc:  # noqa: BLE001
        lines.append(f"DRED UNAVAILABLE: {type(exc).__name__}: {exc}")
    manifest = load_manifest()
    frozen = dict(manifest["frozen"])
    frozen["dred_mode"] = "opus_dred" if dred_ok else "fec_prev"
    frozen["dred_frames"] = dred_frames
    frozen["opus_probe"] = lines
    if not dred_ok:
        frozen["dred_unavailable_reason"] = next((l for l in lines if l.startswith("DRED UNAVAILABLE")), "unknown")
    write_json_atomically(INPUTS_META, frozen)
    for l in lines:
        log(l)
    log(f"dred_mode = {frozen['dred_mode']}; dred_frames = {dred_frames}; inputs_meta.json written")
    if args.out:
        Path(args.out).write_text("\n".join(lines) + f"\ndred_mode: {frozen['dred_mode']}\n")
    return 0


# --------------------------------------------------------------------------------------
# run + runners
# --------------------------------------------------------------------------------------

def utmos_available() -> tuple[bool, str]:
    if UTMOS_CHECK.exists():
        text = UTMOS_CHECK.read_text()
        return text.splitlines()[0].strip().lower().startswith("available"), text
    return False, "utmos_check.txt missing"


def utmos_method() -> dict | None:
    ok, text = utmos_available()
    if not ok:
        return None
    for line in text.splitlines():
        if line.startswith("method_json: "):
            return json.loads(line[len("method_json: "):])
    return None


def load_utmos():
    method = utmos_method()
    if method is None:
        return None
    if method["kind"] == "torch_hub":
        return torch.hub.load(method["repo"], method["entry"], trust_repo=True)
    if method["kind"] == "hf_offline_scripted":
        return torch.jit.load(method["ckpt"], map_location="cpu")
    raise SystemExit(f"unknown utmos method {method}")


def _utmos_score(model, wave_1k: "torch.Tensor") -> float:
    """Score a (1, T) 16 kHz tensor. TorchScript form (verified in-container):
    forward(Tensor wavs); python class form: score(wav) / score(wav, sr)."""
    method = utmos_method() or {}
    call = method.get("call")
    if call == "forward_T":
        with torch.no_grad():
            return float(model(wave_1k[0]).reshape(-1)[0].item())
    if call == "forward_BT":
        with torch.no_grad():
            return float(model(wave_1k).reshape(-1)[0].item())
    if hasattr(model, "score"):
        try:
            return float(model.score(wave_1k, 16000).item())
        except TypeError:
            return float(model.score(wave_1k[0]).item())
    with torch.no_grad():
        return float(model(wave_1k, 16000).item())


def runner_stub(case_in: dict) -> dict:
    return {
        "wer": 0.1234 if case_in["transcript"] is not None else None,
        "ans_match_clean": 1.0 if case_in["dataset"] == "bba" else None,
        "ans_match_ref": 0.0 if case_in["dataset"] == "bba" else None,
        "utmos": 2.5,
        "nonsilent_ratio": 0.5,
        "transcript_raw": "stub transcript",
        "answer_raw": "stub answer" if case_in["dataset"] == "bba" else None,
    }


def runner_w2(case_in: dict, ctx: dict) -> dict:
    import soundfile as sf

    if ctx.get("model") is None:
        from transformers import Qwen3OmniMoeForConditionalGeneration, Qwen3OmniMoeProcessor

        try:
            import flash_attn  # noqa: F401
            from flash_attn import flash_attn_func  # noqa: F401

            q = torch.randn(1, 16, 8, 64, dtype=torch.float16, device="cuda")
            flash_attn_func(q, q, q, causal=True)
            attn = "flash_attention_2"
        except Exception:
            attn = "sdpa"
        ctx["attn"] = attn
        log(f"[w2] loading {W2_MODEL_PATH} (attn={attn})")
        model = Qwen3OmniMoeForConditionalGeneration.from_pretrained(
            W2_MODEL_PATH, dtype="auto", device_map={"": "cuda"}, attn_implementation=attn)
        model.disable_talker()
        processor = Qwen3OmniMoeProcessor.from_pretrained(W2_MODEL_PATH)
        ctx["model"], ctx["processor"] = model, processor
        # warmup discarded (kernel autotune), mirrors w2_smoke.py
        wav, sr = sf.read(ctx["first_wav"], dtype="float32")
        if wav.ndim > 1:
            wav = wav.mean(axis=1)
        conv = [{"role": "user", "content": [{"type": "audio", "audio": ctx["first_wav"]},
                                             {"type": "text", "text": TRANSCRIBE_PROMPT}]}]
        text = processor.apply_chat_template(conv, add_generation_prompt=True, tokenize=False)
        inputs = processor(text=text, audio=[wav], return_tensors="pt", padding=True).to(model.device).to(model.dtype)
        model.generate(**inputs, return_audio=False, thinker_return_dict_in_generate=True, max_new_tokens=1)
    model, processor = ctx["model"], ctx["processor"]
    wav, sr = sf.read(str(case_in["wav"]), dtype="float32")
    if wav.ndim > 1:
        wav = wav.mean(axis=1)

    def ask(prompt: str) -> str:
        conv = [{"role": "user", "content": [{"type": "audio", "audio": str(case_in["wav"])},
                                             {"type": "text", "text": prompt}]}]
        text = processor.apply_chat_template(conv, add_generation_prompt=True, tokenize=False)
        inputs = processor(text=text, audio=[wav], return_tensors="pt", padding=True)
        inputs = inputs.to(model.device).to(model.dtype)
        torch.cuda.reset_peak_memory_stats()
        out = model.generate(**inputs, return_audio=False, thinker_return_dict_in_generate=True,
                             max_new_tokens=W2_MAX_NEW_TOKENS)
        seq = out[0].sequences
        return processor.batch_decode(seq[:, inputs["input_ids"].shape[1]:],
                                      skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]

    transcript_raw = ask(TRANSCRIBE_PROMPT)
    answer_raw = ask(QA_PROMPT) if case_in["dataset"] == "bba" else None

    ans_clean = None
    if case_in["dataset"] == "bba":
        clean_case = CASES / ctx["model_name"] / case_in["clip_id"] / f"{cond_str('clean', 'none', 'none')}.json"
        if clean_case.exists():
            cc = json.loads(clean_case.read_text())
            ans_clean = exact_match(answer_raw, (cc.get("readouts") or {}).get("answer_raw"))
    return {
        "wer": wer(case_in["transcript"], transcript_raw),
        "ans_match_clean": ans_clean,
        "ans_match_ref": exact_match(answer_raw, case_in["official_answer"]),
        "utmos": None,
        "nonsilent_ratio": None,
        "transcript_raw": transcript_raw,
        "answer_raw": answer_raw,
    }


def runner_w1(case_in: dict, ctx: dict) -> dict:
    import sphn
    from moshi.models import LMGen, loaders

    if ctx.get("w1") is None:
        log(f"[w1] loading {W1_REPO}")
        checkpoint_info = loaders.CheckpointInfo.from_hf_repo(W1_REPO)
        mimi = checkpoint_info.get_mimi(device="cuda")
        text_tokenizer = checkpoint_info.get_text_tokenizer()
        lm = checkpoint_info.get_moshi(device="cuda", dtype=torch.bfloat16)
        lm_gen = LMGen(lm, cfg_coef=1.0, condition_tensors={})
        mimi.streaming_forever(1)
        lm_gen.streaming_forever(1)
        frame_size = int(mimi.sample_rate / mimi.frame_rate)
        ctx["w1"] = (checkpoint_info, mimi, text_tokenizer, lm_gen, frame_size)

    _, mimi, text_tokenizer, lm_gen, frame_size = ctx["w1"]
    # fresh stream per case (moshi StreamingModule.reset_streaming with an all-True mask)
    mimi.reset_streaming()
    lm_gen.reset_streaming()
    in_pcms, _ = sphn.read(str(case_in["wav"]), sample_rate=mimi.sample_rate)
    in_pcms = torch.from_numpy(in_pcms).to(device="cuda")
    if in_pcms.ndim == 1:
        in_pcms = in_pcms[None, :]
    in_pcms = in_pcms[None, 0:1].expand(1, -1, -1)
    chunks = [c for c in in_pcms.split(frame_size, dim=2) if c.shape[-1] == frame_size]
    out_pcms = []
    torch.cuda.reset_peak_memory_stats()
    with torch.no_grad():
        first = True
        for chunk in chunks:
            codes = mimi.encode(chunk)
            tokens = lm_gen.step(codes)
            if tokens is None and first:
                tokens = lm_gen.step(codes)  # seed step on the first frame (run_inference.py path)
            first = False
            if tokens is not None:
                out_pcms.append(mimi.decode(tokens[:, 1:]).cpu())
    reply = torch.cat(out_pcms, dim=-1)[0, 0].numpy() if out_pcms else np.zeros(1, dtype=np.float32)
    reply_path = Path(str(case_in["wav"]).replace(".wav", ".reply.wav"))
    sphn.write_wav(str(reply_path), reply, sample_rate=mimi.sample_rate)

    utmos_val = None
    ut = ctx.get("utmos_model")
    if ut is not None:
        from scipy.signal import resample_poly  # torchaudio is broken in this image (libtorchaudio.so ABI)

        w = reply.astype(np.float64)
        if int(mimi.sample_rate) != 16000:
            from math import gcd

            g = gcd(16000, int(mimi.sample_rate))
            w = resample_poly(w, 16000 // g, int(mimi.sample_rate) // g)
        utmos_val = _utmos_score(ut, torch.from_numpy(np.asarray(w, dtype=np.float32))[None, :])

    return {
        "wer": None,  # W1 readouts are utmos + nonsilent_ratio (frozen)
        "ans_match_clean": None,
        "ans_match_ref": None,
        "utmos": utmos_val,
        "utmos_available": ut is not None,
        "nonsilent_ratio": round(float(np.mean(np.abs(reply) > 1e-4)), 6),
        "reply_wav": str(reply_path),
        "transcript_raw": None,
        "answer_raw": None,
    }


RUNNERS = {"stub": runner_stub, "w1": runner_w1, "w2": runner_w2}


def cmd_run(args) -> int:
    manifest = load_manifest()
    conds = conditions(manifest, args.seed)
    clips = manifest["clips"][: args.limit] if args.limit else manifest["clips"]
    model_dir = CASES / args.model
    model_dir.mkdir(parents=True, exist_ok=True)
    ctx = {"model_name": args.model, "seed": args.seed,
           "first_wav": str(clips[0]["clean_wav"]) if clips else None}
    if args.model == "w1":
        ctx["utmos_model"] = load_utmos() if utmos_available()[0] else None
    total = len(clips) * len(conds)
    done = skipped = failed = 0
    t_all = time.time()
    for clip in clips:
        for (mode, mask_name, rtt) in conds:
            c = cond_str(mode, mask_name, rtt)
            case_path = model_dir / clip["clip_id"] / f"{c}.json"
            if case_path.exists():
                try:
                    prev = json.loads(case_path.read_text())
                except Exception:
                    prev = None
                # frozen letter: skip any case whose result JSON exists; --retry-errors
                # reruns only existing JSONs whose completed=false (crashed cases)
                if prev is not None and (prev.get("completed") or not args.retry_errors):
                    skipped += 1
                    done += 1
                    continue
            case = {
                "model": args.model, "seed": args.seed, "clip_id": clip["clip_id"],
                "dataset": clip["dataset"], "subset": clip["subset"], "cond": c,
                "mode": mode, "mask": mask_name, "rtt_ms": None if rtt == "none" else float(rtt),
                "runtime_s": None, "peak_mem_gb": None, "error": None, "completed": False,
            }
            if mode == "arq_stall":
                stats_p = INPUTS / clip["clip_id"] / f"{c}.json"
                if stats_p.exists():
                    st = json.loads(stats_p.read_text())
                    case["stall_ms_per_min"] = st.get("stall_ms_per_min")
                    case["deadline_miss_pct"] = st.get("deadline_miss_pct")
            case_in = {
                "wav": str(INPUTS / clip["clip_id"] / f"{c}.wav"),
                "clip_id": clip["clip_id"], "dataset": clip["dataset"],
                "transcript": clip["transcript"], "official_answer": clip["official_answer"],
            }
            t0 = time.time()
            try:
                if not Path(case_in["wav"]).exists():
                    raise FileNotFoundError(f"input wav missing: {case_in['wav']}")
                if args.model == "stub":
                    if float(clip["duration_s"]) <= 0:
                        raise ValueError("empty clip")
                    case["readouts"] = RUNNERS["stub"](case_in)
                    case["peak_mem_gb"] = 0.0
                else:
                    case["readouts"] = RUNNERS[args.model](case_in, ctx)
                    case["peak_mem_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 4)
                case["completed"] = True
            except Exception as exc:  # noqa: BLE001
                case["error"] = f"{type(exc).__name__}: {exc}"
                failed += 1
            case["runtime_s"] = round(time.time() - t0, 3)
            case_path.parent.mkdir(parents=True, exist_ok=True)
            write_json_atomically(case_path, case)
            done += 1
            ro = case.get("readouts") or {}
            log(f"[{args.model}] {done}/{total} {clip['clip_id']}/{c} "
                f"wer={ro.get('wer')} rt={case['runtime_s']}s err={case['error'] is not None}")
    log(f"run done: {done} cases ({skipped} skipped, {failed} errors) in {time.time() - t_all:.0f}s")
    return 0 if failed == 0 else 1


# --------------------------------------------------------------------------------------
# summarize (frozen columns)
# --------------------------------------------------------------------------------------

def cmd_summarize(args) -> int:
    import pandas as pd

    manifest = load_manifest()
    conds = conditions(manifest, args.seed)
    order_clip = {c["clip_id"]: i for i, c in enumerate(manifest["clips"])}
    order_cond = {cond_str(m, k, r): i for i, (m, k, r) in enumerate(conds)}
    clip_by_id = {c["clip_id"]: c for c in manifest["clips"]}
    rows = []
    for case_path in (CASES / args.model).rglob("*.json"):
        try:
            case = json.loads(case_path.read_text())
        except Exception as exc:  # noqa: BLE001
            rows.append({"model": args.model, "seed": args.seed, "cond": case_path.stem,
                         "error": f"unreadable case json: {exc}"})
            continue
        clip = clip_by_id.get(case.get("clip_id"), {})
        ro = case.get("readouts") or {}
        rows.append({
            "model": case.get("model", args.model),
            "seed": case.get("seed", args.seed),
            "clip_id": case.get("clip_id"),
            "dataset": case.get("dataset", clip.get("dataset")),
            "subset": case.get("subset", clip.get("subset")),
            "cond": case.get("cond", case_path.stem),
            "mode": case.get("mode"),
            "mask": case.get("mask"),
            "rtt_ms": case.get("rtt_ms"),
            "wer": ro.get("wer"),
            "ans_match_clean": ro.get("ans_match_clean"),
            "ans_match_ref": ro.get("ans_match_ref"),
            "utmos": ro.get("utmos"),
            "nonsilent_ratio": ro.get("nonsilent_ratio"),
            "stall_ms_per_min": case.get("stall_ms_per_min"),
            "deadline_miss_pct": case.get("deadline_miss_pct"),
            "runtime_s": case.get("runtime_s"),
            "peak_mem_gb": case.get("peak_mem_gb"),
            "error": case.get("error"),
        })
    df = pd.DataFrame(rows)
    if not df.empty:
        df["_c"] = df["clip_id"].map(order_clip).fillna(10**9)
        df["_k"] = df["cond"].map(order_cond).fillna(10**9)
        df = df.sort_values(["_c", "_k"]).drop(columns=["_c", "_k"])
    for col in FROZEN_SUMMARY_COLUMNS:
        if col not in df.columns:
            df[col] = None
    df = df[FROZEN_SUMMARY_COLUMNS]
    out = Path(args.out) if args.out else RESULTS_N2 / f"summary_{args.model}_seed{args.seed}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    log(f"summarize: {len(df)} rows -> {out}")
    return 0


# --------------------------------------------------------------------------------------
# utmos_check (frozen Step 5)
# --------------------------------------------------------------------------------------

def _make_probe_wav(path: Path) -> Path:
    if path.exists() and path.stat().st_size > 44:
        return path
    import soundfile as sf

    t = np.arange(SR, dtype=np.float64) / SR
    sf.write(str(path), (0.3 * np.sin(2 * np.pi * 440.0 * t)).astype(np.float32), SR, subtype="PCM_16")
    return path


def _try_torch_hub(repo: str, entry: str, wave, sr: int):
    try:
        t0 = time.time()
        model = torch.hub.load(repo, entry, trust_repo=True)
        with torch.no_grad():
            score = float(model(wave, sr).item())
        return True, f"torch_hub repo={repo} entry={entry} score={score:.4f} load_s={time.time() - t0:.1f}"
    except Exception as exc:  # noqa: BLE001
        return False, f"torch_hub repo={repo} entry={entry} failed: {type(exc).__name__}: {exc}"


def _ensure_torchaudio() -> str:
    """The NGC image lacks torchaudio (needed by the documented SpeechMOS torch.hub
    path). Install it --no-deps into the EPHEMERAL container (never the shared
    image) from the TUNA index, version-matched to the installed torch. Returns a
    note; raises only if torchaudio stays unimportable."""
    try:
        import torchaudio  # noqa: F401

        return "torchaudio already present"
    except ImportError:
        pass
    base = torch.__version__.split("+")[0]
    m = re.match(r"(\d+\.\d+)", base)
    want = f"torchaudio=={m.group(1)}.*" if m else "torchaudio"
    rc = subprocess.run(
        [sys.executable, "-m", "pip", "install", "--quiet", "--no-deps", want,
         "-i", "https://pypi.tuna.tsinghua.edu.cn/simple"],
        timeout=600,
    ).returncode
    try:
        import torchaudio  # noqa: F401

        return f"installed {want} (--no-deps, ephemeral container) rc={rc}"
    except ImportError as exc:
        raise RuntimeError(f"torchaudio install failed rc={rc}: {exc}")


def cmd_utmos_check(args) -> int:
    import soundfile as sf

    wav_path = Path(args.wav) if args.wav else _make_probe_wav(ROOT / "utmos_probe.wav")
    wav, sr = sf.read(str(wav_path), dtype="float32")
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    wave = torch.from_numpy(wav).float()[None, :]  # (Batch=1, Time) at 16 kHz
    attempts = []

    ok, msg = _try_torch_hub(*UTMOS_HUB_FROZEN, wave, sr)  # 1) frozen literal call
    attempts.append(f"frozen_literal: {msg}")
    if ok:
        _write_utmos("AVAILABLE", attempts, {"kind": "torch_hub", "repo": UTMOS_HUB_FROZEN[0], "entry": UTMOS_HUB_FROZEN[1]})
        return 0
    # 2) the model card's documented torch.hub distribution (needs torchaudio; the
    #    image lacks it — install --no-deps into the ephemeral container first)
    try:
        note = _ensure_torchaudio()
        attempts.append(f"torchaudio: {note}")
        ok, msg = _try_torch_hub(*UTMOS_HUB_DOCS, wave, sr)
        attempts.append(f"model_card_documented: {msg}")
        if ok:
            _write_utmos("AVAILABLE", attempts, {"kind": "torch_hub", "repo": UTMOS_HUB_DOCS[0], "entry": UTMOS_HUB_DOCS[1]})
            return 0
    except Exception as exc:  # noqa: BLE001
        attempts.append(f"model_card_documented setup failed: {type(exc).__name__}: {exc}")
    # 3) offline path: fairseq-free TorchScript (utmos-pytorch; scores match the
    #    original per its card); xet disabled (hf-mirror rate-limits xet tokens)
    try:
        os.environ["HF_HUB_DISABLE_XET"] = "1"
        os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
        from huggingface_hub import hf_hub_download

        ckpt = hf_hub_download(UTMOS_HF_OFFLINE[0], UTMOS_HF_OFFLINE[1])
        model = torch.jit.load(ckpt, map_location="cpu")
        score = None
        errs = []
        call = None
        # scripted signature (verified in-container): forward(Tensor wavs) -> Tensor
        for call, w in (("forward_T", wave[0]), ("forward_BT", wave)):
            try:
                with torch.no_grad():
                    score = float(model(w).reshape(-1)[0].item())
                attempts.append(f"hf_offline_scripted score={score:.4f} call={call} ckpt={ckpt}")
                break
            except Exception as exc:  # noqa: BLE001
                errs.append(f"{call}: {type(exc).__name__}: {exc}")
        if score is not None:
            _write_utmos("AVAILABLE", attempts, {"kind": "hf_offline_scripted", "ckpt": str(ckpt), "call": call})
            return 0
        attempts.append("hf_offline_scripted failed: " + "; ".join(errs))
    except Exception as exc:  # noqa: BLE001
        attempts.append(f"hf_offline_scripted failed: {type(exc).__name__}: {exc}")
    _write_utmos("UNAVAILABLE", attempts, None)
    return 1


def _write_utmos(verdict: str, lines: list, method: dict | None) -> None:
    UTMOS_CHECK.parent.mkdir(parents=True, exist_ok=True)
    body = [verdict]
    if method is not None:
        body.append("method_json: " + json.dumps(method))
    body += lines
    UTMOS_CHECK.write_text("\n".join(body) + "\n")
    log(f"utmos_check: {verdict} -> {UTMOS_CHECK}")


# --------------------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------------------

def main() -> int:
    global torch  # noqa: F824
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("prepare")
    p.add_argument("--stages", default="raw,manifest,masks,inputs")
    p.add_argument("--seed", type=int, default=SEED_FIRST_PASS, help="GE mask seed pass (seeds 2/3 belong to B3b)")
    p.add_argument("--workers", type=int, default=min(12, os.cpu_count() or 4))

    p = sub.add_parser("run")
    p.add_argument("--model", required=True, choices=["stub", "w1", "w2"])
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--limit", type=int, default=None, help="first N manifest clips (plumbing proofs)")
    p.add_argument("--retry-errors", action="store_true", help="rerun existing case JSONs whose completed=false")

    p = sub.add_parser("summarize")
    p.add_argument("--model", required=True)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--out", default=None)

    p = sub.add_parser("utmos_check")
    p.add_argument("--wav", default=None)
    p.add_argument("--out", default=None)

    p = sub.add_parser("opus_probe")
    p.add_argument("--out", default=None)

    args = ap.parse_args()

    if args.cmd in ("run", "utmos_check"):
        os.environ.setdefault("HF_HOME", "/data/hf")
        import torch  # noqa: PLC0415  (binds the module global via `global torch`)

        if args.cmd == "utmos_check":
            torch.set_num_threads(4)

    if args.cmd == "prepare":
        stages = [s.strip() for s in args.stages.split(",") if s.strip()]
        for st in stages:
            if st == "raw":
                stage_raw()
            elif st == "manifest":
                stage_manifest()
            elif st == "masks":
                stage_masks(load_manifest(), args.seed)
            elif st == "inputs":
                if not INPUTS_META.exists():
                    raise SystemExit("inputs_meta.json missing — run `opus_probe` before `prepare --stages inputs`")
                stage_inputs(load_manifest(), args.seed, args.workers)
            else:
                raise SystemExit(f"unknown stage {st}")
        return 0
    if args.cmd == "run":
        return cmd_run(args)
    if args.cmd == "summarize":
        return cmd_summarize(args)
    if args.cmd == "utmos_check":
        return cmd_utmos_check(args)
    if args.cmd == "opus_probe":
        return cmd_opus_probe(args)
    return 2


if __name__ == "__main__":
    sys.exit(main())
