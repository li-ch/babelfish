"""B4 — Real barge-in / turn-taking signal dumps from Moshi (DGX plan Step 4).

Streams each manifest dialogue's audio through B1's W1 path (moshiko-pytorch-bf16,
batch 1, cuda, bfloat16, `moshi/run_inference.py::InferenceState.run` streaming loop
as reproduced by experiments/harnesses/w1_smoke.py) and dumps one JSON per dialogue:

    /data/results/B4/dumps/<dialogue_id>.json
    {meta..., "ticks": [{t_tick, signal, user_active, model_active}, ...]}

Frozen signal (experiments/results/away_2026-12-16/B4_bargein/signal_choice.txt):
    signal = softmax(text head logits)[2] — the per-tick probability of the
    end-of-turn token "</s>" (sentencepiece eos_id=2) in moshiko's text head.
    Moshi's own InferenceState.run uses that EOS as "indication that the model is
    done" (run_inference.py), and models/lm.py authorizes the text head to emit it.
    The logits are captured read-only via moshi LMGen's official
    on_text_logits_hook (lm.py:734-735, per tick, post-CFG, pre-sampling).

Per-tick fields (frozen):
    t_tick       0-based index of the 80 ms input frame this record belongs to.
    signal       p(EOS) for that tick, pre-sampling, float.
    user_active  tick midpoint inside the dataset speech-interval annotation
                 (N2 manifest overlap_window_s = FDB metadata timestamps);
                 null when the clip carries no annotation.
    model_active the tick's sampled text token not in {0 '<unk>', 3 '<pad>'}
                 (run_inference.py's own printable-text exclusion).

Dialogues: first N entries of the B3a N2 manifest (box /data/n2/manifest.json);
its first 100 entries are exactly the 100 FDB v1.5 user_interruption dialogues.
Zero synthetic oracles: all audio is real FDB dialogue audio.

CLI: python3 sim/calibration/dump_bargein_logits.py run --limit N
Existing complete dumps are skipped (resume).
"""

import argparse
import json
import os
import sys
import time
import traceback
from collections import deque
from pathlib import Path

os.environ.setdefault("HF_HOME", "/data/hf")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("OMP_NUM_THREADS", "8")

import numpy as np  # noqa: E402
import sphn  # noqa: E402
import torch  # noqa: E402
from moshi.models import LMGen, loaders  # noqa: E402

MANIFEST_PATH = Path("/data/n2/manifest.json")
OUT_DIR = Path("/data/results/B4/dumps")
REPO = loaders.DEFAULT_REPO  # "kyutai/moshiko-pytorch-bf16"
EOS_ID = 2  # "</s>" — probed in-image; see signal_choice.txt
UNK_ID = 0
PAD_ID = 3  # '<pad>' — loaders.py stock config existing_text_padding_id
TICK_MS = 80


class TextLogitCapture:
    """Buffer fed by LMGen's official on_text_logits_hook.

    moshi's LMGen calls the hook once per _step (lm.py:734-735) with the text
    head logits, documented shape [B, K_text=1, T=1, Card_text], after CFG
    combination and before sampling. This fires outside the CUDA-graphed
    forward (CUDAGraphed warmup_steps=1 silences plain module forward hooks on
    the text_linear), so it delivers one capture per tick reliably.
    Read-only: sampling and the returned token stream are untouched.
    """

    def __init__(self):
        self._buf: list[torch.Tensor] = []

    def cb(self, text_logits: torch.Tensor) -> None:
        self._buf.append(text_logits.detach())

    def take(self) -> list[torch.Tensor]:
        out, self._buf = self._buf, []
        return out


def user_active_at(tick: int, overlap_window_s) -> bool | None:
    """Tick midpoint inside the dataset speech-interval annotation, else null."""
    if overlap_window_s is None:
        return None
    mid_s = (tick + 0.5) * TICK_MS / 1000.0
    return bool(overlap_window_s[0] <= mid_s <= overlap_window_s[1])


def dump_one(clip: dict, mimi, lm_gen, capture: TextLogitCapture) -> dict:
    """Stream one dialogue through the W1 path; return the dump dict."""
    wav = clip["clean_wav"]  # 15 s-capped 16 kHz real dialogue audio (input.wav)
    in_pcms, _ = sphn.read(str(wav), sample_rate=mimi.sample_rate)
    in_pcms = torch.from_numpy(in_pcms).to(device="cuda")
    if in_pcms.ndim == 1:
        in_pcms = in_pcms[None, :]
    in_pcms = in_pcms[None, 0:1].expand(1, -1, -1)

    # Fresh stream per dialogue (B3a's verified per-case isolation API).
    mimi.reset_streaming()
    lm_gen.reset_streaming()
    capture.take()

    frame_size = int(mimi.sample_rate / mimi.frame_rate)
    chunks = deque(
        chunk for chunk in in_pcms.split(frame_size, dim=2) if chunk.shape[-1] == frame_size
    )
    n_input_frames = len(chunks)

    overlap = clip.get("overlap_window_s")
    ticks: list[dict] = []
    first_frame = True
    with torch.no_grad():
        while chunks:
            chunk = chunks.popleft()
            codes = mimi.encode(chunk)
            if first_frame:
                # Seed step on the first frame (run_inference.py / w1_smoke.py);
                # with the stock delays (max 1) this returns None.
                tokens = lm_gen.step(codes)
                capture.take()  # discard the seed call's logits
                assert tokens is None, "expected None from the first seed step"
                first_frame = False
            tokens = lm_gen.step(codes)
            new_cap = capture.take()
            assert len(new_cap) == 1, f"expected 1 text-head capture per step, got {len(new_cap)}"
            if tokens is None:
                continue
            assert tokens.shape[1] == lm_gen.lm_model.dep_q + 1
            t_tick = len(ticks)
            cap = new_cap[-1].float()  # [B, K_text=1, T=1, Card_text]
            logits = cap.reshape(-1, cap.shape[-1])[0]  # batch-0 vector [Card_text]
            signal = float(torch.softmax(logits, dim=-1)[EOS_ID].item())
            text_tok = int(tokens[0, 0].item())
            ticks.append(
                {
                    "t_tick": t_tick,
                    "signal": signal,
                    "user_active": user_active_at(t_tick, overlap),
                    "model_active": text_tok not in (UNK_ID, PAD_ID),
                }
            )
            # Keep the returned stream consumed exactly as W1 does: the audio
            # tokens are decoded by W1; here the stream is only observed, and
            # dropping the decode is a pure output-side save (dump program).

    sig = np.asarray([t["signal"] for t in ticks], dtype=np.float64)
    return {
        "program": "B4_bargein",
        "goal": "G4",
        "dialogue_id": clip["clip_id"],
        "dataset": clip["dataset"],
        "subset": clip.get("subset"),
        "source_wav": wav,
        "model_repo": REPO,
        "signal": "text_head_eos_prob",
        "eos_token_id": EOS_ID,
        "eos_piece": "</s>",
        "tick_ms": TICK_MS,
        "overlap_window_s": overlap,
        "model_active_def": "sampled text token not in {0 <unk>, 3 <pad>}",
        "user_active_def": "tick midpoint within overlap_window_s",
        "n_input_frames": n_input_frames,
        "n_ticks": len(ticks),
        "signal_mean": float(sig.mean()) if len(sig) else None,
        "signal_p95": float(np.percentile(sig, 95)) if len(sig) else None,
        "ticks": ticks,
    }


def write_dump(dump: dict, path: Path) -> None:
    part = path.with_suffix(".json.part")
    part.write_text(json.dumps(dump))
    os.replace(part, path)  # atomic: only complete dumps are visible for resume-skip


def run(limit: int) -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()
    manifest = json.loads(MANIFEST_PATH.read_text())
    clips = manifest["clips"]
    dialogues = clips[:limit]  # frozen order: first 100 = all FDB user_interruption
    print(
        f"[b4] manifest {MANIFEST_PATH}: {len(clips)} clips, processing first "
        f"{len(dialogues)} (limit {limit}); out {OUT_DIR}",
        flush=True,
    )

    checkpoint_info = loaders.CheckpointInfo.from_hf_repo(REPO)
    mimi = checkpoint_info.get_mimi(device="cuda")
    text_tokenizer = checkpoint_info.get_text_tokenizer()
    lm = checkpoint_info.get_moshi(device="cuda", dtype=torch.bfloat16)
    assert int(text_tokenizer.eos_id()) == EOS_ID, (
        f"tokenizer eos_id {text_tokenizer.eos_id()} != frozen {EOS_ID}"
    )
    capture = TextLogitCapture()
    lm_gen = LMGen(
        lm, cfg_coef=1.0, condition_tensors={}, on_text_logits_hook=capture.cb
    )
    mimi.streaming_forever(1)
    lm_gen.streaming_forever(1)
    print(
        f"[b4] models loaded ({time.perf_counter() - t_start:.1f} s); "
        f"mimi frame_rate={mimi.frame_rate} sr={mimi.sample_rate}; eos_id={EOS_ID}",
        flush=True,
    )

    n_new = n_skip = n_err = 0
    runtimes: list[float] = []
    for i, clip in enumerate(dialogues):
        out_path = OUT_DIR / f"{clip['clip_id']}.json"
        if out_path.exists():
            n_skip += 1
            print(f"[b4] {i + 1}/{len(dialogues)} {clip['clip_id']} SKIP (exists)", flush=True)
            continue
        t0 = time.perf_counter()
        try:
            dump = dump_one(clip, mimi, lm_gen, capture)
            dump["runtime_s"] = time.perf_counter() - t0
            write_dump(dump, out_path)
            n_new += 1
            runtimes.append(dump["runtime_s"])
            print(
                f"[b4] {i + 1}/{len(dialogues)} {clip['clip_id']} OK "
                f"ticks={dump['n_ticks']} mean={dump['signal_mean']:.6f} "
                f"p95={dump['signal_p95']:.6f} rt={dump['runtime_s']:.1f}s",
                flush=True,
            )
        except Exception as exc:  # noqa: BLE001 — one bad dialogue must not kill the run
            n_err += 1
            print(
                f"[b4] {i + 1}/{len(dialogues)} {clip['clip_id']} ERROR "
                f"{type(exc).__name__}: {exc}",
                flush=True,
            )
            traceback.print_exc()

    total_s = time.perf_counter() - t_start
    if runtimes:
        rt = np.asarray(runtimes)
        print(
            f"[b4] DONE dumped={n_new} skipped={n_skip} errors={n_err} "
            f"total_s={total_s:.1f} per_dialogue_s_p50={float(np.percentile(rt, 50)):.1f} "
            f"p95={float(np.percentile(rt, 95)):.1f}",
            flush=True,
        )
    else:
        print(f"[b4] DONE dumped=0 skipped={n_skip} errors={n_err} total_s={total_s:.1f}", flush=True)
    return 0 if n_err == 0 else 1


def main() -> int:
    global MANIFEST_PATH
    ap = argparse.ArgumentParser(description="B4 barge-in/turn-taking signal dumps")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p_run = sub.add_parser("run", help="dump the first N manifest dialogues")
    p_run.add_argument("--limit", type=int, default=100)
    p_run.add_argument("--manifest", type=str, default=str(MANIFEST_PATH))
    args = ap.parse_args()
    if args.cmd == "run":
        MANIFEST_PATH = Path(args.manifest)
        return run(args.limit)
    return 2


if __name__ == "__main__":
    sys.exit(main())
