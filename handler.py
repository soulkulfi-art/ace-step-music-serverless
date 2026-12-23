import base64
import os
import random
import subprocess
import tempfile
import traceback
import urllib.request

import runpod
import soundfile as sf

_PIPELINE = None
BROWSER_UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"


def get_pipeline():
    global _PIPELINE
    if _PIPELINE is None:
        from acestep.pipeline_ace_step import ACEStepPipeline

        ckpt_dir = os.environ.get("ACE_STEP_CKPT_DIR", "/tmp/ace_step_ckpt")
        os.makedirs(ckpt_dir, exist_ok=True)
        _PIPELINE = ACEStepPipeline(
            checkpoint_dir=ckpt_dir,
            dtype="bfloat16",
            torch_compile=False,
            cpu_offload=False,
            overlapped_decode=True,
        )
    return _PIPELINE


def slice_reference_clip_wav(raw_path: str, out_wav: str, start_sec: float, dur_sec: float) -> float:
    def _run_slice(ss: float):
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-ss",
                f"{max(0.0, ss):.2f}",
                "-t",
                f"{dur_sec:.2f}",
                "-i",
                raw_path,
                "-vn",
                "-ac",
                "2",
                "-ar",
                "44100",
                "-acodec",
                "pcm_s16le",
                out_wav,
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )

    _run_slice(start_sec)
    info = sf.info(out_wav)
    if info.duration < 3.5 and start_sec > 0.5:
        _run_slice(0.0)
        info = sf.info(out_wav)
    return float(info.duration)


def wav_to_mp3_b64(wav_path: str) -> str:
    mp3_path = wav_path + ".mp3"
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-i",
            wav_path,
            "-vn",
            "-acodec",
            "libmp3lame",
            "-b:a",
            "192k",
            mp3_path,
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    with open(mp3_path, "rb") as f:
        return base64.b64encode(f.read()).decode("ascii")


def handler(event):
    inp = event.get("input") or {}
    if inp.get("action") == "health":
        return {"ok": True, "engine": "ace_step_v2_a2a"}

    prompt = str(inp.get("prompt") or "upbeat cinematic pop instrumental, punchy bass drop").strip()
    lyrics = str(inp.get("lyrics") or "[inst]").strip()
    ref_b64 = str(inp.get("ref_audio_base64") or "").strip()
    ref_url = str(inp.get("ref_audio_url") or "").strip()
    has_ref = bool(ref_b64 or ref_url)

    clip_start_sec = float(max(0.0, float(inp.get("clip_start_sec", 0.0))))
    default_dur = 15.0 if has_ref else 30.0
    duration = float(max(8.0, min(60.0, float(inp.get("clip_duration_sec") or inp.get("audio_duration") or default_dur))))
    ref_strength = float(max(0.15, min(0.85, float(inp.get("ref_audio_strength", 0.55)))))
    default_steps = int(round(28.0 / max(0.2, 1.0 - ref_strength))) if has_ref else 27
    infer_step = int(max(20, min(90, int(inp.get("infer_step") or default_steps))))
    guidance_scale = float(inp.get("guidance_scale") or (18.0 if has_ref else 15.0))
    seed = int(inp.get("seed") or random.randint(1, 2**31 - 1))

    try:
        pipe = get_pipeline()
        with tempfile.TemporaryDirectory(prefix="acestep_") as tmpdir:
            ref_clip_wav = None
            a2a_enabled = False

            if has_ref:
                raw_src = os.path.join(tmpdir, "raw_input.audio")
                if ref_b64:
                    if "," in ref_b64 and ref_b64.startswith("data:"):
                        ref_b64 = ref_b64.split(",", 1)[1]
                    with open(raw_src, "wb") as f:
                        f.write(base64.b64decode(ref_b64))
                elif ref_url.startswith("https://") or ref_url.startswith("http://"):
                    req = urllib.request.Request(ref_url, headers={"User-Agent": BROWSER_UA})
                    with urllib.request.urlopen(req, timeout=20) as resp, open(raw_src, "wb") as f:
                        f.write(resp.read())

                if os.path.exists(raw_src) and os.path.getsize(raw_src) > 1000:
                    candidate_wav = os.path.join(tmpdir, "ref_clip.wav")
                    sliced_dur = slice_reference_clip_wav(raw_src, candidate_wav, clip_start_sec, duration)
                    if sliced_dur >= 3.5:
                        ref_clip_wav = candidate_wav
                        duration = sliced_dur
                        a2a_enabled = True

            out_wav = os.path.join(tmpdir, "output.wav")
            result = pipe(
                format="wav",
                audio_duration=duration,
                prompt=prompt,
                lyrics=lyrics,
                infer_step=infer_step,
                guidance_scale=guidance_scale,
                scheduler_type="euler",
                cfg_type="apg",
                omega_scale=10.0,
                manual_seeds=[seed],
                guidance_interval=0.5,
                guidance_interval_decay=0.0,
                min_guidance_scale=3.0,
                use_erg_tag=True,
                use_erg_lyric=True,
                use_erg_diffusion=True,
                audio2audio_enable=a2a_enabled,
                ref_audio_strength=ref_strength if a2a_enabled else 0.5,
                ref_audio_input=ref_clip_wav if a2a_enabled else None,
                save_path=out_wav,
            )

            wav_path = out_wav
            if not os.path.exists(wav_path):
                if isinstance(result, (list, tuple)) and result and isinstance(result[0], str) and os.path.exists(result[0]):
                    wav_path = result[0]
                elif isinstance(result, str) and os.path.exists(result):
                    wav_path = result
            if not os.path.exists(wav_path):
                return {"error": "ACE-Step completed without writing an audio file."}

            b64_mp3 = wav_to_mp3_b64(wav_path)
            return {
                "audio_base64": b64_mp3,
                "mime_type": "audio/mpeg",
                "duration_sec": round(duration, 2),
                "mode": "audio2audio" if a2a_enabled else "text2music",
                "clip_start_sec": round(clip_start_sec, 2),
                "ref_audio_strength": round(ref_strength, 2) if a2a_enabled else 0.0,
                "seed": seed,
                "engine": "ace_step_v2_a2a",
            }
    except Exception as e:
        return {"error": f"{type(e).__name__}: {e}", "trace": traceback.format_exc()[-900:]}


if __name__ == "__main__":
    runpod.serverless.start({"handler": handler})
