import base64
import os
import random
import subprocess
import tempfile
import traceback

import runpod

_PIPELINE = None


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
        return {"ok": True, "engine": "ace_step_v1"}

    prompt = str(inp.get("prompt") or "upbeat cinematic pop instrumental, punchy bass drop").strip()
    lyrics = str(inp.get("lyrics") or "[inst]").strip()
    duration = float(max(10.0, min(60.0, float(inp.get("audio_duration", 30.0)))))
    infer_step = int(max(15, min(60, int(inp.get("infer_step", 27)))))
    guidance_scale = float(inp.get("guidance_scale", 15.0))
    seed = int(inp.get("seed") or random.randint(1, 2**31 - 1))

    try:
        pipe = get_pipeline()
        with tempfile.TemporaryDirectory(prefix="acestep_") as tmpdir:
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
                save_path=out_wav,
            )
            # Pipeline may return path list or write directly to out_wav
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
                "duration_sec": duration,
                "seed": seed,
                "engine": "ace_step_v1",
            }
    except Exception as e:
        return {"error": f"{type(e).__name__}: {e}", "trace": traceback.format_exc()[-800:]}


if __name__ == "__main__":
    runpod.serverless.start({"handler": handler})
