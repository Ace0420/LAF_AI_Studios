"""
LAF AI Studios - ACE-Step 1.5 serverless worker (RunPod).

No Gradio UI, no API server, no always-on pod. RunPod starts this when a
request arrives and the endpoint scales back to zero when idle.

Request  (POST /run or /runsync, body {"input": {...}}):
  caption        str   style/genre/vocal description (required)
  lyrics         str   lyrics, or "[Instrumental]"           (default "")
  duration       float seconds, 10-600; <=0 lets model pick   (default 120)
                       Long lyrics stretch it: about 1.4 sung words a second plus
                       10 s, rounded up to 10 s, up to MAX_DURATION. The length
                       used comes back as "duration".
  stretch_for_lyrics bool  turn that stretch off with false       (default True)
  bpm            int   optional
  keyscale       str   optional, e.g. "A minor"
  seed           int   -1 = random                            (default -1)
  batch_size     int   1-4                                    (default 1)
  steps          int   inference steps; turbo 8, base 32-64   (default per model)
  thinking       bool  use the small LM planner               (default env)
  rewrite_caption bool LM may rewrite caption ("CaptionRewrite") (default False)
  format         str   "mp3" | "wav" | "flac"                 (default "mp3")
  also_wav       bool  with format "mp3": also save a 16-bit 48 kHz WAV of the
                       same take, made from the model's full-quality output
                       (not from the MP3). Key is the MP3 key with .wav.  (default False)
  mp3_bitrate    str   "128k" | "192k" | "256k" | "320k"      (default "128k")
  shift          float 1.0-5.0; ACE-Step recommends 3.0 for turbo (default env, 1.0)
  source_key     str   R2 key of a customer's own demo, "uploads/<name>.mp3" (or
                       wav, flac, m4a, ogg). When set, the song is rebuilt around
                       the demo, and the song length follows the demo.
  source_strength float 0.0-1.0; higher stays closer to the demo (default 0.8)
  source_tune    float 0.0-1.0; starts the song from the demo's own sound instead of
                       pure noise. 0 = ignore, 1 = nearly the demo itself (default 0)
  language       str   sung language, e.g. "en"; "unknown" lets the engine guess
                       (default env, "unknown")

Response:
  {"songs": [{"seed": 123, "format": "mp3", "key": "...", "url": "...",
              "wav_key": "..." (only with also_wav)} or {"audio_b64": "..."}],
   "seconds": 41.2, "model": "acestep-v15-turbo"}
"""

import base64
import os
import re
import shutil
import subprocess
import time
import uuid
import wave

import runpod
import torch

# ---------------------------------------------------------------- settings
PROJECT_ROOT = os.environ.get("ACESTEP_PROJECT_ROOT", "/opt/ace-step")
DIT_MODEL = os.environ.get("DIT_MODEL", "acestep-v15-turbo")        # or acestep-v15-xl-turbo
LM_MODEL = os.environ.get("LM_MODEL", "acestep-5Hz-lm-0.6B")        # smallest planner
LM_BACKEND = os.environ.get("LM_BACKEND", "pt")                     # "pt" avoids vLLM grabbing most of the VRAM
DEFAULT_THINKING = os.environ.get("DEFAULT_THINKING", "true").lower() == "true"
MAX_BATCH = int(os.environ.get("MAX_BATCH", "4"))
MAX_DURATION = float(os.environ.get("MAX_DURATION", "300"))
# About how many lyric words a song can sing per second before lines start getting skipped.
# From LAF's own ratings (Dec 2026): ~165 words in 120 s sang clean, ~215+ skipped lines.
WORDS_PER_SECOND = float(os.environ.get("WORDS_PER_SECOND", "1.4"))
# Set DEFAULT_SHIFT=3.0 on the endpoint to switch every song over once it wins the listening test.
DEFAULT_SHIFT = float(os.environ.get("DEFAULT_SHIFT", "1.0"))
DEFAULT_LANGUAGE = os.environ.get("DEFAULT_LANGUAGE", "unknown")
MAX_SOURCE_MB = float(os.environ.get("MAX_SOURCE_MB", "25"))
MIN_SOURCE_SECONDS = 5.0

# Optional Cloudflare R2 upload (keeps responses small). If unset, audio is returned as base64.
R2_ENDPOINT = os.environ.get("R2_ENDPOINT")          # https://<account>.r2.cloudflarestorage.com
R2_BUCKET = os.environ.get("R2_BUCKET")
R2_KEY_ID = os.environ.get("R2_ACCESS_KEY_ID")
R2_SECRET = os.environ.get("R2_SECRET_ACCESS_KEY")
R2_PUBLIC_BASE = os.environ.get("R2_PUBLIC_BASE")    # e.g. https://files.lafaistudios.com

# Model weights: use a network volume if one is attached, so cold starts don't re-download.
VOLUME = "/runpod-volume"
CKPT_LINK = os.path.join(PROJECT_ROOT, "checkpoints")
OUT_DIR = "/tmp/laf_out"

# Repos for models that are NOT in the main unified repo (ACE-Step/Ace-Step1.5).
SEPARATE_REPOS = {
    "acestep-5Hz-lm-0.6B": "ACE-Step/acestep-5Hz-lm-0.6B",
    "acestep-5Hz-lm-4B": "ACE-Step/acestep-5Hz-lm-4B",
    "acestep-v15-base": "ACE-Step/acestep-v15-base",
    "acestep-v15-sft": "ACE-Step/acestep-v15-sft",
    "acestep-v15-xl-base": "ACE-Step/acestep-v15-xl-base",
    "acestep-v15-xl-sft": "ACE-Step/acestep-v15-xl-sft",
    "acestep-v15-xl-turbo": "ACE-Step/acestep-v15-xl-turbo",
}


def _prepare_checkpoints():
    """Point PROJECT_ROOT/checkpoints at the network volume when one exists."""
    if os.path.isdir(VOLUME):
        target = os.path.join(VOLUME, "acestep-checkpoints")
        os.makedirs(target, exist_ok=True)
        if os.path.islink(CKPT_LINK):
            return target
        if os.path.isdir(CKPT_LINK):
            # Move anything baked into the image onto the volume once.
            for name in os.listdir(CKPT_LINK):
                src, dst = os.path.join(CKPT_LINK, name), os.path.join(target, name)
                if not os.path.exists(dst):
                    shutil.move(src, dst)
            shutil.rmtree(CKPT_LINK, ignore_errors=True)
        os.symlink(target, CKPT_LINK)
        return target
    os.makedirs(CKPT_LINK, exist_ok=True)
    return CKPT_LINK


def _ensure_model(ckpt_dir, name):
    """Download a separately hosted model if it isn't on disk yet."""
    if name not in SEPARATE_REPOS:
        return  # the main repo is fetched by ACE-Step itself
    local = os.path.join(ckpt_dir, name)
    if os.path.isdir(local) and os.listdir(local):
        return
    from huggingface_hub import snapshot_download
    print(f"[LAF] downloading {name} ...", flush=True)
    snapshot_download(repo_id=SEPARATE_REPOS[name], local_dir=local)


# ---------------------------------------------------------------- load once per worker
t0 = time.time()
CKPT_DIR = _prepare_checkpoints()

from acestep.handler import AceStepHandler            # noqa: E402
from acestep.llm_inference import LLMHandler          # noqa: E402
from acestep.inference import GenerationParams, GenerationConfig, generate_music  # noqa: E402
from acestep.constants import TASK_INSTRUCTIONS       # noqa: E402

COVER_INSTRUCTION = TASK_INSTRUCTIONS["cover"]

try:  # make sure the main unified repo (vae, text encoder, turbo) is present
    from acestep.model_downloader import ensure_main_model
    ensure_main_model()
except Exception as e:  # older/newer code may differ; initialize_service also downloads
    print(f"[LAF] ensure_main_model skipped: {e}", flush=True)

_ensure_model(CKPT_DIR, DIT_MODEL)
_ensure_model(CKPT_DIR, LM_MODEL)

DIT = AceStepHandler()
status, ok = DIT.initialize_service(project_root=PROJECT_ROOT, config_path=DIT_MODEL, device="cuda")
if not ok:
    raise RuntimeError(f"DiT failed to load: {status}")

LLM = LLMHandler()
LLM.initialize(checkpoint_dir=CKPT_DIR, lm_model_path=LM_MODEL, backend=LM_BACKEND, device="cuda")

IS_TURBO = "turbo" in DIT_MODEL
print(f"[LAF] models ready in {time.time() - t0:.1f}s ({DIT_MODEL} + {LM_MODEL})", flush=True)


# ---------------------------------------------------------------- helpers
def _r2_client():
    if not (R2_ENDPOINT and R2_BUCKET and R2_KEY_ID and R2_SECRET):
        return None
    import boto3
    return boto3.client("s3", endpoint_url=R2_ENDPOINT,
                        aws_access_key_id=R2_KEY_ID, aws_secret_access_key=R2_SECRET,
                        region_name="auto")


R2 = _r2_client()
MIME = {"mp3": "audio/mpeg", "wav": "audio/wav", "flac": "audio/flac"}


MP3_BITRATES = {"128k", "192k", "256k", "320k"}


def _ffmpeg(args):
    subprocess.run(["ffmpeg", "-y", "-hide_banner", "-loglevel", "error"] + args,
                   check=True, capture_output=True, timeout=180)


def _deliver_pair(master, job_dir, bitrate, with_wav):
    """From one full-quality master, make the MP3 (and a 16-bit WAV) and upload
    them under one name, so songs/<id>.mp3 and songs/<id>.wav are the same take."""
    name = uuid.uuid4().hex
    mp3 = os.path.join(job_dir, name + ".mp3")
    _ffmpeg(["-i", master, "-codec:a", "libmp3lame", "-ar", "48000", "-b:a", bitrate, mp3])
    out = {}
    if R2:
        key = f"songs/{name}.mp3"
        R2.upload_file(mp3, R2_BUCKET, key, ExtraArgs={"ContentType": MIME["mp3"]})
        out = {"key": key, "url": f"{R2_PUBLIC_BASE.rstrip('/')}/{key}" if R2_PUBLIC_BASE else None}
    else:
        with open(mp3, "rb") as f:
            out = {"audio_b64": base64.b64encode(f.read()).decode()}
    if with_wav and R2:
        wav = os.path.join(job_dir, name + ".wav")
        try:
            _ffmpeg(["-i", master, "-af", "aresample=osf=s16:dither_method=triangular",
                     "-codec:a", "pcm_s16le", wav])
            wkey = f"songs/{name}.wav"
            R2.upload_file(wav, R2_BUCKET, wkey, ExtraArgs={"ContentType": MIME["wav"]})
            out["wav_key"] = wkey
        except Exception as e:  # the MP3 still goes out if the WAV fails
            print(f"[LAF] wav copy failed: {e}", flush=True)
    return out


# Only files the site put in uploads/. Never a web address, never another customer's song.
SOURCE_KEY = re.compile(r"uploads/[A-Za-z0-9_-]{8,80}\.(mp3|wav|flac|m4a|ogg)")


class SourceError(Exception):
    """A problem with the uploaded demo, worded so the customer can read it."""


def _fetch_source(key, job_dir):
    """Download a customer's demo and turn it into a plain WAV the model can read."""
    if not R2:
        raise SourceError("Demo uploads are not set up on this worker.")
    if not isinstance(key, str) or not SOURCE_KEY.fullmatch(key):
        raise SourceError("That demo file name is not valid.")
    raw = os.path.join(job_dir, "demo_in." + key.rsplit(".", 1)[1])
    wav = os.path.join(job_dir, "demo.wav")
    try:
        size = R2.head_object(Bucket=R2_BUCKET, Key=key)["ContentLength"]
    except Exception as e:
        print(f"[LAF] demo lookup failed: {e}", flush=True)
        raise SourceError("We could not find that demo. Please upload it again.")
    if size > MAX_SOURCE_MB * 1024 * 1024:
        raise SourceError(f"That demo is too big. The limit is {MAX_SOURCE_MB:g} MB.")
    R2.download_file(R2_BUCKET, key, raw)
    try:
        # The whitelists stop a disguised playlist from making ffmpeg open other files.
        _ffmpeg(["-protocol_whitelist", "file", "-format_whitelist", "mp3,wav,flac,mov,ogg",
                 "-i", raw, "-vn", "-map", "0:a:0", "-t", str(MAX_DURATION),
                 "-ar", "48000", "-ac", "2", "-codec:a", "pcm_s16le", wav])
        with wave.open(wav, "rb") as w:
            seconds = w.getnframes() / w.getframerate()
    except (subprocess.SubprocessError, wave.Error, EOFError, OSError) as e:
        print(f"[LAF] demo could not be read: {e}", flush=True)
        raise SourceError("We could not read that demo. Please try an MP3 or WAV file.")
    if seconds < MIN_SOURCE_SECONDS:
        raise SourceError(f"That demo is too short. It needs at least {MIN_SOURCE_SECONDS:g} seconds.")
    return wav, seconds


def _deliver(path, fmt):
    if R2:
        key = f"songs/{uuid.uuid4().hex}.{fmt}"
        R2.upload_file(path, R2_BUCKET, key, ExtraArgs={"ContentType": MIME[fmt]})
        return {"key": key, "url": f"{R2_PUBLIC_BASE.rstrip('/')}/{key}" if R2_PUBLIC_BASE else None}
    with open(path, "rb") as f:
        return {"audio_b64": base64.b64encode(f.read()).decode()}


def _sung_words(lyrics):
    """Count the words that get sung: [Verse]-style tags don't count."""
    body = re.sub(r"\[[^\]]*\]", " ", lyrics or "")
    return len(body.split())


def _stretch_for_lyrics(duration, lyrics):
    """Give long lyrics enough time to be sung, so lines don't get dropped."""
    if duration <= 0:
        return duration
    words = _sung_words(lyrics)
    if not words:
        return duration
    needed = words / WORDS_PER_SECOND + 10.0
    needed = float(-(-int(needed) // 10) * 10)      # round up to the next 10 s
    return min(max(duration, needed), MAX_DURATION)


# ---------------------------------------------------------------- handler
def handler(job):
    inp = job.get("input") or {}
    caption = (inp.get("caption") or "").strip()
    if not caption:
        return {"error": "caption is required"}

    fmt = inp.get("format", "mp3")
    if fmt not in MIME:
        return {"error": "format must be mp3, wav or flac"}
    also_wav = bool(inp.get("also_wav", False)) and fmt == "mp3"
    bitrate = str(inp.get("mp3_bitrate") or "128k").strip().lower()
    if bitrate not in MP3_BITRATES:
        bitrate = "128k"
    # Make a full-quality master first when a WAV copy or another MP3 bitrate is asked for.
    use_master = fmt == "mp3" and (also_wav or bitrate != "128k")

    duration = float(inp.get("duration", 120))
    duration = min(duration, MAX_DURATION) if duration > 0 else -1.0
    if inp.get("stretch_for_lyrics", True) is not False:
        duration = _stretch_for_lyrics(duration, inp.get("lyrics", ""))
    batch = max(1, min(int(inp.get("batch_size", 1)), MAX_BATCH))
    thinking = bool(inp.get("thinking", DEFAULT_THINKING))
    rewrite = bool(inp.get("rewrite_caption", False))
    steps = int(inp.get("steps", 8 if IS_TURBO else 48))
    seed = int(inp.get("seed", -1))
    shift = min(5.0, max(1.0, float(inp.get("shift") or DEFAULT_SHIFT)))
    source_key = inp.get("source_key")
    strength = inp.get("source_strength")
    strength = 0.8 if strength is None else min(1.0, max(0.0, float(strength)))

    tune = min(1.0, max(0.0, float(inp.get("source_tune") or 0.0)))
    language = str(inp.get("language") or DEFAULT_LANGUAGE).strip().lower()
    if not re.fullmatch(r"[a-z]{2,3}|unknown", language):
        language = "unknown"

    params = GenerationParams(
        caption=caption,
        lyrics=inp.get("lyrics", ""),
        duration=duration,
        bpm=inp.get("bpm"),
        keyscale=inp.get("keyscale", ""),
        seed=seed,
        inference_steps=steps,
        shift=shift,
        vocal_language=language,
        use_cot_language=(language == "unknown"),   # a chosen language is never overridden
        thinking=thinking,
        use_cot_caption=rewrite,   # off by default: keep the customer's style text as written
    )
    config = GenerationConfig(
        batch_size=batch,
        audio_format="wav32" if use_master else fmt,
        use_random_seed=(seed == -1),
        seeds=None if seed == -1 else seed,
    )

    job_dir = os.path.join(OUT_DIR, job.get("id", uuid.uuid4().hex))
    os.makedirs(job_dir, exist_ok=True)
    start = time.time()
    try:
        if source_key:
            try:
                params.src_audio, demo_seconds = _fetch_source(source_key, job_dir)
            except SourceError as e:
                return {"error": str(e)}
            params.task_type = "cover"      # ACE-Step skips the LM planner for this task
            params.instruction = COVER_INSTRUCTION
            params.audio_cover_strength = strength
            params.cover_noise_strength = tune
            params.duration = demo_seconds
        if seed != -1:
            torch.manual_seed(seed)     # the planner draws from here; same seed, same plan
        try:
            result = generate_music(DIT, LLM, params, config, save_dir=job_dir)
        finally:
            if seed != -1:
                torch.seed()            # back to random for the next customer
        if not result.success:
            return {"error": result.error or "generation failed"}
        songs = []
        for a in result.audios:
            item = {"seed": (a.get("params") or {}).get("seed"), "format": fmt}
            if use_master:
                item.update(_deliver_pair(a["path"], job_dir, bitrate, also_wav))
                item["bitrate"] = bitrate
            else:
                item.update(_deliver(a["path"], fmt))
            songs.append(item)
        return {"songs": songs, "seconds": round(time.time() - start, 2), "model": DIT_MODEL,
                "shift": shift, "from_demo": bool(source_key), "duration": params.duration}
    finally:
        shutil.rmtree(job_dir, ignore_errors=True)


runpod.serverless.start({"handler": handler})
