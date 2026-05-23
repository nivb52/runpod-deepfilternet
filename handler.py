"""Serverless DeepFilterNet speech-enhancement worker for RunPod.

Cleans up noisy audio (phone calls, podcasts, field recordings, voicemails)
before downstream STT (Whisper) or speaker diarization (pyannote). Wraps the
DeepFilterNet family (DFN, DFN2, DFN3) plus optional dereverberation,
LUFS/peak normalization, and a webrtcvad-based speech-activity detector.

Tasks (composable via the `tasks` array):
  - denoise                  — DFN suppress non-stationary noise
  - dereverb                 — DFN3 post-filter attenuation tilt for late reverb
  - level_norm               — LUFS (pyloudnorm) or peak/RMS normalization
  - vad                      — webrtcvad speech-interval extraction
  - denoise_and_normalize    — denoise then level_norm chained

Input shape mirrors runpod-whisper (`audio_url`, `audio_b64`, `audio_urls`,
`audios=[{type,data}]`).
"""

from __future__ import annotations

import base64
import io
import os
import re
import struct
import tempfile
import time
from typing import Any, Dict, Iterable, List, Optional, Tuple

try:
    import requests
except Exception:
    requests = None

try:
    import runpod
except Exception:
    runpod = None

try:
    import numpy as np
except Exception as e:
    raise RuntimeError("numpy is required") from e

try:
    import torch
except Exception:
    torch = None

try:
    import torchaudio
except Exception:
    torchaudio = None

try:
    import soundfile as sf
except Exception:
    sf = None

init_df = None
enhance = None
try:
    from df.enhance import init_df as _init_df_pkg, enhance as _enhance_pkg
    init_df, enhance = _init_df_pkg, _enhance_pkg
except Exception:
    try:
        from df import init_df as _init_df_pkg, enhance as _enhance_pkg
        init_df, enhance = _init_df_pkg, _enhance_pkg
    except Exception:
        pass

try:
    import pyloudnorm as pyln
except Exception:
    pyln = None

try:
    import webrtcvad
except Exception:
    webrtcvad = None



DFN_SAMPLE_RATE = 48000
DFN_CHANNELS = 1

ALLOWED_MODELS = {"DeepFilterNet", "DeepFilterNet2", "DeepFilterNet3"}
DEFAULT_MODEL = os.environ.get("DFN_MODEL", "DeepFilterNet3")

VALID_TASKS = {
    "denoise",
    "dereverb",
    "level_norm",
    "vad",
    "denoise_and_normalize",
}

VALID_FORMATS = {"wav", "mp3", "flac"}
DEFAULT_OUTPUT_FORMAT = "wav"
DEFAULT_TARGET_LUFS = -23.0
DEFAULT_VAD_AGGRESSIVENESS = 2
DEFAULT_VAD_FRAME_MS = 30

_DATA_URI_RE = re.compile(r"^data:([^;,]+);base64,(.+)$", re.IGNORECASE | re.DOTALL)



_DF_STATE: Dict[str, Tuple[Any, Any, Any]] = {}


def get_df(model: str = DEFAULT_MODEL) -> Tuple[Any, Any, Any]:
    """Lazy-load (and cache) the DeepFilterNet model + state.

    Lazy on purpose: tests can install mocked `df.enhance` symbols before the
    first handler() call so we never hit network/disk during import.
    """
    if init_df is None or enhance is None:
        raise RuntimeError(
            "DeepFilterNet (`deepfilternet`/`df`) is not installed. "
            "Add it to requirements.txt."
        )
    if model not in _DF_STATE:
        try:
            triple = init_df(model)
        except TypeError:
            triple = init_df()
        if isinstance(triple, tuple) and len(triple) == 3:
            _DF_STATE[model] = triple
        elif isinstance(triple, tuple) and len(triple) == 2:
            mdl, st = triple
            _DF_STATE[model] = (mdl, st, None)
        else:
            _DF_STATE[model] = (triple, None, None)
    return _DF_STATE[model]




class InputError(ValueError):
    """Raised for malformed handler input."""


def decode_audio_b64(s: str) -> bytes:
    """Decode raw base64 or a `data:audio/...;base64,...` URI."""
    if not isinstance(s, str) or not s:
        raise InputError("audio base64 data must be a non-empty string")
    m = _DATA_URI_RE.match(s.strip())
    payload = m.group(2) if m else s
    payload = "".join(payload.split())
    try:
        return base64.b64decode(payload, validate=False)
    except Exception as e:
        raise InputError(f"invalid base64 audio data: {e}") from e


def fetch_url(url: str, timeout: int = 120) -> bytes:
    if requests is None:
        raise RuntimeError("requests library is required to download audio")
    resp = requests.get(url, timeout=timeout, stream=True)
    resp.raise_for_status()
    if hasattr(resp, "iter_content"):
        out = io.BytesIO()
        for chunk in resp.iter_content(chunk_size=64 * 1024):
            if chunk:
                out.write(chunk)
        return out.getvalue()
    return resp.content


def load_audio_bytes(spec: Any) -> Tuple[bytes, str]:
    """Resolve a single audio spec to raw bytes plus a logical label.

    Accepts:
      - str: an http(s) URL or a base64/data-URI string
      - dict: {type: 'url'|'b64'|'path', data: ...}
    """
    if isinstance(spec, str):
        if spec.startswith("http://") or spec.startswith("https://"):
            return fetch_url(spec), spec
        return decode_audio_b64(spec), "<b64>"
    if isinstance(spec, dict):
        kind = (spec.get("type") or "url").lower()
        data = spec.get("data") or spec.get("url")
        if data is None:
            raise InputError("audio spec missing 'data'/'url'")
        if kind == "url":
            return fetch_url(str(data)), str(data)
        if kind == "b64":
            return decode_audio_b64(str(data)), "<b64>"
        if kind == "path":
            with open(str(data), "rb") as fh:
                return fh.read(), str(data)
        raise InputError(f"unknown audio type: {kind!r}")
    raise InputError(
        f"audio spec must be str or dict, got {type(spec).__name__}"
    )


def _iter_inputs(payload: Dict[str, Any]) -> Iterable[Tuple[str, Any]]:
    """Yield (kind, spec) tuples in the order they appear in the payload."""
    if "audio_url" in payload:
        yield ("audio_url", payload["audio_url"])
    if "audio_b64" in payload:
        yield ("audio_b64", {"type": "b64", "data": payload["audio_b64"]})
    if "audio_urls" in payload:
        for u in payload["audio_urls"] or []:
            yield ("audio_url", u)
    if "audios" in payload:
        for spec in payload["audios"] or []:
            yield ("audio", spec)


def _ext_for_label(label: str) -> str:
    if label and "." in label:
        ext = label.rsplit(".", 1)[-1].lower().split("?")[0]
        if ext in ("wav", "mp3", "flac", "ogg", "m4a", "aac", "opus", "webm"):
            return "." + ext
    return ".audio"


def write_temp_audio(data: bytes, suffix: str = ".audio") -> str:
    fd, path = tempfile.mkstemp(suffix=suffix)
    with os.fdopen(fd, "wb") as fh:
        fh.write(data)
    return path




def _to_numpy(x: Any) -> np.ndarray:
    """Best-effort conversion of a torch/np array-like to a float32 numpy view."""
    if isinstance(x, np.ndarray):
        return x.astype(np.float32, copy=False)
    if hasattr(x, "detach"):
        try:
            x = x.detach()
        except Exception:
            pass
    if hasattr(x, "cpu"):
        try:
            x = x.cpu()
        except Exception:
            pass
    if hasattr(x, "numpy"):
        try:
            return np.asarray(x.numpy(), dtype=np.float32)
        except Exception:
            pass
    return np.asarray(x, dtype=np.float32)


def _from_numpy(arr: np.ndarray) -> Any:
    """Wrap a numpy array as a torch tensor (or pass through if torch absent)."""
    if torch is None:
        return arr
    return torch.from_numpy(np.ascontiguousarray(arr, dtype=np.float32))


def _torchaudio_load(path: str) -> Tuple[Any, int]:
    if torchaudio is None:
        raise RuntimeError("torchaudio is required to load audio")
    wav, sr = torchaudio.load(path)
    return wav, int(sr)


def _resample(wav_tensor: Any, orig_sr: int, target_sr: int) -> Any:
    """Resample using torchaudio.functional.resample (single attribute, mockable)."""
    if int(orig_sr) == int(target_sr):
        return wav_tensor
    if torchaudio is None:
        raise RuntimeError("torchaudio is required to resample audio")
    f = getattr(torchaudio, "functional", None)
    if f is not None and hasattr(f, "resample"):
        return f.resample(wav_tensor, int(orig_sr), int(target_sr))
    transforms = getattr(torchaudio, "transforms", None)
    if transforms is not None and hasattr(transforms, "Resample"):
        return transforms.Resample(int(orig_sr), int(target_sr))(wav_tensor)
    arr = _to_numpy(wav_tensor)
    if arr.ndim == 2:
        new_len = max(1, int(round(arr.shape[-1] * target_sr / orig_sr)))
        out = np.zeros((arr.shape[0], new_len), dtype=np.float32)
        x_old = np.linspace(0.0, 1.0, num=arr.shape[-1])
        x_new = np.linspace(0.0, 1.0, num=new_len)
        for c in range(arr.shape[0]):
            out[c] = np.interp(x_new, x_old, arr[c])
        return _from_numpy(out)
    new_len = max(1, int(round(arr.shape[-1] * target_sr / orig_sr)))
    x_old = np.linspace(0.0, 1.0, num=arr.shape[-1])
    x_new = np.linspace(0.0, 1.0, num=new_len)
    return _from_numpy(np.interp(x_new, x_old, arr).astype(np.float32))


def _to_mono(wav_tensor: Any) -> Any:
    """Coerce (C, T) -> (1, T) by mean-pool across channels. Numpy mean to
    minimize torch surface."""
    arr = _to_numpy(wav_tensor)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    elif arr.ndim == 2:
        if arr.shape[0] > 1:
            arr = np.mean(arr, axis=0, keepdims=True)
    elif arr.ndim == 3:
        arr = arr[0]
        if arr.ndim == 2 and arr.shape[0] > 1:
            arr = np.mean(arr, axis=0, keepdims=True)
        else:
            arr = arr.reshape(1, -1)
    else:
        arr = arr.reshape(1, -1)
    return _from_numpy(arr.astype(np.float32))


def load_and_prepare(
    raw_bytes: bytes, label: str
) -> Tuple[Any, int, int, float]:
    """Decode raw bytes -> 48 kHz mono float32 tensor for DFN.

    Returns (tensor_1xT, original_sample_rate, original_channels, duration_sec).
    """
    suffix = _ext_for_label(label) if label and label != "<b64>" else ".audio"
    path = write_temp_audio(raw_bytes, suffix=suffix)
    try:
        wav, orig_sr = _torchaudio_load(path)
    finally:
        try:
            os.unlink(path)
        except OSError:
            pass

    arr = _to_numpy(wav)
    if arr.ndim == 1:
        original_channels = 1
        orig_samples = arr.shape[0]
    elif arr.ndim == 2:
        original_channels = int(arr.shape[0])
        orig_samples = int(arr.shape[-1])
    else:
        original_channels = 1
        orig_samples = int(arr.shape[-1])

    duration_sec = float(orig_samples) / max(1.0, float(orig_sr))

    mono = _to_mono(wav)
    resampled = _resample(mono, int(orig_sr), DFN_SAMPLE_RATE)
    return resampled, int(orig_sr), int(original_channels), duration_sec




def _call_enhance(model: Any, df_state: Any, wav_tensor: Any, **kw: Any) -> Any:
    """Call DeepFilterNet's enhance() with the canonical upstream arg order
    (model, df_state, audio). Some builds accept atten_lim_db for partial
    denoise; strip unknown kwargs rather than failing.
    """
    if enhance is None:
        raise RuntimeError("DeepFilterNet enhance() is not available")
    try:
        return enhance(model, df_state, wav_tensor, **kw)
    except TypeError:
        return enhance(model, df_state, wav_tensor)


def run_denoise(
    wav_tensor: Any,
    *,
    model_name: str = DEFAULT_MODEL,
    attenuation_db: Optional[float] = None,
) -> Any:
    """Run DeepFilterNet on a (1, T) mono 48 kHz tensor.

    `attenuation_db`: when set, caps how aggressively the model attenuates
    noise (DFN exposes this as `atten_lim_db`). Use 8–12 dB for a "voice
    isolation but room ambience preserved" feel; None = full denoise.
    """
    model, df_state, _ = get_df(model_name)
    kw: Dict[str, Any] = {}
    if attenuation_db is not None:
        try:
            kw["atten_lim_db"] = float(attenuation_db)
        except Exception:
            pass
    enhanced = _call_enhance(model, df_state, wav_tensor, **kw)
    return enhanced


def run_dereverb(
    wav_tensor: Any,
    *,
    model_name: str = DEFAULT_MODEL,
    attenuation_db: Optional[float] = None,
) -> Tuple[Any, Optional[str]]:
    """Late-reverb attenuation. DFN3 has a built-in post-filter; older models
    don't expose a separate dereverb path, so we route them through enhance
    and tag the response with a note for transparency.
    """
    note: Optional[str] = None
    if model_name != "DeepFilterNet3":
        note = (
            f"{model_name} has no dedicated dereverb mode; "
            "returning standard denoise output."
        )
    else:
        note = (
            "DFN3 dereverb is bundled into enhance(); no separate post-filter "
            "knob is exposed. Output is the standard enhanced waveform with "
            "DFN3's built-in reverb tilt; tune attenuation_db for less/more."
        )
    enhanced = run_denoise(
        wav_tensor, model_name=model_name, attenuation_db=attenuation_db
    )
    return enhanced, note




def _peak_db(arr: np.ndarray) -> float:
    a = np.abs(arr)
    peak = float(a.max()) if a.size else 0.0
    if peak <= 0.0:
        return -120.0
    return float(20.0 * np.log10(peak))


def measure_loudness(
    audio_mono: np.ndarray, sample_rate: int
) -> Tuple[Optional[float], float]:
    """Return (lufs_or_none, peak_db). LUFS only available if pyloudnorm is."""
    peak = _peak_db(audio_mono)
    lufs: Optional[float] = None
    if pyln is not None:
        try:
            meter = pyln.Meter(sample_rate)
            loud = meter.integrated_loudness(audio_mono.flatten())
            lufs = float(loud)
        except Exception:
            lufs = None
    return lufs, peak


def normalize_level(
    audio_mono: np.ndarray,
    sample_rate: int,
    *,
    target_lufs: float = DEFAULT_TARGET_LUFS,
    peak_ceiling_db: float = -1.0,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Normalize mono audio to target LUFS (pyloudnorm), then peak-limit.

    Falls back to RMS normalization if pyloudnorm is unavailable.
    """
    a = np.asarray(audio_mono, dtype=np.float32).flatten()
    info: Dict[str, Any] = {"target_lufs": float(target_lufs)}

    if pyln is not None:
        try:
            meter = pyln.Meter(sample_rate)
            in_lufs = float(meter.integrated_loudness(a))
            info["input_lufs"] = in_lufs
            gain_db = float(target_lufs) - in_lufs
            info["gain_db"] = gain_db
            a = a * float(10.0 ** (gain_db / 20.0))
            info["method"] = "lufs"
        except Exception as exc:
            info["method"] = "rms_fallback"
            info["lufs_error"] = str(exc)
            a = _rms_normalize(a, target_lufs)
    else:
        info["method"] = "rms"
        a = _rms_normalize(a, target_lufs)

    ceiling_linear = float(10.0 ** (peak_ceiling_db / 20.0))
    peak_now = float(np.max(np.abs(a))) if a.size else 0.0
    if peak_now > ceiling_linear and peak_now > 0:
        a = a * (ceiling_linear / peak_now)
        info["peak_limited"] = True
    else:
        info["peak_limited"] = False
    info["output_peak_db"] = _peak_db(a)
    return a.astype(np.float32), info


def _rms_normalize(audio: np.ndarray, target_lufs: float) -> np.ndarray:
    """Map LUFS target (~negative dB) onto an equivalent RMS gain.

    Crude — assumes voice-like content. Used only when pyloudnorm is absent.
    """
    a = np.asarray(audio, dtype=np.float32).flatten()
    rms = float(np.sqrt(np.mean(a * a))) if a.size else 0.0
    if rms <= 0:
        return a
    target_linear = float(10.0 ** (target_lufs / 20.0))
    return (a * (target_linear / rms)).astype(np.float32)




def _float_to_pcm16(audio_mono: np.ndarray) -> bytes:
    """Convert a float32 mono [-1, 1] array to 16-bit little-endian PCM bytes."""
    a = np.asarray(audio_mono, dtype=np.float32).flatten()
    a = np.clip(a, -1.0, 1.0)
    pcm = (a * 32767.0).astype(np.int16)
    return pcm.tobytes()


def vad_intervals(
    audio_mono: np.ndarray,
    sample_rate: int,
    *,
    aggressiveness: int = DEFAULT_VAD_AGGRESSIVENESS,
    frame_ms: int = DEFAULT_VAD_FRAME_MS,
    min_speech_ms: int = 100,
) -> List[Dict[str, float]]:
    """Return a list of {start, end} speech intervals in seconds.

    webrtcvad needs 16-bit PCM mono at 8/16/32/48 kHz with frames of
    10/20/30 ms. We resample down to 16 kHz for the VAD pass (DFN output is
    48 kHz mono float32) since the WebRTC VAD is most accurate at 16 kHz.
    """
    if webrtcvad is None:
        raise RuntimeError("webrtcvad is not installed")

    if frame_ms not in (10, 20, 30):
        frame_ms = 30
    if int(aggressiveness) not in (0, 1, 2, 3):
        aggressiveness = DEFAULT_VAD_AGGRESSIVENESS

    target_sr = 16000
    a = np.asarray(audio_mono, dtype=np.float32).flatten()
    if sample_rate != target_sr:
        new_len = max(1, int(round(a.shape[0] * target_sr / sample_rate)))
        x_old = np.linspace(0.0, 1.0, num=a.shape[0])
        x_new = np.linspace(0.0, 1.0, num=new_len)
        a = np.interp(x_new, x_old, a).astype(np.float32)

    pcm = _float_to_pcm16(a)
    frame_bytes = int(target_sr * frame_ms / 1000) * 2

    vad = webrtcvad.Vad(int(aggressiveness))
    intervals: List[Dict[str, float]] = []
    if frame_bytes <= 0:
        return intervals

    cur_start: Optional[float] = None
    n_frames = len(pcm) // frame_bytes
    for i in range(n_frames):
        chunk = pcm[i * frame_bytes : (i + 1) * frame_bytes]
        try:
            is_speech = bool(vad.is_speech(chunk, target_sr))
        except Exception:
            is_speech = False
        t = (i * frame_ms) / 1000.0
        if is_speech and cur_start is None:
            cur_start = t
        elif (not is_speech) and cur_start is not None:
            end = t
            if (end - cur_start) * 1000.0 >= min_speech_ms:
                intervals.append({"start": round(cur_start, 3), "end": round(end, 3)})
            cur_start = None
    if cur_start is not None:
        end = (n_frames * frame_ms) / 1000.0
        if (end - cur_start) * 1000.0 >= min_speech_ms:
            intervals.append({"start": round(cur_start, 3), "end": round(end, 3)})
    return intervals




def encode_audio(
    audio_mono: np.ndarray,
    sample_rate: int,
    output_format: str,
) -> Tuple[bytes, str, Optional[str]]:
    """Encode mono float audio to bytes for wav/mp3/flac.

    Returns (bytes, effective_format, optional_note). MP3 requires soundfile
    builds with libmp3lame; on builds without it we fall back to FLAC and
    record a note.
    """
    if sf is None:
        raise RuntimeError("soundfile is required to encode audio")

    a = np.asarray(audio_mono, dtype=np.float32).flatten()
    note: Optional[str] = None

    if output_format == "wav":
        buf = io.BytesIO()
        sf.write(buf, a, int(sample_rate), format="WAV", subtype="PCM_16")
        return buf.getvalue(), "wav", note

    if output_format == "flac":
        buf = io.BytesIO()
        sf.write(buf, a, int(sample_rate), format="FLAC")
        return buf.getvalue(), "flac", note

    if output_format == "mp3":
        try:
            buf = io.BytesIO()
            sf.write(buf, a, int(sample_rate), format="MP3")
            return buf.getvalue(), "mp3", note
        except Exception as e:
            note = f"mp3 encode unavailable, falling back to flac: {e}"
            buf = io.BytesIO()
            sf.write(buf, a, int(sample_rate), format="FLAC")
            return buf.getvalue(), "flac", note

    raise ValueError(f"unknown output_format: {output_format!r}")




def _coerce_bool(v: Any, default: bool) -> bool:
    if v is None:
        return default
    if isinstance(v, bool):
        return v
    if isinstance(v, (int, float)):
        return bool(v)
    if isinstance(v, str):
        s = v.strip().lower()
        if s in ("1", "true", "yes", "on", "y"):
            return True
        if s in ("0", "false", "no", "off", "n", ""):
            return False
    return default


def _coerce_int(v: Any, default: int) -> int:
    try:
        return int(v)
    except Exception:
        return default


def _coerce_float(v: Any, default: float) -> float:
    try:
        return float(v)
    except Exception:
        return default


def _coerce_optional_float(v: Any) -> Optional[float]:
    if v is None:
        return None
    try:
        return float(v)
    except Exception:
        return None


def process_one(
    kind: str,
    spec: Any,
    *,
    tasks: List[str],
    model_name: str,
    attenuation_db: Optional[float],
    target_lufs: float,
    output_format: str,
    output_sample_rate: int,
    output_channels: int,
    vad_aggressiveness: int,
    vad_frame_ms: int,
) -> Dict[str, Any]:
    """Fetch, decode, run tasks, encode. One DFN-state per process is shared
    via the module cache so this is safe to call repeatedly.
    """
    item: Dict[str, Any] = {"input": {"kind": kind}}
    notes: List[str] = []
    try:
        raw, label = load_audio_bytes(spec)
        item["input"]["label"] = label

        t_load = time.time()
        wav_tensor, original_sr, original_channels, duration_sec = (
            load_and_prepare(raw, label)
        )
        item["load_seconds"] = round(time.time() - t_load, 3)
        item["original_sample_rate"] = int(original_sr)
        item["original_channels"] = int(original_channels)
        item["duration_sec"] = round(duration_sec, 3)

        current = wav_tensor

        apply_denoise = ("denoise" in tasks) or ("denoise_and_normalize" in tasks)
        apply_dereverb = "dereverb" in tasks
        apply_normalize = (
            ("level_norm" in tasks) or ("denoise_and_normalize" in tasks)
        )
        apply_vad = "vad" in tasks

        if apply_denoise:
            t = time.time()
            current = run_denoise(
                current, model_name=model_name, attenuation_db=attenuation_db
            )
            item["denoise_seconds"] = round(time.time() - t, 3)

        if apply_dereverb:
            t = time.time()
            current, drnote = run_dereverb(
                current, model_name=model_name, attenuation_db=attenuation_db
            )
            item["dereverb_seconds"] = round(time.time() - t, 3)
            if drnote:
                notes.append(drnote)

        audio_np = _to_numpy(current)
        if audio_np.ndim == 2:
            audio_np = audio_np[0]
        elif audio_np.ndim > 2:
            audio_np = audio_np.flatten()

        lufs_pre, peak_pre = measure_loudness(audio_np, DFN_SAMPLE_RATE)
        if lufs_pre is not None:
            item["input_lufs_post_denoise"] = round(float(lufs_pre), 2)

        if apply_normalize:
            t = time.time()
            audio_np, norm_info = normalize_level(
                audio_np, DFN_SAMPLE_RATE, target_lufs=float(target_lufs)
            )
            item["normalize_seconds"] = round(time.time() - t, 3)
            item["normalize"] = {
                k: (round(v, 3) if isinstance(v, float) else v)
                for k, v in norm_info.items()
            }

        if apply_vad:
            t = time.time()
            try:
                item["vad_intervals"] = vad_intervals(
                    audio_np,
                    DFN_SAMPLE_RATE,
                    aggressiveness=vad_aggressiveness,
                    frame_ms=vad_frame_ms,
                )
            except Exception as exc:
                item["vad_intervals"] = []
                notes.append(f"vad failed: {exc}")
            item["vad_seconds"] = round(time.time() - t, 3)

        lufs_post, peak_post = measure_loudness(audio_np, DFN_SAMPLE_RATE)
        if lufs_post is not None:
            item["lufs"] = round(float(lufs_post), 2)
        item["peak_db"] = round(float(peak_post), 2)

        target_sr = int(output_sample_rate) if output_sample_rate else DFN_SAMPLE_RATE
        out_audio = audio_np
        if target_sr != DFN_SAMPLE_RATE:
            out_tensor = _from_numpy(out_audio.reshape(1, -1))
            out_tensor = _resample(out_tensor, DFN_SAMPLE_RATE, target_sr)
            out_audio = _to_numpy(out_tensor).reshape(-1)

        out_channels = max(1, int(output_channels))
        if out_channels == 1:
            audio_for_encode = out_audio
        else:
            audio_for_encode = np.stack([out_audio] * out_channels, axis=-1)

        audio_bytes, eff_fmt, enc_note = encode_audio(
            audio_for_encode, target_sr, output_format
        )
        if enc_note:
            notes.append(enc_note)

        item["audio_b64"] = base64.b64encode(audio_bytes).decode("ascii")
        item["format"] = eff_fmt
        item["sample_rate"] = int(target_sr)
        item["channels"] = int(out_channels)
        item["model"] = model_name
        item["tasks_applied"] = [
            t
            for t, on in (
                ("denoise", apply_denoise),
                ("dereverb", apply_dereverb),
                ("level_norm", apply_normalize),
                ("vad", apply_vad),
            )
            if on
        ]
        if notes:
            item["notes"] = notes
    except InputError as e:
        item["error"] = f"input error: {e}"
    except Exception as e:
        item["error"] = f"{type(e).__name__}: {e}"
    return item




def handler(event: Dict[str, Any]) -> Dict[str, Any]:
    inp = (event or {}).get("input") or {}

    raw_tasks = inp.get("tasks") or ["denoise"]
    if isinstance(raw_tasks, str):
        raw_tasks = [raw_tasks]
    tasks = [str(t).strip().lower() for t in raw_tasks if t]
    bad = [t for t in tasks if t not in VALID_TASKS]
    if bad:
        return {
            "error": f"Unknown task(s): {bad}. Valid tasks: {sorted(VALID_TASKS)}"
        }

    model_name = str(inp.get("model") or DEFAULT_MODEL).strip()
    if model_name not in ALLOWED_MODELS:
        return {
            "error": f"Unknown model: {model_name!r}",
            "allowed": sorted(ALLOWED_MODELS),
        }

    attenuation_db = _coerce_optional_float(inp.get("attenuation_db"))
    target_lufs = _coerce_float(inp.get("target_lufs"), DEFAULT_TARGET_LUFS)
    output_format = str(
        inp.get("output_format") or DEFAULT_OUTPUT_FORMAT
    ).strip().lower()
    if output_format not in VALID_FORMATS:
        return {
            "error": (
                f"Unknown output_format: {output_format!r}. "
                f"Valid: {sorted(VALID_FORMATS)}"
            )
        }
    output_sample_rate = _coerce_int(inp.get("output_sample_rate"), DFN_SAMPLE_RATE)
    output_channels = _coerce_int(inp.get("output_channels"), DFN_CHANNELS)
    vad_aggressiveness = _coerce_int(
        inp.get("vad_aggressiveness"), DEFAULT_VAD_AGGRESSIVENESS
    )
    vad_frame_ms = _coerce_int(inp.get("vad_frame_ms"), DEFAULT_VAD_FRAME_MS)
    max_inputs = _coerce_int(inp.get("max_inputs"), 16)

    inputs = list(_iter_inputs(inp))
    if not inputs:
        return {
            "error": (
                "Provide one of: audio_url, audio_b64, audio_urls, "
                "audios (list of {type:url|b64, data}). None found."
            )
        }
    if len(inputs) > max_inputs:
        return {
            "error": f"Too many inputs ({len(inputs)} > max_inputs={max_inputs})."
        }

    try:
        get_df(model_name)
    except Exception as exc:
        return {
            "error": f"failed to initialize DeepFilterNet model {model_name!r}: {exc}"
        }

    started = time.time()
    results: List[Dict[str, Any]] = []
    for kind, spec in inputs:
        results.append(
            process_one(
                kind,
                spec,
                tasks=tasks,
                model_name=model_name,
                attenuation_db=attenuation_db,
                target_lufs=target_lufs,
                output_format=output_format,
                output_sample_rate=output_sample_rate,
                output_channels=output_channels,
                vad_aggressiveness=vad_aggressiveness,
                vad_frame_ms=vad_frame_ms,
            )
        )

    return {
        "results": results,
        "tasks": tasks,
        "model": model_name,
        "attenuation_db": attenuation_db,
        "target_lufs": float(target_lufs),
        "output_format": output_format,
        "output_sample_rate": int(output_sample_rate),
        "output_channels": int(output_channels),
        "vad_aggressiveness": int(vad_aggressiveness),
        "vad_frame_ms": int(vad_frame_ms),
        "item_count": len(results),
        "elapsed_seconds": round(time.time() - started, 3),
    }


if __name__ == "__main__" and runpod is not None and hasattr(runpod, "serverless"):
    runpod.serverless.start({"handler": handler})
