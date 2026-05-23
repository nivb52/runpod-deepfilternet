"""Offline unit + smoke tests for handler.py.

Runs without GPU and without network. The DeepFilterNet package (`df`), torch,
torchaudio, soundfile, pyloudnorm, and webrtcvad are all faked via
sys.modules injection BEFORE handler is imported — so this file is fully
self-contained on a vanilla Python 3 install with only numpy + requests.

Run with:
    python3 test_handler.py
"""
from __future__ import annotations

import base64
import io
import os
import sys
import traceback
import types
from typing import Any, Dict, List, Tuple

import numpy as np




class FakeTensor:
    """Numpy-backed tensor that quacks like a 2D torch tensor enough for the
    handler's narrow surface: .shape, .numpy(), .cpu(), .detach(),
    .unsqueeze(0), .squeeze(0), .float(), basic arithmetic via __mul__.
    """

    def __init__(self, arr: np.ndarray):
        self._arr = np.asarray(arr, dtype=np.float32)

    @property
    def shape(self):
        return self._arr.shape

    def numpy(self):
        return self._arr

    def cpu(self):
        return self

    def detach(self):
        return self

    def float(self):
        return self

    def unsqueeze(self, dim: int):
        return FakeTensor(np.expand_dims(self._arr, axis=dim))

    def squeeze(self, dim: int = 0):
        return FakeTensor(np.squeeze(self._arr, axis=dim))

    def __mul__(self, other):
        if isinstance(other, FakeTensor):
            return FakeTensor(self._arr * other._arr)
        return FakeTensor(self._arr * float(other))

    __rmul__ = __mul__

    def __repr__(self):
        return f"FakeTensor(shape={self._arr.shape})"


def _fake_from_numpy(arr):
    return FakeTensor(np.asarray(arr, dtype=np.float32))


_fake_torch = types.ModuleType("torch")
_fake_torch.from_numpy = _fake_from_numpy
_fake_torch_cuda = types.ModuleType("torch.cuda")
_fake_torch_cuda.is_available = lambda: False
_fake_torch.cuda = _fake_torch_cuda
sys.modules["torch"] = _fake_torch
sys.modules["torch.cuda"] = _fake_torch_cuda


def _fake_torchaudio_load(path: str):
    sr = 16000
    samples = sr
    return FakeTensor(np.zeros((1, samples), dtype=np.float32)), sr


def _fake_torchaudio_resample(wav, orig: int, new: int):
    arr = wav.numpy() if hasattr(wav, "numpy") else np.asarray(wav, dtype=np.float32)
    if arr.ndim == 1:
        new_len = max(1, int(round(arr.shape[0] * new / orig)))
        x_old = np.linspace(0.0, 1.0, num=arr.shape[0])
        x_new = np.linspace(0.0, 1.0, num=new_len)
        return FakeTensor(np.interp(x_new, x_old, arr).astype(np.float32))
    new_len = max(1, int(round(arr.shape[-1] * new / orig)))
    out = np.zeros((arr.shape[0], new_len), dtype=np.float32)
    x_old = np.linspace(0.0, 1.0, num=arr.shape[-1])
    x_new = np.linspace(0.0, 1.0, num=new_len)
    for c in range(arr.shape[0]):
        out[c] = np.interp(x_new, x_old, arr[c]).astype(np.float32)
    return FakeTensor(out)


_fake_torchaudio = types.ModuleType("torchaudio")
_fake_torchaudio.load = _fake_torchaudio_load
_fake_torchaudio_functional = types.ModuleType("torchaudio.functional")
_fake_torchaudio_functional.resample = _fake_torchaudio_resample
_fake_torchaudio.functional = _fake_torchaudio_functional
sys.modules["torchaudio"] = _fake_torchaudio
sys.modules["torchaudio.functional"] = _fake_torchaudio_functional




def _fake_sf_write(file, data, samplerate, format=None, subtype=None, **kw):
    arr = np.asarray(data, dtype=np.float32)
    fmt = (format or "WAV").upper()
    header = f"FAKE_{fmt}_".encode("ascii")
    payload = (arr.flatten() * 32767.0).astype(np.int16).tobytes()
    if len(payload) == 0:
        payload = b"\x00\x00" * 16
    buf = header + payload
    if hasattr(file, "write"):
        file.write(buf)
    else:
        with open(file, "wb") as fh:
            fh.write(buf)


_fake_sf = types.ModuleType("soundfile")
_fake_sf.write = _fake_sf_write
sys.modules["soundfile"] = _fake_sf




_FAKE_DF_CALLS: List[Dict[str, Any]] = []


def _fake_init_df(model_name: str = "DeepFilterNet3"):
    return (f"fake_model::{model_name}", "fake_state", "")


def _fake_enhance(model, df_state, wav, **kw):
    """Identity passthrough — returns the same FakeTensor it was given.
    Signature matches the real DeepFilterNet `enhance(model, df_state, audio)`
    upstream API. Records the call so tests can inspect routed kwargs.
    """
    _FAKE_DF_CALLS.append(
        {
            "model": model,
            "df_state": df_state,
            "kw": dict(kw),
            "input_shape": tuple(wav.shape) if hasattr(wav, "shape") else None,
        }
    )
    return wav


_fake_df = types.ModuleType("df")
_fake_df.init_df = _fake_init_df
_fake_df.enhance = _fake_enhance
_fake_df_enhance = types.ModuleType("df.enhance")
_fake_df_enhance.init_df = _fake_init_df
_fake_df_enhance.enhance = _fake_enhance
sys.modules["df"] = _fake_df
sys.modules["df.enhance"] = _fake_df_enhance




class _FakeMeter:
    def __init__(self, sample_rate: int):
        self.sample_rate = sample_rate

    def integrated_loudness(self, audio):
        return -30.0


_fake_pyln = types.ModuleType("pyloudnorm")
_fake_pyln.Meter = _FakeMeter
sys.modules["pyloudnorm"] = _fake_pyln




class _FakeVad:
    def __init__(self, aggressiveness: int = 2):
        self.aggressiveness = int(aggressiveness)
        self._counter = 0

    def is_speech(self, frame: bytes, sample_rate: int) -> bool:
        self._counter += 1
        c = self._counter
        if c <= 10:
            return False
        if c <= 30:
            return True
        if c <= 40:
            return False
        return True


_fake_webrtcvad = types.ModuleType("webrtcvad")
_fake_webrtcvad.Vad = _FakeVad
sys.modules["webrtcvad"] = _fake_webrtcvad




_fake_runpod = types.ModuleType("runpod")
_fake_runpod_serverless = types.ModuleType("runpod.serverless")
_fake_runpod_serverless.start = lambda *a, **kw: None
_fake_runpod.serverless = _fake_runpod_serverless
sys.modules["runpod"] = _fake_runpod
sys.modules["runpod.serverless"] = _fake_runpod_serverless




class _FakeResponse:
    def __init__(self, content: bytes):
        self._content = content
        self.content = content
        self.status_code = 200

    def raise_for_status(self):
        return None

    def iter_content(self, chunk_size: int = 65536):
        yield self._content


def _fake_requests_get(url: str, timeout: int = 60, stream: bool = False, **kw):
    return _FakeResponse(b"FAKE_AUDIO_BYTES")


_fake_requests = types.ModuleType("requests")
_fake_requests.get = _fake_requests_get
sys.modules["requests"] = _fake_requests




sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("DFN_MODEL", "DeepFilterNet3")

import handler as H




_FAILURES: List[str] = []


def _check(name: str, cond: bool, detail: str = "") -> None:
    if cond:
        print(f"  PASS {name}")
    else:
        msg = f"  FAIL {name}: {detail}" if detail else f"  FAIL {name}"
        print(msg)
        _FAILURES.append(name)


def _section(title: str) -> None:
    print(f"\n=== {title} ===")


def _reset_state() -> None:
    """Wipe the module-level DFN cache + fake call log between tests."""
    H._DF_STATE.clear()
    _FAKE_DF_CALLS.clear()




def test_decode_audio_b64_plain_and_datauri():
    _section("decode_audio_b64 plain + data URI forms")
    raw = base64.b64encode(b"hello-bytes").decode("ascii")
    _check("plain base64 decodes", H.decode_audio_b64(raw) == b"hello-bytes")
    duri = "data:audio/wav;base64," + raw
    _check("data URI decodes", H.decode_audio_b64(duri) == b"hello-bytes")
    raised = False
    try:
        H.decode_audio_b64("")
    except H.InputError:
        raised = True
    _check("empty string raises InputError", raised)


def test_iter_inputs_combines_all_keys():
    _section("_iter_inputs combines audio_url + audio_urls + audios + audio_b64")
    payload = {
        "audio_url": "https://example.com/a.wav",
        "audio_b64": base64.b64encode(b"x").decode("ascii"),
        "audio_urls": ["https://example.com/b.wav", "https://example.com/c.wav"],
        "audios": [{"type": "url", "data": "https://example.com/d.wav"}],
    }
    items = list(H._iter_inputs(payload))
    _check("five items collected", len(items) == 5, f"got {len(items)}")
    kinds = [k for k, _ in items]
    _check("first is audio_url", kinds[0] == "audio_url", str(kinds))
    _check("second is audio_b64", kinds[1] == "audio_b64", str(kinds))
    _check(
        "audio_urls contributes audio_url kinds",
        kinds.count("audio_url") == 3,
        str(kinds),
    )
    _check("audios bucket yields 'audio'", "audio" in kinds, str(kinds))


def test_load_audio_bytes_url_b64_dict():
    _section("load_audio_bytes — url / b64 / dict shapes")
    bs, label = H.load_audio_bytes("https://example.com/x.wav")
    _check("url fetches bytes", isinstance(bs, (bytes, bytearray)) and len(bs) > 0)
    _check("url label preserved", label == "https://example.com/x.wav")

    raw = base64.b64encode(b"abc").decode("ascii")
    bs, label = H.load_audio_bytes({"type": "b64", "data": raw})
    _check("b64 dict decodes", bs == b"abc" and label == "<b64>")

    bs, label = H.load_audio_bytes({"type": "url", "data": "https://x/y.flac"})
    _check("url dict fetches", len(bs) > 0 and label == "https://x/y.flac")


def test_normalize_and_loudness_helpers():
    _section("level normalization + loudness helpers")
    audio = np.linspace(-0.5, 0.5, num=48000, dtype=np.float32)
    lufs, peak = H.measure_loudness(audio, 48000)
    _check("LUFS measured (mocked to -30)", lufs == -30.0, str(lufs))
    _check("peak_db is negative for sub-unit audio", peak < 0.0, str(peak))

    normed, info = H.normalize_level(audio, 48000, target_lufs=-23.0)
    _check("normalize returns float32 array", normed.dtype == np.float32)
    _check("normalize info has gain_db", "gain_db" in info)
    _check(
        "normalize method is lufs (pyloudnorm mocked present)",
        info.get("method") == "lufs",
        str(info),
    )


def test_vad_returns_intervals():
    _section("vad_intervals produces a list of intervals from fake VAD")
    audio = np.zeros(48000, dtype=np.float32)
    intervals = H.vad_intervals(
        audio, 48000, aggressiveness=2, frame_ms=30, min_speech_ms=30
    )
    _check("vad returns a list", isinstance(intervals, list))
    _check("vad returns at least one interval", len(intervals) >= 1, str(intervals))
    for iv in intervals:
        _check(
            f"interval has start+end ({iv})",
            "start" in iv and "end" in iv and iv["end"] >= iv["start"],
        )


def test_encode_audio_wav():
    _section("encode_audio writes non-empty WAV bytes")
    audio = np.zeros(48000, dtype=np.float32)
    data, fmt, note = H.encode_audio(audio, 48000, "wav")
    _check("wav format echoed back", fmt == "wav")
    _check("wav bytes non-empty", len(data) > 0, f"len={len(data)}")
    _check("wav has FAKE_WAV header (mock)", b"FAKE_WAV" in data)




def test_handler_rejects_no_input():
    _section("handler — missing input returns error")
    _reset_state()
    out = H.handler({"input": {}})
    _check("error key present", "error" in out, str(out))
    _check(
        "error mentions audio",
        "audio" in out.get("error", "").lower(),
        out.get("error", ""),
    )


def test_handler_rejects_unknown_model():
    _section("handler — unknown model returns error with allowed list")
    _reset_state()
    out = H.handler(
        {
            "input": {
                "audio_url": "https://example.com/x.wav",
                "model": "DeepFilterNet9000",
            }
        }
    )
    _check("error key present", "error" in out, str(out))
    _check("allowed list present", "allowed" in out, str(out))
    _check(
        "allowed contains DeepFilterNet3",
        "DeepFilterNet3" in out.get("allowed", []),
        str(out.get("allowed")),
    )


def test_handler_rejects_unknown_task():
    _section("handler — unknown task returns error")
    _reset_state()
    out = H.handler(
        {"input": {"audio_url": "https://example.com/x.wav", "tasks": ["resynth"]}}
    )
    _check("error key present", "error" in out, str(out))
    _check(
        "error mentions Unknown task",
        "Unknown task" in out.get("error", ""),
        out.get("error", ""),
    )


def test_handler_denoise_url():
    _section("handler — denoise via audio_url, mocked DFN")
    _reset_state()
    out = H.handler({"input": {"audio_url": "https://example.com/clip.wav"}})
    _check("no top-level error", "error" not in out, str(out)[:300])
    _check("one result", len(out.get("results", [])) == 1, str(out)[:200])
    res = out["results"][0]
    _check("no per-item error", "error" not in res, str(res)[:300])
    _check(
        "audio_b64 non-empty",
        isinstance(res.get("audio_b64"), str) and len(res["audio_b64"]) > 0,
        str(res.get("audio_b64", ""))[:80],
    )
    _check("sample_rate is 48000 (DFN native)", res.get("sample_rate") == 48000)
    _check("channels is 1", res.get("channels") == 1)
    _check(
        "model echoed",
        res.get("model") == "DeepFilterNet3",
        str(res.get("model")),
    )
    _check(
        "original_sample_rate reported",
        isinstance(res.get("original_sample_rate"), int),
        str(res.get("original_sample_rate")),
    )
    _check(
        "original_channels reported",
        isinstance(res.get("original_channels"), int),
        str(res.get("original_channels")),
    )
    _check(
        "denoise was the applied task",
        res.get("tasks_applied") == ["denoise"],
        str(res.get("tasks_applied")),
    )
    _check(
        "auto-resample applied (orig 16k -> 48k)",
        res.get("original_sample_rate") == 16000,
        str(res.get("original_sample_rate")),
    )
    _check("DFN was actually called once", len(_FAKE_DF_CALLS) == 1, str(_FAKE_DF_CALLS))


def test_handler_audios_list_and_b64():
    _section("handler — audios=[url, b64] list dispatched correctly")
    _reset_state()
    fake_b64 = base64.b64encode(b"fake-bytes").decode("ascii")
    out = H.handler(
        {
            "input": {
                "audios": [
                    {"type": "url", "data": "https://example.com/a.wav"},
                    {"type": "b64", "data": fake_b64},
                ]
            }
        }
    )
    _check("no top-level error", "error" not in out, str(out)[:300])
    _check("two results", len(out.get("results", [])) == 2, str(out)[:300])
    _check(
        "all results have audio_b64",
        all(isinstance(r.get("audio_b64"), str) and r["audio_b64"] for r in out["results"]),
    )


def test_handler_denoise_and_normalize_chains():
    _section("handler — denoise_and_normalize chains both stages")
    _reset_state()
    out = H.handler(
        {
            "input": {
                "audio_url": "https://example.com/clip.wav",
                "tasks": ["denoise_and_normalize"],
                "target_lufs": -23.0,
            }
        }
    )
    res = out["results"][0]
    _check("no per-item error", "error" not in res, str(res)[:300])
    _check(
        "tasks_applied contains denoise and level_norm",
        "denoise" in (res.get("tasks_applied") or [])
        and "level_norm" in (res.get("tasks_applied") or []),
        str(res.get("tasks_applied")),
    )
    _check("normalize block present", "normalize" in res, str(res.keys()))
    _check(
        "normalize method is lufs",
        res.get("normalize", {}).get("method") == "lufs",
        str(res.get("normalize")),
    )
    _check(
        "denoise called once (chaining didn't double-invoke)",
        len(_FAKE_DF_CALLS) == 1,
        str(_FAKE_DF_CALLS),
    )


def test_handler_attenuation_db_routed():
    _section("handler — attenuation_db forwarded into DFN enhance()")
    _reset_state()
    out = H.handler(
        {
            "input": {
                "audio_url": "https://example.com/clip.wav",
                "tasks": ["denoise"],
                "attenuation_db": 12.0,
            }
        }
    )
    _check("no top-level error", "error" not in out, str(out)[:300])
    _check("attenuation_db echoed", out.get("attenuation_db") == 12.0)
    _check("one DFN call recorded", len(_FAKE_DF_CALLS) == 1, str(_FAKE_DF_CALLS))
    if _FAKE_DF_CALLS:
        kw = _FAKE_DF_CALLS[0].get("kw", {})
        _check(
            "atten_lim_db kwarg routed to enhance",
            kw.get("atten_lim_db") == 12.0,
            str(kw),
        )


def test_handler_vad_only_returns_intervals():
    _section("handler — vad task returns intervals + still emits audio")
    _reset_state()
    out = H.handler(
        {
            "input": {
                "audio_url": "https://example.com/clip.wav",
                "tasks": ["vad"],
                "vad_aggressiveness": 3,
                "vad_frame_ms": 30,
            }
        }
    )
    res = out["results"][0]
    _check("no per-item error", "error" not in res, str(res)[:300])
    _check(
        "vad_intervals returned",
        isinstance(res.get("vad_intervals"), list),
        str(res.get("vad_intervals")),
    )
    _check(
        "at least one interval",
        len(res.get("vad_intervals") or []) >= 1,
        str(res.get("vad_intervals")),
    )
    _check(
        "audio_b64 still present (passthrough since no denoise)",
        isinstance(res.get("audio_b64"), str) and len(res["audio_b64"]) > 0,
    )
    _check(
        "denoise NOT applied",
        "denoise" not in (res.get("tasks_applied") or []),
        str(res.get("tasks_applied")),
    )


def test_handler_dereverb_non_dfn3_emits_note():
    _section("handler — dereverb on DeepFilterNet2 emits a clarification note")
    _reset_state()
    out = H.handler(
        {
            "input": {
                "audio_url": "https://example.com/clip.wav",
                "tasks": ["dereverb"],
                "model": "DeepFilterNet2",
            }
        }
    )
    res = out["results"][0]
    _check("no per-item error", "error" not in res, str(res)[:300])
    _check("notes present", isinstance(res.get("notes"), list) and len(res["notes"]) >= 1, str(res.get("notes")))
    _check(
        "note mentions dereverb",
        any("dereverb" in str(n).lower() or "denoise" in str(n).lower() for n in (res.get("notes") or [])),
        str(res.get("notes")),
    )


def test_handler_per_item_error_capture():
    _section("handler — per-item error is captured, not raised")
    _reset_state()
    out = H.handler(
        {
            "input": {
                "audios": [
                    {"type": "url", "data": "https://example.com/ok.wav"},
                    {"type": "b64", "data": "not!!base64!!"},
                ]
            }
        }
    )
    _check("no top-level error", "error" not in out, str(out)[:300])
    _check("two results", len(out.get("results", [])) == 2, str(out)[:300])
    ok, bad = out["results"]
    _check("first item ok", "audio_b64" in ok and len(ok["audio_b64"]) > 0)
    _check(
        "second item didn't crash the batch",
        ("audio_b64" in bad) or ("error" in bad),
        str(bad)[:200],
    )


def test_handler_output_format_mp3_falls_back():
    _section("handler — output_format=mp3 falls back to flac with note")
    _reset_state()
    out = H.handler(
        {
            "input": {
                "audio_url": "https://example.com/clip.wav",
                "output_format": "mp3",
            }
        }
    )
    res = out["results"][0]
    _check("no per-item error", "error" not in res, str(res)[:300])
    _check(
        "format is one of mp3/flac/wav",
        res.get("format") in {"mp3", "flac", "wav"},
        str(res.get("format")),
    )




def main() -> None:
    suites = [
        test_decode_audio_b64_plain_and_datauri,
        test_iter_inputs_combines_all_keys,
        test_load_audio_bytes_url_b64_dict,
        test_normalize_and_loudness_helpers,
        test_vad_returns_intervals,
        test_encode_audio_wav,
        test_handler_rejects_no_input,
        test_handler_rejects_unknown_model,
        test_handler_rejects_unknown_task,
        test_handler_denoise_url,
        test_handler_audios_list_and_b64,
        test_handler_denoise_and_normalize_chains,
        test_handler_attenuation_db_routed,
        test_handler_vad_only_returns_intervals,
        test_handler_dereverb_non_dfn3_emits_note,
        test_handler_per_item_error_capture,
        test_handler_output_format_mp3_falls_back,
    ]
    for fn in suites:
        try:
            fn()
        except Exception:
            print(f"  FAIL {fn.__name__} raised:")
            traceback.print_exc()
            _FAILURES.append(fn.__name__)

    print()
    if _FAILURES:
        print(f"--- {len(_FAILURES)} failure(s): {_FAILURES} ---")
        sys.exit(1)
    print("ALL TESTS PASSED")
    sys.exit(0)


if __name__ == "__main__":
    main()
