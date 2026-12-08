"""Audio features for the audio -> motion student: one 520-d vector per 80 ms step.

    [0:512]   Mimi encoder latent, UNQUANTISED (MimiModel.encode_to_latent(quantize=False)).
              Causal: the vector for step t depends on audio up to the end of step t.
              Same checkpoint PersonaPlex and Qwen's prosody path already load.
    [512:520] log-energy (dB) of the 8 consecutive 10 ms sub-frames of the step. The student
              emits two 25 fps frames per step; these give it timing inside the step.

The student input is a stack of the last CONTEXT+1 vectors (oldest first), so the existing
CausalMotionStudent is used unchanged with helium_dim = 520 * (CONTEXT + 1).

Training features are computed in streaming mode too, ONE step per call exactly like the
runtime (several sessions batched together for speed), so training and runtime see bit-identical
numbers. Larger chunks are NOT equivalent: once Mimi's 250-frame attention context is full,
moshi's ring-buffer KV cache gives the first queries of a multi-step chunk a shorter window
(measured 2-5% relative drift after ~8 s with 25-step chunks). `python -m qwen_avatar.features
--mimi weights/mimi.safetensors` checks streaming == offline.
"""
from __future__ import annotations

import argparse
from collections import deque

import numpy as np
import torch

SR = 24_000
STEP = 1920
MIMI_DIM = 512
N_SUB = 8
FEAT_DIM = MIMI_DIM + N_SUB
ENERGY_FLOOR_DB = -70.0


def load_audio(path, sr: int = SR) -> np.ndarray:
    """Any soundfile-readable file -> mono float32 at `sr` (torchaudio only resamples)."""
    try:
        import soundfile as sf
        w, file_sr = sf.read(str(path), dtype="float32", always_2d=True)
        w = torch.from_numpy(w.mean(1))
    except Exception:
        import torchaudio                    # formats libsndfile cannot read
        w, file_sr = torchaudio.load(str(path))
        w = w.mean(0)
    if file_sr != sr:
        import torchaudio.functional as AF
        w = AF.resample(w.float(), int(file_sr), sr)
    return w.float().numpy()


def energy_db_np(pcm: np.ndarray) -> np.ndarray:
    """float pcm [n*1920] -> [n, 8] dB, floored at ENERGY_FLOOR_DB."""
    x = np.asarray(pcm, dtype=np.float32)
    n = x.size // STEP
    sub = x[:n * STEP].reshape(n, N_SUB, STEP // N_SUB)
    ms = np.mean(sub.astype(np.float64) ** 2, axis=-1)
    return np.maximum(10.0 * np.log10(ms + 1e-12), ENERGY_FLOOR_DB).astype(np.float32)


def energy_db_torch(x: torch.Tensor) -> torch.Tensor:
    """[B, n*1920] -> [B, n, 8] dB."""
    B, N = x.shape
    n = N // STEP
    sub = x[:, :n * STEP].float().reshape(B, n, N_SUB, STEP // N_SUB)
    ms = sub.pow(2).mean(-1)
    return (10.0 * torch.log10(ms + 1e-12)).clamp_min(ENERGY_FLOOR_DB)


def load_mimi_encoder(path: str, device, drop_decoder: bool = True):
    """Mimi with only what encode_to_latent needs (the decoder half is ~40% of the weights)."""
    from moshi.models import loaders
    mimi = loaders.get_mimi(path, device)
    mimi.eval()
    if drop_decoder:
        try:
            mimi.decoder_transformer = None
            mimi.decoder = torch.nn.Identity()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception as e:  # never fatal: the full model works too
            print(f"[qwen_avatar] keeping Mimi decoder ({e!r})", flush=True)
    for p in mimi.parameters():
        p.requires_grad_(False)
    return mimi


class MimiFeatureStream:
    """Runtime extractor: one 1920-sample step per call, state carried forever.

    Mimi's encoder transformer is CUDA-graphed by moshi itself in streaming mode (fixed
    shape [B,1,1920] here), so a step costs a couple of milliseconds.
    """

    def __init__(self, mimi, device, batch: int = 1):
        self.mimi = mimi
        self.device = torch.device(device)
        self.batch = batch
        mimi.streaming_forever(batch)

    def reset(self) -> None:
        self.mimi.reset_streaming()

    @torch.no_grad()
    def step(self, pcm: torch.Tensor) -> torch.Tensor:
        """pcm float [B,1920] (or [1920]) on self.device -> [B, 520] float32."""
        if pcm.ndim == 1:
            pcm = pcm.unsqueeze(0)
        lat = self.mimi.encode_to_latent(pcm[:, None, :], quantize=False)   # [B,512,1]
        lat = lat[:, :, -1].float().clone()        # clone: graph output buffer is reused
        e = energy_db_torch(pcm)[:, 0]
        return torch.cat([lat, e], dim=-1)


@torch.no_grad()
def encode_clips(mimi, pcm: torch.Tensor, chunk_steps: int = 1) -> torch.Tensor:
    """Offline: float [B, N] -> [B, n_steps, 520] in streaming mode, chunk_steps per call.

    chunk_steps=1 (default) is bit-identical to the runtime MimiFeatureStream; the batch
    dimension carries several clips at once (zero-padded at the END, which cannot change
    earlier outputs of the causal encoder). chunk_steps>1 is faster but drifts (see above).
    """
    B, N = pcm.shape
    n = N // STEP
    chunk = STEP * chunk_steps
    total = ((n * STEP + chunk - 1) // chunk) * chunk
    x = torch.zeros(B, total, device=pcm.device, dtype=torch.float32)
    x[:, :n * STEP] = pcm[:, :n * STEP].float()
    outs = []
    with mimi.streaming(B):
        st = getattr(mimi, "_streaming_state", None)
        g = getattr(st, "graphed_tr_enc", None)
        if g is not None and chunk_steps != 1:
            g.disable = True                # shapes vary only with multi-step chunks
        for i in range(0, total, chunk):
            outs.append(mimi.encode_to_latent(x[:, None, i:i + chunk], quantize=False).float())
    lat = torch.cat(outs, dim=-1)[:, :, :n].transpose(1, 2)            # [B,n,512]
    e = energy_db_torch(x[:, :n * STEP])                                # [B,n,8]
    return torch.cat([lat, e], dim=-1)


def stack_context(feats, k: int, pad):
    """[..., T, F] -> [..., T, F*(k+1)]: row t = [f_{t-k}, ..., f_t]; before 0 -> pad [F]."""
    is_np = isinstance(feats, np.ndarray)
    f = torch.as_tensor(feats)
    if k == 0:
        return feats
    p = torch.as_tensor(pad, dtype=f.dtype, device=f.device)
    shape = list(f.shape)
    shape[-2] = k
    padded = torch.cat([p.expand(*shape), f], dim=-2)
    T = f.shape[-2]
    out = torch.cat([padded[..., j:j + T, :] for j in range(k + 1)], dim=-1)
    return out.numpy() if is_np else out


class ContextStack:
    """Runtime twin of stack_context."""

    def __init__(self, k: int, pad: torch.Tensor):
        self.k, self.pad = int(k), pad.detach().clone()
        self.buf: deque = deque(maxlen=self.k + 1)
        self.reset()

    def reset(self) -> None:
        self.buf.clear()
        for _ in range(self.k + 1):
            self.buf.append(self.pad.view(1, -1).clone())

    def push(self, f: torch.Tensor) -> torch.Tensor:
        """f [B,F] -> [B, F*(k+1)]."""
        self.buf.append(f)
        return torch.cat(list(self.buf), dim=-1)


def _selftest(mimi_path: str, wav: str | None, device: str):
    """Streaming one-step vs chunked offline features must agree."""
    mimi = load_mimi_encoder(mimi_path, device)
    if wav:
        x = torch.from_numpy(load_audio(wav))[: STEP * 200]
    else:
        g = torch.Generator().manual_seed(0)
        x = 0.1 * torch.randn(STEP * 200, generator=g)
    x = x.to(device)
    # offline extraction as extract_features does it: batched with another (shorter) clip
    other = 0.05 * torch.randn(x.numel() // 2, device=x.device)
    batch = torch.zeros(2, x.numel(), device=x.device)
    batch[0], batch[1, :other.numel()] = x, other
    off = encode_clips(mimi, batch)[0]
    fs = MimiFeatureStream(mimi, device)
    on = torch.stack([fs.step(x[i * STEP:(i + 1) * STEP])[0] for i in range(off.shape[0])])
    d = (on - off).abs()
    rel = float(d[:, :MIMI_DIM].norm() / off[:, :MIMI_DIM].norm().clamp_min(1e-9))
    print(f"[features] steps={off.shape[0]} latent max|diff|={d[:, :MIMI_DIM].max():.2e} "
          f"rel={rel:.2e} energy max|diff|={d[:, MIMI_DIM:].max():.2e}")
    ok = rel < 1e-3
    print("[features] OK: offline features == runtime streaming features" if ok else
          "[features] MISMATCH between streaming and offline")
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mimi", required=True)
    ap.add_argument("--wav", default=None)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    _selftest(a.mimi, a.wav, a.device)
