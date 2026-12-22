"""SyncNet-style audio-visual sync scores (LSE-D, LSE-C, AV offset) for the F0b gain-sweep notebook. READ-ONLY measurement.

A port of the published SyncNet evaluation (J. S. Chung and A. Zisserman, "Out of time: automated lip sync in the wild",
ACCV workshops 2016; reference implementation github.com/joonson/syncnet_python, MIT licence; the scoring Wav2Lip reports
as LSE-D / LSE-C):

    video   5 frames (25 fps, BGR, 0..255, a 224x224 face crop)      -> 1024-D embedding
    audio   20 MFCC frames (13 coefficients, 10 ms hop = 0.2 s)      -> 1024-D embedding
    for every video frame the distance to the audio embeddings at each shift of +-vshift frames, averaged over the clip:
        offset  best shift in 25 fps frames; > 0 means the VIDEO is LATE relative to the audio (the same sign convention as
                qwen_avatar.lipsync_metrics: signal[t] ~ reference[t - lag])
        LSE-D   minimum of the mean distance curve   (lower  = better synced)
        LSE-C   median(curve) - minimum(curve)       (higher = better synced; the "confidence")

What is written here, and why:
    * the network ARCHITECTURE (needed to load the published weights; the weights are downloaded, never stored in the repo),
    * a numpy MFCC equal to python_speech_features.mfcc with its defaults (checked by tools/dev/test_syncnet_eval.py), so
      the pod needs no extra package,
    * the face-crop recipe of the reference pipeline for a FIXED face box (the avatar's face does not move between shots),
    * the scoring, vectorised but checked against the reference's per-frame loop.

SyncNet was trained on real faces. On a rendered avatar it is a PROXY: judge it only next to the controls the sweep adds
(real-motion renders as the positive control, mismatched audio as the negative control).
"""
from __future__ import annotations

import decimal
import hashlib
import math
import shutil
import subprocess
import tempfile
import urllib.request
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SYNCNET_URL = "https://www.robots.ox.ac.uk/~vgg/software/lipsync/data/syncnet_v2.model"
SYNCNET_SHA256 = "961e8696f888fce4f3f3a6c3d5b3267cf5b343100b238e79b2659bff2c605442"
EXAMPLE_URL = "https://www.robots.ox.ac.uk/~vgg/software/lipsync/data/example.avi"
EXAMPLE_SHA256 = "1724121b3a50141cfc9e77c034f7de914024d015b92762ae12d3e1a7151b8621"
# the authors' published result for their own example.avi (README of syncnet_python): the port must reproduce it
EXAMPLE_EXPECTED = {"offset": 3, "min_dist": 5.353, "conf": 10.021}

FPS = 25
AUDIO_SR = 16_000
WIN_V = 5                 # video frames per embedding
WIN_A = 20                # MFCC frames per embedding (0.2 s)
MFCC_PER_FRAME = 4        # 10 ms MFCC hop -> 4 per 40 ms video frame
CROP = 224
VSHIFT = 15


# ---------------------------------------------------------------- the network (architecture of the published model)

class SyncNetS(nn.Module):
    """Audio branch (netcnnaud/netfcaud) and lip branch (netcnnlip/netfclip); the attribute names are those of the
    published checkpoint, so its state_dict loads with strict=True."""

    def __init__(self, num_layers_in_fc_layers: int = 1024):
        super().__init__()
        self.netcnnaud = nn.Sequential(
            nn.Conv2d(1, 64, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1)),
            nn.BatchNorm2d(64), nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=(1, 1), stride=(1, 1)),
            nn.Conv2d(64, 192, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1)),
            nn.BatchNorm2d(192), nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=(3, 3), stride=(1, 2)),
            nn.Conv2d(192, 384, kernel_size=(3, 3), padding=(1, 1)),
            nn.BatchNorm2d(384), nn.ReLU(inplace=True),
            nn.Conv2d(384, 256, kernel_size=(3, 3), padding=(1, 1)),
            nn.BatchNorm2d(256), nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, kernel_size=(3, 3), padding=(1, 1)),
            nn.BatchNorm2d(256), nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=(3, 3), stride=(2, 2)),
            nn.Conv2d(256, 512, kernel_size=(5, 4), padding=(0, 0)),
            nn.BatchNorm2d(512), nn.ReLU())
        self.netfcaud = nn.Sequential(
            nn.Linear(512, 512), nn.BatchNorm1d(512), nn.ReLU(), nn.Linear(512, num_layers_in_fc_layers))
        self.netfclip = nn.Sequential(
            nn.Linear(512, 512), nn.BatchNorm1d(512), nn.ReLU(), nn.Linear(512, num_layers_in_fc_layers))
        self.netcnnlip = nn.Sequential(
            nn.Conv3d(3, 96, kernel_size=(5, 7, 7), stride=(1, 2, 2), padding=0),
            nn.BatchNorm3d(96), nn.ReLU(inplace=True),
            nn.MaxPool3d(kernel_size=(1, 3, 3), stride=(1, 2, 2)),
            nn.Conv3d(96, 256, kernel_size=(1, 5, 5), stride=(1, 2, 2), padding=(0, 1, 1)),
            nn.BatchNorm3d(256), nn.ReLU(inplace=True),
            nn.MaxPool3d(kernel_size=(1, 3, 3), stride=(1, 2, 2), padding=(0, 1, 1)),
            nn.Conv3d(256, 256, kernel_size=(1, 3, 3), padding=(0, 1, 1)),
            nn.BatchNorm3d(256), nn.ReLU(inplace=True),
            nn.Conv3d(256, 256, kernel_size=(1, 3, 3), padding=(0, 1, 1)),
            nn.BatchNorm3d(256), nn.ReLU(inplace=True),
            nn.Conv3d(256, 256, kernel_size=(1, 3, 3), padding=(0, 1, 1)),
            nn.BatchNorm3d(256), nn.ReLU(inplace=True),
            nn.MaxPool3d(kernel_size=(1, 3, 3), stride=(1, 2, 2)),
            nn.Conv3d(256, 512, kernel_size=(1, 6, 6), padding=0),
            nn.BatchNorm3d(512), nn.ReLU(inplace=True))

    def forward_aud(self, x):
        mid = self.netcnnaud(x)
        return self.netfcaud(mid.view(mid.size(0), -1))

    def forward_lip(self, x):
        mid = self.netcnnlip(x)
        return self.netfclip(mid.view(mid.size(0), -1))


def load_syncnet(path, device="cpu") -> SyncNetS:
    """Load the published weights (strict: a wrong file fails loudly instead of scoring with a half-loaded network)."""
    m = SyncNetS()
    try:
        state = torch.load(str(path), map_location="cpu", weights_only=True)
    except Exception as e:                                               # noqa: BLE001
        raise RuntimeError(f"cannot read the SyncNet weights {path}: {e!r}") from e
    m.load_state_dict(state, strict=True)
    return m.to(device).eval()


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for c in iter(lambda: fh.read(1 << 22), b""):
            h.update(c)
    return h.hexdigest()


def download_checked(url: str, dest, sha256: str = "", timeout: int = 120) -> Path:
    """Download once to `dest` (kept when it already matches). A hash mismatch deletes the file and raises."""
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file() and (not sha256 or sha256_file(dest) == sha256):
        return dest
    tmp = dest.with_suffix(dest.suffix + ".part")
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r, open(tmp, "wb") as out:
            shutil.copyfileobj(r, out)
    except Exception as e:                                               # noqa: BLE001
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"download failed ({url}): {e!r}") from e
    if sha256:
        got = sha256_file(tmp)
        if got != sha256:
            tmp.unlink(missing_ok=True)
            raise RuntimeError(f"sha256 of {url} is {got}, expected {sha256}")
    tmp.replace(dest)
    return dest


# ---------------------------------------------------------------- MFCC (== python_speech_features.mfcc defaults)

def _round_half_up(x: float) -> int:
    return int(decimal.Decimal(x).quantize(decimal.Decimal("1"), rounding=decimal.ROUND_HALF_UP))


def _hz2mel(hz):
    return 2595.0 * np.log10(1.0 + hz / 700.0)


def _mel2hz(mel):
    return 700.0 * (10 ** (mel / 2595.0) - 1.0)


def _filterbanks(nfilt: int, nfft: int, sr: int, lowfreq: float, highfreq: float) -> np.ndarray:
    melpoints = np.linspace(_hz2mel(lowfreq), _hz2mel(highfreq), nfilt + 2)
    bins = np.floor((nfft + 1) * _mel2hz(melpoints) / sr)
    fbank = np.zeros([nfilt, nfft // 2 + 1])
    for j in range(nfilt):
        for i in range(int(bins[j]), int(bins[j + 1])):
            fbank[j, i] = (i - bins[j]) / (bins[j + 1] - bins[j])
        for i in range(int(bins[j + 1]), int(bins[j + 2])):
            fbank[j, i] = (bins[j + 2] - i) / (bins[j + 2] - bins[j + 1])
    return fbank


def _frame_signal(sig: np.ndarray, frame_len: int, frame_step: int) -> np.ndarray:
    slen = len(sig)
    numframes = 1 if slen <= frame_len else 1 + int(math.ceil((1.0 * slen - frame_len) / frame_step))
    padlen = int((numframes - 1) * frame_step + frame_len)
    padded = np.concatenate((sig, np.zeros((padlen - slen,))))
    idx = (np.tile(np.arange(0, frame_len), (numframes, 1))
           + np.tile(np.arange(0, numframes * frame_step, frame_step), (frame_len, 1)).T)
    return padded[idx.astype(np.int32)]


def mfcc(signal, samplerate: int = AUDIO_SR, winlen: float = 0.025, winstep: float = 0.01, numcep: int = 13,
         nfilt: int = 26, nfft: int | None = None, lowfreq: float = 0.0, highfreq: float | None = None,
         preemph: float = 0.97, ceplifter: int = 22, append_energy: bool = True) -> np.ndarray:
    """signal [n] in int16 units (float or int) -> [frames, numcep]. Same numbers as python_speech_features.mfcc."""
    from scipy.fft import dct
    sig = np.asarray(signal, np.float64)
    if nfft is None:
        nfft = 1
        while nfft < winlen * samplerate:
            nfft *= 2
    highfreq = highfreq or samplerate / 2
    sig = np.append(sig[0], sig[1:] - preemph * sig[:-1])
    frames = _frame_signal(sig, _round_half_up(winlen * samplerate), _round_half_up(winstep * samplerate))
    pspec = (1.0 / nfft) * np.square(np.absolute(np.fft.rfft(frames, nfft)))
    energy = np.sum(pspec, 1)
    energy = np.where(energy == 0, np.finfo(float).eps, energy)
    feat = np.dot(pspec, _filterbanks(nfilt, nfft, samplerate, lowfreq, highfreq).T)
    feat = np.where(feat == 0, np.finfo(float).eps, feat)
    feat = dct(np.log(feat), type=2, axis=1, norm="ortho")[:, :numcep]
    n = np.arange(feat.shape[1])
    feat = (1 + (ceplifter / 2.0) * np.sin(np.pi * n / ceplifter)) * feat
    if append_energy:
        feat[:, 0] = np.log(energy)
    return feat


def to_int16_16k(pcm, sr: int = 24_000) -> np.ndarray:
    """mono audio (float in [-1,1] or int16) at `sr` -> int16-valued float64 at 16 kHz (SyncNet's input)."""
    from scipy.signal import resample_poly
    x = np.asarray(pcm)
    x = x.astype(np.float64) / 32768.0 if x.dtype.kind in "iu" else x.astype(np.float64)
    if sr != AUDIO_SR:
        g = math.gcd(int(sr), AUDIO_SR)
        x = resample_poly(x, AUDIO_SR // g, int(sr) // g)
    return np.round(np.clip(x, -1.0, 1.0) * 32767.0)



# ---------------------------------------------------------------- face crop (reference recipe, fixed box)

def _crop_pad(img: np.ndarray, y0: int, y1: int, x0: int, x1: int, fill: int = 110) -> np.ndarray:
    """img[y0:y1, x0:x1] where indices outside the image read as `fill` (the reference pads with constant 110)."""
    H, W = img.shape[:2]
    out = np.full((y1 - y0, x1 - x0, img.shape[2]), fill, img.dtype)
    sy0, sy1, sx0, sx1 = max(y0, 0), min(y1, H), max(x0, 0), min(x1, W)
    if sy1 > sy0 and sx1 > sx0:
        out[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = img[sy0:sy1, sx0:sx1]
    return out


def crop_window(bbox, crop_scale: float = 0.4):
    """bbox (x1,y1,x2,y2) pixels -> integer crop window (y0,y1,x0,x1) of the reference pipeline: size bs = max(w,h)/2,
    rows [cy - bs, cy + bs (1+2cs)), columns [cx - bs (1+cs), cx + bs (1+cs)); positions truncated with int() like the
    reference, which pads every image by int(bs (1+2cs)) first."""
    x1, y1, x2, y2 = (float(v) for v in bbox)
    bs = max(y2 - y1, x2 - x1) / 2.0
    cy, cx = (y1 + y2) / 2.0, (x1 + x2) / 2.0
    bsi = int(bs * (1 + 2 * crop_scale))
    my, mx = cy + bsi, cx + bsi
    return (int(my - bs) - bsi, int(my + bs * (1 + 2 * crop_scale)) - bsi,
            int(mx - bs * (1 + crop_scale)) - bsi, int(mx + bs * (1 + crop_scale)) - bsi)


def crop_faces(frames_rgb, bbox, crop_scale: float = 0.4, size: int = CROP) -> np.ndarray:
    """frames uint8 RGB [N,H,W,3] + bbox (x1,y1,x2,y2) in pixels of THESE frames -> uint8 BGR [N,size,size,3]
    (BGR, because the network was trained on cv2.imread frames)."""
    import cv2
    fr = np.asarray(frames_rgb)
    y0, y1, x0, x1 = crop_window(bbox, crop_scale)
    out = np.empty((fr.shape[0], size, size, 3), np.uint8)
    for i in range(fr.shape[0]):
        face = _crop_pad(np.ascontiguousarray(fr[i][..., ::-1]), y0, y1, x0, x1)
        out[i] = cv2.resize(face, (size, size))
    return out


# ---------------------------------------------------------------- embeddings

@torch.no_grad()
def embed_video(model: SyncNetS, crops_bgr, n_windows: int, device="cpu", batch: int = 24) -> torch.Tensor:
    """uint8 BGR [N,224,224,3] -> [n_windows, 1024] (window i = frames i .. i+4)."""
    if n_windows <= 0:
        return torch.zeros(0, 1024)
    x = torch.from_numpy(np.ascontiguousarray(crops_bgr)).permute(3, 0, 1, 2)           # [3,N,H,W] uint8
    x = x[:, :n_windows + WIN_V - 1].unfold(1, WIN_V, 1)                                  # [3,n,H,W,5] view
    out = []
    for i in range(0, n_windows, batch):
        b = x[:, i:i + batch].permute(1, 0, 4, 2, 3).contiguous().float().to(device)      # [B,3,5,H,W], 0..255
        out.append(model.forward_lip(b).cpu())
    return torch.cat(out)


@torch.no_grad()
def embed_audio(model: SyncNetS, mfcc_feats: np.ndarray, n_windows: int, device="cpu", batch: int = 64) -> torch.Tensor:
    """MFCC [T,13] -> [n_windows, 1024] (window i = MFCC frames 4i .. 4i+19)."""
    if n_windows <= 0:
        return torch.zeros(0, 1024)
    cc = torch.from_numpy(np.ascontiguousarray(mfcc_feats.T)).float()                      # [13,T]
    w = cc.unfold(1, WIN_A, MFCC_PER_FRAME)[:, :n_windows].permute(1, 0, 2).unsqueeze(1)   # [n,1,13,20]
    out = []
    for i in range(0, n_windows, batch):
        out.append(model.forward_aud(w[i:i + batch].contiguous().to(device)).cpu())
    return torch.cat(out)


def n_windows_for(n_frames: int, n_audio_samples: int) -> int:
    """The reference's window count: min(frames, floor(samples / 640)) - 5 (640 = 40 ms at 16 kHz)."""
    return max(min(int(n_frames), int(n_audio_samples) // 640) - WIN_V, 0)



# ---------------------------------------------------------------- scores

def pdist_curve(im_feat: torch.Tensor, aud_feat: torch.Tensor, vshift: int = VSHIFT) -> torch.Tensor:
    """Distances [N, 2*vshift+1] between video embedding i and the audio embeddings at shifts -vshift..+vshift
    (zero-padded at the ends), the reference's calc_pdist, vectorised. Column k <-> audio frame i + k - vshift."""
    n = min(len(im_feat), len(aud_feat))
    im, au = im_feat[:n], aud_feat[:n]
    win = 2 * vshift + 1
    aup = F.pad(au, (0, 0, vshift, vshift))
    idx = torch.arange(n)[:, None] + torch.arange(win)[None, :]
    a = aup[idx]                                                                      # [n,win,1024]
    v = im[:, None, :].expand(-1, win, -1)
    return F.pairwise_distance(v.reshape(-1, v.shape[-1]), a.reshape(-1, a.shape[-1])).view(n, win)


def sync_scores(im_feat: torch.Tensor, aud_feat: torch.Tensor, vshift: int = VSHIFT) -> dict:
    """offset (frames, > 0 = video late), min_dist (LSE-D), conf (LSE-C), the per-shift curve and a per-frame confidence."""
    from scipy.signal import medfilt
    if min(len(im_feat), len(aud_feat)) < 3:
        return {"offset": 0, "min_dist": float("nan"), "conf": float("nan"), "curve": [], "frame_conf": [], "n": 0}
    D = pdist_curve(im_feat, aud_feat, vshift)
    mdist = D.mean(0)
    minval, minidx = torch.min(mdist, 0)
    fconf = (torch.median(mdist) - D[:, int(minidx)]).numpy()
    return {"offset": int(vshift - int(minidx)), "min_dist": float(minval), "conf": float(torch.median(mdist) - minval),
            "curve": [float(x) for x in mdist], "frame_conf": [float(x) for x in medfilt(fconf, kernel_size=9)],
            "n": int(D.shape[0])}


class SyncNetScorer:
    """Holds the network; embeds (face crops, audio) pairs and scores them."""

    def __init__(self, weights=None, device="cpu", vshift: int = VSHIFT, model: SyncNetS | None = None):
        """weights: the published syncnet_v2.model. `model` injects an already built network (CPU tests only)."""
        self.device = torch.device(device)
        if model is None:
            if weights is None:
                raise ValueError("SyncNetScorer needs the published weights (or an injected model)")
            model = load_syncnet(weights, self.device)
        self.model = model.to(self.device).eval()
        self.vshift = int(vshift)

    def embed(self, crops_bgr, audio16k_i16):
        """-> (video embeddings, audio embeddings) for one clip (equal length)."""
        n = n_windows_for(len(crops_bgr), len(audio16k_i16))
        return (embed_video(self.model, crops_bgr, n, self.device),
                embed_audio(self.model, mfcc(audio16k_i16), n, self.device))

    def video_embed(self, crops_bgr, n_windows: int) -> torch.Tensor:
        return embed_video(self.model, crops_bgr, n_windows, self.device)

    def audio_embed(self, audio16k_i16, n_windows: int) -> torch.Tensor:
        return embed_audio(self.model, mfcc(audio16k_i16), n_windows, self.device)

    def score(self, im_feat, aud_feat) -> dict:
        return sync_scores(im_feat, aud_feat, self.vshift)


# ---------------------------------------------------------------- files (the authors' example, calibration)

def find_ffmpeg() -> str | None:
    ff = shutil.which("ffmpeg")
    if ff:
        return ff
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:                                                    # noqa: BLE001
        return None


def load_av_file(path, ffmpeg: str | None = None):
    """video file -> (frames uint8 RGB [N,H,W,3], audio int16-valued float64 at 16 kHz, fps). Frames are decoded by cv2,
    the audio by ffmpeg (mono, 16 kHz, pcm_s16le: the reference's own conversion)."""
    import cv2
    from scipy.io import wavfile
    ffmpeg = ffmpeg or find_ffmpeg()
    if not ffmpeg:
        raise RuntimeError("ffmpeg is needed to read the audio of a video file")
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS)
    frames = []
    while True:
        ok, im = cap.read()
        if not ok:
            break
        frames.append(im[..., ::-1])
    cap.release()
    if not frames:
        raise RuntimeError(f"no video frames could be read from {path}")
    with tempfile.TemporaryDirectory() as td:
        wav = Path(td) / "a.wav"
        r = subprocess.run([ffmpeg, "-y", "-loglevel", "error", "-i", str(path), "-async", "1", "-ac", "1", "-vn",
                            "-acodec", "pcm_s16le", "-ar", str(AUDIO_SR), str(wav)], capture_output=True, text=True)
        if r.returncode != 0 or not wav.exists():
            raise RuntimeError(f"ffmpeg could not extract the audio of {path}: {r.stderr[-300:]}")
        _sr, audio = wavfile.read(str(wav))
    return np.ascontiguousarray(np.stack(frames)), audio.astype(np.float64), float(fps)

