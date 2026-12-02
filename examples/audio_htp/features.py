"""Audio feature boundaries shared by the CPU and HTP examples."""
from functools import lru_cache
from math import gcd

import numpy as np


def read_audio(path):
    import soundfile as sf

    samples, rate = sf.read(path, dtype="float32")
    if samples.ndim == 2:
        samples = samples.mean(axis=1)
    if rate != 16000:
        from scipy.signal import resample_poly

        divisor = gcd(rate, 16000)
        samples = resample_poly(samples, 16000 // divisor, rate // divisor)
    return samples


@lru_cache(maxsize=1)
def whisper_filters():
    # Slaney's mel scale is linear below 1 kHz and logarithmic above it.
    upper = 15 + 27 * np.log(8) / np.log(6.4)
    mels = np.linspace(0, upper, 82)
    hz = np.where(mels < 15, mels * 200 / 3, 1000 * np.exp((mels - 15) * np.log(6.4) / 27))
    bins = np.fft.rfftfreq(400, d=1 / 16000)
    left = (bins - hz[:-2, None]) / np.diff(hz)[:-1, None]
    right = (hz[2:, None] - bins) / np.diff(hz)[1:, None]
    return np.maximum(0, np.minimum(left, right)) * (2 / (hz[2:] - hz[:-2]))[:, None]


def smart_turn_features(samples):
    audio = np.asarray(samples, dtype=np.float32)[-128000:]
    audio = np.pad(audio, (128000 - audio.size, 0))
    audio = (audio - audio.mean()) / np.sqrt(audio.var() + 1e-7)
    padded = np.pad(audio.astype(np.float64), 200, mode="reflect")
    frames = np.lib.stride_tricks.sliding_window_view(padded, 400)[::160][:-1]
    fft = np.fft.rfft(frames * np.hanning(401)[:-1], axis=1)
    log_mel = np.log10(np.maximum(whisper_filters() @ (np.abs(fft) ** 2).T, 1e-10))
    return ((np.maximum(log_mel, log_mel.max() - 8) + 4) / 4).astype(np.float32)[None]


def zipformer_features(samples):
    import kaldi_native_fbank as knf

    options = knf.FbankOptions()
    options.frame_opts.samp_freq = 16000
    options.frame_opts.dither = 0
    options.frame_opts.snip_edges = False
    options.mel_opts.num_bins = 80
    extractor = knf.OnlineFbank(options)
    # Allow the encoder's right context to flush the end of the recording.
    extractor.accept_waveform(16000, np.pad(samples, (0, 6400)).tolist())
    extractor.input_finished()
    return np.asarray([extractor.get_frame(i) for i in range(extractor.num_frames_ready)], dtype=np.float32)
