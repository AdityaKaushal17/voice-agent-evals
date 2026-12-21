"""Capture far-end speech intervals in the caller's clock domain."""

import asyncio
import time
import wave
from contextlib import aclosing
from pathlib import Path

import numpy as np
from livekit import rtc


def mix_noise(frame: rtc.AudioFrame, rng: np.random.Generator, snr_db: float) -> rtc.AudioFrame:
    signal = np.frombuffer(frame.data, dtype=np.int16).astype(float)
    frequencies = np.arange(len(signal) // 2 + 1).clip(1)
    spectrum = np.fft.rfft(rng.normal(size=len(signal))) / np.sqrt(frequencies)
    noise = np.fft.irfft(spectrum, n=len(signal))
    rms = np.sqrt(np.mean(signal**2))
    gain = rms / (max(np.sqrt(np.mean(noise**2)), 1e-9) * 10 ** (snr_db / 20))
    data = np.clip(signal + noise * gain, -32768, 32767).astype(np.int16)
    return rtc.AudioFrame(
        data.tobytes(), frame.sample_rate, frame.num_channels, frame.samples_per_channel
    )


class Listener:
    def __init__(self, trail):
        self.trail = trail
        self.segments = asyncio.Queue()
        self.started = asyncio.Event()
        self.last_voiced = 0.0

    async def receive(self, track):
        async with aclosing(rtc.AudioStream(track, sample_rate=16000, num_channels=1)) as stream:
            frames = []
            start = 0.0
            iterator = stream.__aiter__()
            # DTX may stop sending frames during silence. Keep the pending read alive.
            pending = asyncio.ensure_future(anext(iterator))
            try:
                while True:
                    done, _ = await asyncio.wait({pending}, timeout=0.1)
                    now = time.time()
                    if done:
                        try:
                            frame = pending.result().frame
                        except StopAsyncIteration:
                            break
                        pending = asyncio.ensure_future(anext(iterator))
                        samples = np.frombuffer(frame.data, dtype=np.int16).astype(float)
                        voiced = np.mean(samples**2) > 150**2
                        if voiced:
                            if not frames:
                                start = now
                                self.trail.append(("agent_audio_start", now))
                                self.started.set()
                            self.last_voiced = now
                        if voiced or frames:
                            frames.append(frame)
                    if frames and now - self.last_voiced >= 0.75:
                        self.trail.append(("agent_audio_stop", self.last_voiced))
                        await self.segments.put((start, self.last_voiced, frames))
                        frames = []
            finally:
                pending.cancel()
                await asyncio.gather(pending, return_exceptions=True)
                if frames:
                    await self.segments.put((start, self.last_voiced, frames))


def write_wav(path, frames) -> None:
    """Write int16 mono audio frames to a WAV file. Diagnostic capture only (synthetic caller)."""
    if not frames:
        return
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(frames[0].sample_rate)
        for frame in frames:
            wav.writeframes(bytes(frame.data))
