import unittest

import numpy as np
import torch

from lumivox_ttslab._rvc_bridge import Bridge, inputs


class AlignmentTest(unittest.TestCase):
    @torch.inference_mode()
    def test_attention_ignores_padded_frames(self):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(42)
            model = Bridge(width=64, attention=True).eval()
            short = inputs(torch.randn(39, 192))
            long = inputs(torch.randn(135, 192))
            batch = torch.stack((long.clone(), long))
            batch[0, : len(short)] = short
            valid = torch.arange(len(long))[None] < torch.tensor([len(short), len(long)])[:, None]
            separate = model(short[None], valid[:1, : len(short)])
            together = model(batch, valid)
            for expected, actual in zip(separate, together):
                torch.testing.assert_close(actual[:1, : len(short)], expected, atol=1e-5, rtol=1e-5)

    def test_reflection_matches_audio_padding(self):
        for size in (39, 80, 135):
            samples = 200 * size
            length = (samples + 32000 - 400) // 320 + 1
            frames = inputs(torch.arange(size).float()[:, None])
            origins = np.arange(length) * 320
            padded = np.pad(np.arange(samples), 16000, mode="reflect")
            for i, offset in enumerate((40, 200)):
                expected = np.interp(padded[origins + offset], 100 + np.arange(size) * 200, np.arange(size))
                np.testing.assert_allclose(frames[:, i], expected, atol=1e-5)
            centers = origins + 200
            np.testing.assert_array_equal(frames[:, 2], (centers >= 16000) & (centers < samples + 16000))
