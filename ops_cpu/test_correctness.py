"""Run from the IET root with python -m ops_cpu.test_correctness."""
import unittest

import torch

from basicsr.archs.iet_arch import get_local_indices
from ops_cpu import iet_cpu


class TestCPUAttention(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(100)

    @torch.no_grad()
    def test_neighborhood_and_pruning(self):
        # Non-divisible dimensions exercise every dilation phase at the borders.
        h, w = 16, 19
        n = h * w
        local = get_local_indices(h, w, 3, 1, 'cpu').long()
        sparse = get_local_indices(h, w, 5, 3, 'cpu').long()
        mask = (sparse[..., None] == local[:, None, :]).any(-1)
        ids = torch.cat((local, sparse), dim=1)
        bias = torch.randn(1, 9)
        for d in (18, 20, 40):
            qkv = torch.randn(3, 2, n, d) * 0.4
            q, k, v = qkv
            logits = (q[:, :, None] * k[:, ids]).sum(-1)
            logits.view(2, h, w, -1)[:, 1:-1, 1:-1, :9] += bias
            logits[..., 9:].masked_fill_(mask, -torch.inf)
            expected = logits.softmax(-1)
            out, saved, idx = iet_cpu.attention(qkv, None, None, bias, 1, h, w, 3, 5, 3, 34, 1e-20)
            self.assertIsNone(idx)
            self.assertEqual(saved.dtype, torch.float16)
            torch.testing.assert_close(out, (expected[..., None] * v[:, ids]).sum(2))
            torch.testing.assert_close(saved.float() / 32768, expected, rtol=6e-4, atol=1e-7)

            combined = expected * (saved.float() / 32768) + 1e-20
            combined /= combined.sum(-1, keepdim=True) + 1e-20
            out, prob, idx = iet_cpu.attention(qkv, None, saved, bias, 1, h, w, 3, 5, 3, 11, 1e-20)
            torch.testing.assert_close(prob.sort(-1).values, combined.topk(11).values.flip(-1))
            rows = torch.arange(2)[:, None, None]
            torch.testing.assert_close(out, (prob[..., None] * v[rows, idx]).sum(2))

    @torch.no_grad()
    def test_sparse_cascade(self):
        n = 144
        qkv = torch.randn(3, 2, n, 40)
        q, k, v = qkv
        idx = torch.randint(0, n, (2, n, 21), dtype=torch.int32)
        idx[..., -2:] = -1
        prev = torch.rand(idx.shape)
        rows = torch.arange(2)[:, None, None]
        logits = (q[:, :, None] * k[rows, idx.clamp_min(0)]).sum(-1)
        prob = logits.masked_fill(idx < 0, -torch.inf).softmax(-1) * prev + 1e-20
        prob /= prob.sum(-1, keepdim=True) + 1e-20
        ref = (prob.masked_fill(idx < 0, 0)[..., None] * v[rows, idx.clamp_min(0)]).sum(2)
        out, weights, ids = iet_cpu.attention(qkv, idx, prev, None, 1, 12, 12, 3, 5, 2, 21, 1e-20)
        self.assertEqual(weights.data_ptr(), prev.data_ptr())
        self.assertEqual(idx.data_ptr(), ids.data_ptr())
        torch.testing.assert_close(weights, prob)
        torch.testing.assert_close(out, ref)

    def test_propagation(self):
        for n in (49, 65537):
            direct = torch.randint(0, n, (2, n, 6), dtype=torch.int32)
            direct[..., 0] = -1
            direct[..., 1] = n-1
            ranked = torch.randint(0, n, (2, n, 4), dtype=torch.int32)
            ranked[0, 0, :] = 0
            candidates = iet_cpu.propagate(direct, ranked, 2, 12)
            for batch in range(2):
                for i in (0, 1, n//2, n-1):
                    second = ranked[batch, ranked[batch, i], :2].flatten()
                    unique = torch.cat([direct[batch, i], second]).unique(sorted=True)[:12]
                    expected = torch.full((12,), -1, dtype=torch.int32)
                    expected[:len(unique)] = unique
                    torch.testing.assert_close(candidates[batch, i], expected)


if __name__ == '__main__':
    unittest.main()
