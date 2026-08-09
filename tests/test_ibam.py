from __future__ import annotations

import unittest

import torch

from ibkd import IBAM


class IBAMTest(unittest.TestCase):
    def test_forward_preserves_stage_grids(self) -> None:
        torch.manual_seed(7)
        model = IBAM(
            student_channels=12,
            teacher_channels=(4, 8, 12),
            num_student_blocks=3,
            num_heads=4,
            grid_resize_mode="teacher",
        ).eval()
        student = [torch.randn(1, 12, 4, 4) for _ in range(3)]
        teacher = [
            torch.randn(1, 4, 8, 8),
            torch.randn(1, 8, 4, 4),
            torch.randn(1, 12, 2, 2),
        ]

        with torch.no_grad():
            alignment_loss, fusion_loss, aligned, fused, targets = model(
                student, teacher
            )

        self.assertTrue(torch.isfinite(alignment_loss))
        self.assertTrue(torch.isfinite(fusion_loss))
        expected_grids = [(8, 8), (4, 4), (2, 2)]
        self.assertEqual([tuple(x.shape[-2:]) for x in aligned], expected_grids)
        self.assertEqual([tuple(x.shape[-2:]) for x in fused], expected_grids)
        self.assertEqual([tuple(x.shape[-2:]) for x in targets], expected_grids)


if __name__ == "__main__":
    unittest.main()
