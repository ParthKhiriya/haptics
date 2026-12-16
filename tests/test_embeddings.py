"""Unit tests for embeddings.py helpers (no model download needed)."""
import numpy as np

from haptics.embeddings import ast_real_token_mask


def test_ast_mask_selects_patches_inside_the_real_second():
    # 1 s at 16 kHz -> 98 fbank frames; patches of 16 frames every 10 -> columns 0..8 lie inside
    m = ast_real_token_mask(98, f_dim=12, t_dim=101)
    assert m.shape == (12 * 101,) and m.sum() == 12 * 9
    grid = m.reshape(12, 101)                    # token index = f * t_dim + t
    assert grid[:, :9].all() and not grid[:, 9:].any()


def test_ast_mask_keeps_at_least_one_column():
    assert ast_real_token_mask(5, f_dim=2, t_dim=10).reshape(2, 10)[:, 0].all()
