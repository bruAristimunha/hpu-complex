"""A QR loss that can be compared across valid CPU and HPU factorizations."""
import torch


def qr_factor_loss(matrix):
    q, r = torch.linalg.qr(matrix)
    # Multiplying each Q column by its R diagonal cancels the arbitrary column phase.
    weighted_q = q * r.diagonal(dim1=-2, dim2=-1).unsqueeze(-2)
    return weighted_q.real.sum() + r[..., :2, :].abs().sum()
