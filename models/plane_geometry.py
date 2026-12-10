import torch


def sonar_plane_normal(alpha):
    """Unit normal [..., 3]; alpha is measured from +z toward +y.

    Candidate planes satisfy n_s.T @ P_s = d * sin(alpha).
    """
    return torch.stack((torch.zeros_like(alpha), torch.sin(alpha), torch.cos(alpha)), dim=-1)
