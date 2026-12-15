"""
Unit tests for Exact Spherical Inverse Plane Sweeping (Route B).
Run with: python3 -m unittest test_exact_spherical_route_b
"""

import math
import unittest

import numpy as np
import torch

from models.exact_spherical_warper import (
    ExactSphericalWarper,
    build_candidate_planes,
    extrinsics_cs_to_sc,
)
from models.PSNet_route_b import PSNetRouteB


class ExactSphericalRouteBTest(unittest.TestCase):
    def test_exact_spherical_projection_zero_approx_error(self):
        """Verify spherical range d = sqrt(X^2 + Y^2 + Z^2) and 1/cos(phi) fan stretch have zero cos(phi)=1 error."""
        K_c = torch.tensor([[[160.0, 0.0, 160.0], [0.0, 160.0, 120.0], [0.0, 0.0, 1.0]]])
        T_cs = torch.eye(4).unsqueeze(0)
        R_sc, t_sc = extrinsics_cs_to_sc(T_cs)

        # Fronto-parallel plane Z_s = 3.0m
        n_s, d_planes = build_candidate_planes(torch.tensor([3.0]), 0.0, "fronto_parallel")
        warper = ExactSphericalWarper(d_max=5.0, hfov_deg=60.0, vfov_deg=40.0, projection_mode="spherical", sonar_mode="polar")

        grid, mask, geo_prior, z_planes, _ = warper._compute_geometry(
            1, (1000, 150), (240, 320), K_c, R_sc, t_sc, n_s, d_planes, None, None, torch.device("cpu"), torch.float32
        )
        # Check pixel (u=160, v=120 + 160*tan(15 deg)) -> X_s=0, Z_s=3.0, phi=+15 deg
        v_target = int(round(120.0 + 160.0 * math.tan(math.radians(15.0))))
        u_target = 160
        Y_expected = 3.0 * (v_target - 120.0) / 160.0
        d_expected = math.sqrt(Y_expected**2 + 3.0**2)
        v_px_expected = 1000.0 * (d_expected / 5.0)

        grid_hw = grid.reshape(240, 320, 2)
        v_px_actual = (grid_hw[v_target, u_target, 1].item() + 1.0) * 0.5 * 999.0
        self.assertAlmostEqual(v_px_actual, v_px_expected, places=3)
        self.assertEqual(mask[0, 0, 0, v_target, u_target].item(), 1.0)

        # Verify orthographic mode underestimates range by d*(1 - cos(phi)) > 15 px (~78 mm) at 15 deg!
        warper_ortho = ExactSphericalWarper(d_max=5.0, hfov_deg=60.0, vfov_deg=40.0, projection_mode="orthographic", sonar_mode="polar")
        grid_ort, _, _, _, _ = warper_ortho._compute_geometry(
            1, (1000, 150), (240, 320), K_c, R_sc, t_sc, n_s, d_planes, None, None, torch.device("cpu"), torch.float32
        )
        v_px_ortho = (grid_ort.reshape(240, 320, 2)[v_target, u_target, 1].item() + 1.0) * 0.5 * 999.0
        self.assertGreater(v_px_expected - v_px_ortho, 15.0)

    def test_fronto_parallel_and_hybrid_planes_differentiable(self):
        """Verify no NaNs or singularities for fronto-parallel (alpha_doc=90 deg) and hybrid plane families."""
        for family in ("legacy_tilted", "fronto_parallel", "hybrid_hv"):
            with self.subTest(family=family):
                model = PSNetRouteB(
                    nlabel=12, mindepth=0.5, label_factor=1.15,
                    vfov_deg=30.0, plane_family=family, use_geo_prior=True,
                )
                model.train()
                cam = torch.randn(2, 1, 64, 128, requires_grad=True)
                son = torch.randn(2, 1, 128, 64, requires_grad=True)
                K = torch.tensor([[100.0, 0.0, 64.0], [0.0, 100.0, 32.0], [0.0, 0.0, 1.0]]).unsqueeze(0).expand(2, -1, -1).clone()
                T = torch.eye(4).unsqueeze(0).expand(2, -1, -1).clone()
                d0, d1 = model(cam, son, K, T)
                loss = d0.mean() + d1.mean()
                loss.backward()
                self.assertFalse(torch.isnan(d1).any())
                self.assertFalse(torch.isnan(cam.grad).any())
                self.assertFalse(torch.isnan(son.grad).any())

    def test_cache_invalidation_on_extrinsics_change(self):
        """Verify enable_cache=True automatically recomputes geometry when T_cs changes across trajectories."""
        warper = ExactSphericalWarper(enable_cache=True)
        son = torch.ones(1, 4, 64, 64)
        K = torch.tensor([[[80.0, 0.0, 32.0], [0.0, 80.0, 16.0], [0.0, 0.0, 1.0]]])
        n_s, d_p = build_candidate_planes(torch.tensor([2.0, 3.0]), 0.0, "fronto_parallel")

        T1 = torch.eye(4).unsqueeze(0)
        T1[0, 0, 3] = -0.20
        R1, t1 = extrinsics_cs_to_sc(T1)
        _, _, z1, _ = warper(son, K, R1, t1, n_s, d_p, (32, 64))
        calib_first = warper._cached_calib[2].clone()

        T2 = torch.eye(4).unsqueeze(0)
        T2[0, 0, 3] = +0.10
        R2, t2 = extrinsics_cs_to_sc(T2)
        _, _, z2, _ = warper(son, K, R2, t2, n_s, d_p, (32, 64))
        calib_second = warper._cached_calib[2].clone()

        self.assertFalse(torch.allclose(calib_first, calib_second))


if __name__ == "__main__":
    unittest.main()
