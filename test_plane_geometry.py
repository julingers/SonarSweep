"""Run with: python3 -m unittest test_plane_geometry"""
import math
import unittest

import torch

from models.inverse_warp import (
    transform_cam_grid_to_sonar_coords,
    transform_cam_pixel_to_sonar_coords,
)
from models.plane_geometry import sonar_plane_normal
from models.recover_depth import compute_depth_norm_from_plane


class PlaneGeometryTest(unittest.TestCase):
    def test_non_45_degree_plane_intersections(self):
        K = torch.tensor([[100., 0., 1.], [0., 100., 1.], [0., 0., 1.]])
        T = torch.eye(4)
        v, u = torch.meshgrid(torch.arange(3), torch.arange(4), indexing="ij")
        rx, ry = (u - 1.) / 100., (v - 1.) / 100.
        for degrees in (20, 45, 70):
            with self.subTest(degrees=degrees):
                alpha = torch.tensor(math.radians(degrees))
                # Independent analytic intersection for identity extrinsics.
                z = 2. * math.sin(alpha.item()) / (
                    ry * math.sin(alpha.item()) + math.cos(alpha.item())
                )
                expected_range = torch.sqrt((z * rx) ** 2 + z ** 2)
                expected_bearing = torch.rad2deg(torch.atan(rx))
                mapped_range, mapped_bearing = transform_cam_grid_to_sonar_coords(
                    (3, 4), K[None], T[None], torch.tensor(2.),
                    10., 60., (100, 120), alpha,
                )
                torch.testing.assert_close(mapped_range[0], expected_range * 10)
                torch.testing.assert_close(mapped_bearing[0], (expected_bearing + 30) * 2)
                scalar = transform_cam_pixel_to_sonar_coords(
                    (3, 2), K, T, torch.tensor(2.), 10., 60., (100, 120), alpha,
                )
                self.assertAlmostEqual(scalar[0], mapped_range[0, 2, 3].item(), places=4)
                self.assertAlmostEqual(scalar[1], mapped_bearing[0, 2, 3].item(), places=4)
                radial = compute_depth_norm_from_plane(
                    torch.full((1, 1, 3, 4), 2.), K[None], T[None],
                    sonar_plane_normal(alpha).reshape(1, 3, 1), alpha,
                )
                expected_radial = z * torch.sqrt(rx ** 2 + ry ** 2 + 1)
                torch.testing.assert_close(radial[0, 0], expected_radial)


if __name__ == "__main__":
    unittest.main()
