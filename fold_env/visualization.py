"""Newton-only presentation settings; never modify the simulation model."""

import numpy as np
import warp as wp

# Shared paper material for Newton previews and recorded rollouts.
PAPER_COLOR = (0.94, 0.52, 0.66)


def configure_viewer(viewer, device, renderer_type="gl"):
    viewer.set_camera(pos=(0.58, -0.76, 0.72), pitch=-33, yaw=128)
    if renderer_type == "gl":
        configure_gl_lighting(viewer.renderer)
    # Deterministic fine stone grain and 60 cm tile joints, authored in metres.
    # Procedural texture is display-only; no geometry/noise enters physics.
    n = 1536
    y, x = np.mgrid[:n, :n] / n * 6.0
    rng = np.random.default_rng(17)
    grain = rng.normal(0, 1.5, (n, n))
    broad = 1.5 * np.sin(x * 9 + np.sin(y * 7)) * np.cos(y * 11)
    joints = ((x % 0.6 < 0.004) | (y % 0.6 < 0.004)) * 22
    base = np.array([132, 139, 149])
    texture = np.clip(base + (grain + broad - joints)[..., None], 0, 255).astype(
        np.uint8
    )
    viewer.log_mesh(
        "presentation/floor",
        points=wp.array(
            [(-3, -3, 0), (3, -3, 0), (3, 3, 0), (-3, 3, 0)],
            dtype=wp.vec3,
            device=device,
        ),
        indices=wp.array([0, 1, 2, 0, 2, 3], dtype=wp.int32, device=device),
        uvs=wp.array([(0, 0), (1, 0), (1, 1), (0, 1)], dtype=wp.vec2, device=device),
        texture=texture,
        color=(1.0, 1.0, 1.0),
        roughness=0.72,
        metallic=0.0,
    )
    if renderer_type == "gl":
        # Pinned ViewerGL does not enable the texture-weight material channel
        # automatically for ordinary log_mesh calls (only model-owned visuals).
        floor = viewer.objects["presentation/floor"]
        floor.material = (0.72, 0.0, 0.0, 1.0)


def configure_gl_lighting(renderer):
    renderer.draw_sky = True
    renderer.draw_shadows = True
    renderer.sky_upper = (0.62, 0.68, 0.76)
    renderer.sky_lower = (0.32, 0.36, 0.42)
    renderer.ambient_sky = (0.55, 0.58, 0.64)
    renderer.ambient_ground = (0.18, 0.17, 0.16)
    renderer.exposure = 1.05
    renderer.shadow_extents = 2.0
    renderer.shadow_radius = 5.0
    renderer.specular_scale = 0.65
    renderer.spotlight_enabled = False
