"""Compare fresh renders of the golden scenes with the recorded PNG goldens.

Tests skip cleanly when there is no GPU adapter, a required external tool is
missing, or the golden PNG has not been generated yet.
"""

from __future__ import annotations

import sys
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

TESTS = Path(__file__).parent
for entry in (TESTS, TESTS / "tools"):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

import numpy as np

import golden_scenes
import parity
from golden_scenes import GOLDEN_SCENES
from make_goldens import GOLDENS, render_golden, scene_available

from phanimlib import *
from phanimlib.renderer.pbr_quality import VoxelVolume

HAS_GPU = parity.gpu_available()


class ChangingSettingsScene(ThreeDScene):
    """Changes what a state holds besides its mobjects, and in which mobjects are drawn."""

    def construct(self):
        camera = self.camera
        sky = Skybox(golden_scenes.checker_image())
        ball = Sphere(radius=0.8, resolution=(16, 8)).set_pbr(roughness=0.3)
        label = Text("label").to_corner(UL).fix_in_frame()
        picture = ImageMobject(golden_scenes.checker_image()).set_height(1).shift(2 * RIGHT)
        dots = DotCloud([LEFT, 2 * LEFT, 2 * LEFT + UP]).set_color(RED)
        glow = Bloom(intensity=0.2)
        self.add(sky, ball, label, picture, dots)
        self.wait(0.1)
        camera.add_post_processing_effect(glow)
        self.play(
            ball.animate.shift(UP).set_color(GREEN),
            sky.animate.set_opacity(0.2),
            picture.animate.set_opacity(0.3),
            self.frame.animate.reorient(40, 60).set_height(6),
            run_time=0.3,
        )
        self.camera.light_source.move_to(5 * LEFT + 2 * OUT)
        glow.intensity = 1.5
        self.camera.exposure = 1.6
        camera.add_post_processing_effect(Posterize(levels=5))
        self.remove(dots)
        self.add(Square().set_fill(BLUE, 0.5).set_stroke(WHITE, 6))
        self.wait(0.2)


class VoxelLightScene(golden_scenes.PBRQualityGolden):
    """No golden scene has light which bounces between voxels."""

    def construct(self):
        self.camera._voxel_volume = VoxelVolume(center=(0, 0, 0), size=8.0)
        super().construct()


class MorphingSurfacesScene(ThreeDScene):
    """Grids which become lists of triangles on their way to another shape."""

    def construct(self):
        self.frame.reorient(35, 60).set_height(6)
        ball, cube = Sphere(resolution=(16, 8)).shift(2 * LEFT), Cube().shift(2 * RIGHT)
        self.add(ball, cube)
        self.wait(0.1)
        self.play(
            Transform(ball, Prism(color=RED).move_to(ball)),
            Transform(cube, Torus(resolution=(16, 8)).move_to(cube)),
            run_time=0.3,
        )


def moving(golden_class: type) -> type:
    """The golden scene with an animation of everything in it at the end."""
    class MovingScene(golden_class):
        def construct(self):
            super().construct()
            mobjects = [mob for mob in self.mobjects if mob is not self.frame]
            self.play(
                *(mob.animate.shift(0.3 * UP) for mob in mobjects),
                self.frame.animate.increment_theta(0.2),
                run_time=0.3,
            )
    return MovingScene


@unittest.skipUnless(HAS_GPU, "no GPU adapter available")
class GoldenRenderTests(unittest.TestCase):
    def test_golden_scenes_match(self):
        with (
            tempfile.TemporaryDirectory() as temporary,
            ThreadPoolExecutor(max_workers=8) as pool,
        ):
            # Most scenes render in a CLI process of their own, so they can run
            # side by side; seek scenes render in this process, one at a time.
            renders = {
                spec["name"]: pool.submit(render_golden, spec, Path(temporary))
                for spec in GOLDEN_SCENES
                if spec.get("kind") != "seek" and scene_available(spec)
            }
            for spec in GOLDEN_SCENES:
                name = spec["name"]
                with self.subTest(scene=name):
                    if not scene_available(spec):
                        self.skipTest(f"missing {', '.join(spec['requires'])}")
                    golden_path = GOLDENS / f"{name}.png"
                    if not golden_path.exists():
                        self.skipTest(f"golden PNG not recorded: {golden_path}")
                    if name in renders:
                        rendered = renders[name].result()
                    else:
                        rendered = render_golden(spec, Path(temporary))
                    self.assertIsNotNone(rendered)
                    ok, report = parity.frames_close(
                        parity.load_image(golden_path),
                        parity.load_image(rendered),
                        **spec.get("tolerances", {}),
                    )
                    self.assertTrue(
                        ok,
                        f"{name} differs from golden: {report}\nIf the change is "
                        "deliberate, look at the new image and record it with: uv run "
                        f"python tests/tools/make_goldens.py --only {name}",
                    )

    def test_recorded_states_look_like_restored_ones(self):
        scenes = {
            spec["name"]: moving(getattr(golden_scenes, spec["name"]))
            for spec in GOLDEN_SCENES if scene_available(spec)
        }
        scenes["VoxelLightScene"] = moving(VoxelLightScene)
        scenes["ChangingSettingsScene"] = ChangingSettingsScene
        scenes["MorphingSurfacesScene"] = MorphingSurfacesScene

        def pixels(camera, capture, *args):
            camera.reset_history()
            capture(*args)
            return np.frombuffer(camera.get_frame_bytes(), np.uint8).astype(int)

        for name, scene_class in scenes.items():
            with self.subTest(scene=name), parity.shared_renderer():
                scene, _ = parity.record_with_truth(
                    scene_class, resolution=(240, 136),
                )
                camera, frames = scene.camera, scene.timeline.frames
                states = [frames[index].state for index in (0, len(frames) // 2, -1)]
                restored = []
                for state in states:
                    scene.restore_state(state)
                    camera.animation_time = scene.time
                    restored.append(pixels(camera, camera.capture, *scene.mobjects))
                self.assertGreater(np.abs(restored[0] - restored[-1]).max(), 0)
                live = parity.scene_state(scene)
                for state, expected in zip(states, restored):
                    drawn = pixels(camera, camera.capture_state, state)
                    difference = np.abs(drawn - expected)
                    self.assertLessEqual(
                        difference.max(), 1,
                        f"state at {state.time}: {np.mean(difference > 1):.2%} differ",
                    )
                self.assertEqual(parity.scene_differences(live, parity.scene_state(scene)), [])
                again = pixels(camera, camera.capture, *scene.mobjects)
                self.assertLessEqual(np.abs(again - restored[-1]).max(), 1)


if __name__ == "__main__":
    unittest.main()
