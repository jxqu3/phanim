"""Feature tests for the Rust wgpu renderer.

These tests need a GPU adapter and are skipped when none is available.
"""

from __future__ import annotations

import os
import shutil
import sys
import tempfile
import unittest
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from PIL import Image

TESTS = Path(__file__).parent
for entry in (TESTS, TESTS / "tools"):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

import parity  # noqa: E402
from phanimlib import _phanim  # noqa: E402
from phanimlib import (  # noqa: E402
    BLACK,
    BLUE,
    DOWN,
    IN,
    LEFT,
    OUT,
    RIGHT,
    PI,
    RED,
    TEAL,
    UP,
    WHITE,
    YELLOW,
    Camera,
    Circle,
    Cube,
    FadeIn,
    GratingMaterial,
    ImageMobject,
    Light,
    Line,
    Mobject,
    PBRGroup,
    PBRMaterial,
    ProceduralSkybox,
    RayTracingSettings,
    ShaderStyle,
    Skybox,
    Sphere,
    Square,
    Square3D,
    Surface,
    TexturedGeometry,
    TexturedSurface,
    Torus,
    TriangularPrism,
    ThreeDScene,
    VGroup,
    VideoMobject,
    linear,
)
from phanimlib.camera.camera import FrameStream  # noqa: E402
from phanimlib.renderer.shader_source import TONE_MAPPINGS, read_shader_file  # noqa: E402
from phanimlib.utils.color import rgb_to_color  # noqa: E402
from phanimlib.renderer.texture import ImageFile, LayeredPixels  # noqa: E402
from phanimlib.mobject.types.three_d_model import (  # noqa: E402
    TriangleMeshSurface,
    neutral_texture_path,
)
from phanimlib.utils.directories import get_shader_dir  # noqa: E402
from phanimlib.renderer.postprocess import (  # noqa: E402
    Bloom,
    SSAO,
    SSGI,
    RTDenoise,
    ShaderPostProcessingEffect,
)

HAS_GPU = parity.gpu_available()


def srgb_to_linear(color):
    return np.where(color <= 0.04045, color / 12.92, ((color + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(light):
    return np.where(light <= 0.0031308, 12.92 * light, 1.055 * light ** (1 / 2.4) - 0.055)


CUSTOM_SHADER = """
#INSERT mobject_uniforms.wgsl
#INSERT frame_uniforms.wgsl
#INSERT read_data.wgsl
#INSERT project_point.wgsl
#INSERT quad_corners.wgsl
#INSERT clip_test.wgsl
#INSERT color_space.wgsl

struct VertexOutput {
    @builtin(position) position: vec4f,
    @location(0) clip_distances: vec4f,
    @location(1) color: vec4f,
}

@vertex
fn vs_main(@builtin(vertex_index) index: u32) -> VertexOutput {
    var out: VertexOutput;
    if (index >= VERTS_PER_QUAD) {
        out.position = vec4f(0.0, 0.0, 0.0, 1.0);
        out.clip_distances = vec4f(0.0);
        out.color = vec4f(0.0);
        return out;
    }
    let corner = quad_corner(index);
    let projection = project_point(read_vec3(corner, DATA_OFFSET_point));
    out.position = projection.position;
    out.clip_distances = projection.clip_distances;
    out.color = read_vec4(corner, DATA_OFFSET_rgba);
    return out;
}

@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4f {
    clip_test(in.clip_distances);
    return written_to_light(in.color);
}
"""

# Adds up the light a surface reflects when light of strength 1 comes from everywhere: red for a
# white metal and green for a white dielectric. n_dot_v goes from left to right and the roughness
# from top to bottom. The sampling does not use the shader's own distribution, so that is tested
# too. Blue is the roughness of a flat surface's highlights over its own.
FURNACE_SHADER = """
#INSERT mobject_uniforms.wgsl
#INSERT frame_uniforms.wgsl
#INSERT read_data.wgsl
#INSERT pbr.wgsl

@vertex
fn vs_main(@builtin(vertex_index) index: u32) -> @builtin(position) vec4f {
    var corners = array<vec2f, 3>(vec2f(-1.0, -1.0), vec2f(3.0, -1.0), vec2f(-1.0, 3.0));
    return vec4f(corners[min(index, 2u)], 0.0, 1.0);
}

@fragment
fn fs_main(@builtin(position) position: vec4f) -> @location(0) vec4f {
    let place = position.xy / 32.0;
    let normal = vec3f(0.0, 0.0, 1.0);
    let roughness = max(place.y, PBR_MIN_ROUGHNESS);
    let cosine = mix(0.1, 1.0, place.x);
    let view = vec3f(sqrt(1.0 - cosine * cosine), 0.0, cosine);
    let a2 = pow(roughness, 4.0);
    var metal = 0.0;
    var glossy = 0.0;
    for (var i = 0u; i < 4096u; i++) {
        let u = (f32(i) + 0.5) / 4096.0;
        let angle = f32(reverseBits(i)) * 2.3283064365e-10 * 6.28318531;
        let below = 1.0 + (a2 - 1.0) * u;
        let cos2 = (1.0 - u) / below;
        let sin2 = a2 * u / below;
        let half_dir = vec3f(vec2f(cos(angle), sin(angle)) * sqrt(sin2), sqrt(cos2));
        let v_dot_h = dot(view, half_dir);
        let light = reflect(-view, half_dir);
        if (v_dot_h <= 0.0 || light.z <= 0.0) { continue; }
        let spread = cos2 * a2 + sin2;
        let density = a2 / (PBR_PI * spread * spread) * half_dir.z / (4.0 * v_dot_h);
        let share = light.z / density / 4096.0;
        metal += share * pbr_brdf_terms(
            vec3f(1.0), 1.0, roughness, vec3f(1.0), normal, view, light, light.z,
        ).specular.r;
        glossy += share * pbr_brdf_terms(
            vec3f(1.0), 0.0, roughness, vec3f(0.04), normal, view, light, light.z,
        ).specular.r;
    }
    let diffuse = pbr_brdf_terms(
        vec3f(1.0), 0.0, roughness, vec3f(0.04), normal, view, normal, 1.0,
    ).diffuse.r * PBR_PI;
    let widened = pbr_highlight_roughness(normal, roughness) / roughness;
    return vec4f(0.5 * vec3f(metal, glossy + diffuse, widened), 1.0);
}
"""


class CustomQuad(Mobject):
    shader_file = ""
    verts_per_record = 6
    data_dtype = np.dtype([
        ("point", np.float32, (3,)),
        ("rgba", np.float32, (4,)),
    ])

    def init_data(self) -> None:
        super().init_data(length=4)
        self.data["point"] = [
            [-1.0, 1.0, 0.0],
            [-1.0, -1.0, 0.0],
            [1.0, 1.0, 0.0],
            [1.0, -1.0, 0.0],
        ]
        self.data["rgba"] = (1.0, 0.2, 0.1, 1.0)

    def init_points(self) -> None:
        pass

    def init_colors(self) -> None:
        pass


class UniquePixels(LayeredPixels):
    """Single-layer pixels drawn as an ordinary 2D image."""

    def kind(self) -> str:
        return "2d"


class UniqueImage(ImageMobject):
    """Image mobject holding pixels which are never shared or evicted with a key prefix."""

    def init_texture(self, filename: str) -> UniquePixels:
        self.image_path = str(filename)
        self.image = Image.open(self.image_path)
        pixels = np.asarray(self.image.convert("RGBA"), dtype=np.uint8)
        return UniquePixels(pixels)


class FractalDescriptorTests(unittest.TestCase):
    def test_plane_fractal_declares_total_vertex_count(self):
        from phanimlib import ComplexPlane, MandelbrotFractal
        from phanimlib.renderer.drawing import Drawing

        class FewerVertices(MandelbrotFractal):
            vertices = 3

        plane = ComplexPlane(x_range=(-1, 1, 1), y_range=(-1, 1, 1))
        fractal = MandelbrotFractal(plane)
        self.assertEqual(fractal.verts_per_record, 6)
        self.assertEqual(fractal.vertices, 6)
        self.assertEqual(len(fractal.data), 4)
        self.assertEqual(Drawing.key(fractal)[6], 6)
        self.assertNotEqual(Drawing.key(fractal), Drawing.key(FewerVertices(plane)))


class TriangularPrismTests(unittest.TestCase):
    def test_triangular_prism_is_a_triangle_list_surface(self):
        from phanimlib import TriangularPrism

        prism = TriangularPrism(width=2.0, height=3.0, depth=4.0)
        self.assertEqual(prism.get_resolution(), (0, 0))
        self.assertEqual(prism.verts_per_record, 1)
        # 8 triangles (2 caps + 3 quads split in two), 3 vertices each.
        self.assertEqual(len(prism.data), 24)
        box = prism.get_bounding_box()
        np.testing.assert_allclose(
            box[2] - box[0], [2.0, 4.0, 3.0], atol=1e-5
        )


class TexturedSurfaceTests(unittest.TestCase):
    def make_texture(self, directory: Path) -> str:
        path = directory / "texture.png"
        pixels = np.zeros((4, 4, 3), dtype=np.uint8)
        pixels[..., 0] = 180
        Image.fromarray(pixels).save(path)
        return str(path)

    def test_textured_geometry_constructs_from_a_mesh(self):
        import trimesh

        with tempfile.TemporaryDirectory() as temporary:
            texture = self.make_texture(Path(temporary))
            mesh = trimesh.Trimesh(
                vertices=[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
                faces=[[0, 1, 2]],
            )
            mesh.visual = trimesh.visual.TextureVisuals(
                uv=np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
            )
            geometry = TexturedGeometry(mesh, texture)

        self.assertEqual(geometry.get_resolution(), (0, 0))
        self.assertEqual(geometry.closed_axes, (False, False))
        self.assertEqual(len(geometry.data), 3)
        np.testing.assert_allclose(
            geometry.data["im_coords"],
            [[0.0, 1.0], [1.0, 1.0], [0.0, 0.0]],
        )

    def test_textured_surface_partial_updates_image_coords(self):
        with tempfile.TemporaryDirectory() as temporary:
            texture = self.make_texture(Path(temporary))
            surface = Surface(resolution=(9, 7))
            textured = TexturedSurface(surface, texture)
            partial = textured.copy()
            partial.pointwise_become_partial(textured, 0.25, 0.75, axis=0)
            whole = textured.copy()
            whole.pointwise_become_partial(textured, 0.0, 1.0, axis=0)

        self.assertEqual(len(partial.data), len(textured.data))
        self.assertFalse(
            np.allclose(partial.data["im_coords"], textured.data["im_coords"])
        )
        np.testing.assert_allclose(
            whole.data["im_coords"], textured.data["im_coords"]
        )

    @unittest.skipUnless(HAS_GPU, "no GPU adapter available")
    def test_far_surfaces_average_their_texels(self):
        # Lines one texel wide, many of them within each pixel
        lines = np.zeros((512, 512, 3), dtype=np.uint8)
        lines[:, ::2] = 255
        with tempfile.TemporaryDirectory() as temporary:
            path = str(Path(temporary) / "lines.png")
            Image.fromarray(lines).save(path)
            camera = Camera(resolution=(160, 90))
            floor = TexturedSurface(Square3D(side_length=6, resolution=(2, 2)), path)
            floor.set_shading(0, 0, 0)

            def contrast():
                return frame(camera, floor)[30:60, 60:100].std()

            # An image has no smaller levels, so its texture gets them afterwards
            frame(camera, ImageMobject(path))
            self.assertLess(contrast(), 3)
            floor.set_texture_filter("nearest")
            self.assertGreater(contrast(), 30)


def frame(camera: Camera, *mobjects: Mobject) -> np.ndarray:
    camera.capture(*mobjects)
    return np.asarray(camera.get_image().convert("RGB"), dtype=np.int16).copy()


class Sink:
    def __init__(self):
        self.frames: list[bytes] = []

    def write(self, data) -> None:
        self.frames.append(bytes(data))


@unittest.skipUnless(HAS_GPU, "no GPU adapter available")
class RustRendererTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.enterClassContext(parity.shared_renderer())

    def test_bundling_and_merging_match_plain_drawing(self):
        def render_scene(bundle: bool, together: bool) -> np.ndarray:
            camera = Camera(
                resolution=(64, 48),
                bundle_draws=bundle,
                draw_together=together,
            )
            square = Square(side_length=1.5, fill_color=RED, fill_opacity=1)
            square.set_stroke(WHITE, 3)
            image = None
            # More than the bundle settling frames, moving each frame so the
            # cached bundle is invalidated and rebuilt.
            for _ in range(5):
                square.shift(0.08 * np.array([1.0, 0.0, 0.0]))
                image = frame(camera, square)
            return image

        bundled = render_scene(True, True)
        plain = render_scene(True, False)
        unbundled = render_scene(False, True)
        for name, image in (("no-merging", plain), ("no-bundling", unbundled)):
            ok, report = parity.frames_close(bundled, image, max_tolerance=4 / 255.0)
            self.assertTrue(ok, f"{name} differs: {report}")

    def test_camera_presents_through_the_presenter_interface(self):
        class RecordingPresenter:
            def __init__(self):
                self.frames = []

            def get_size(self):
                return (64, 48)

            def show(self, frame_view):
                self.frames.append(frame_view)

        presenter = RecordingPresenter()
        camera = Camera(window=presenter, resolution=(64, 48))
        camera.capture(Square(fill_color=RED, fill_opacity=1))
        self.assertEqual(len(presenter.frames), 1)
        shown = presenter.frames[0]
        self.assertEqual((shown.width, shown.height), (64, 48))
        self.assertEqual(len(shown.rgba), 64 * 48 * 4)

    def test_msaa_samples(self):
        shape = Circle(radius=1.4, fill_color=BLUE, fill_opacity=1, stroke_width=0)
        single = frame(Camera(resolution=(64, 64), samples=1), shape)
        multi = frame(Camera(resolution=(64, 64), samples=4), shape)
        self.assertGreater(int(single.max()), 0)
        self.assertGreater(int(multi.max()), 0)
        # The interior agrees; an MSAA edge may differ from a single sample.
        self.assertEqual(single[32, 32].tolist(), multi[32, 32].tolist())
        self.assertFalse(np.array_equal(single, multi))

    def test_resize_and_at_output_resolution(self):
        camera = Camera(resolution=(48, 32))
        first = frame(camera, Square(fill_color=RED, fill_opacity=1))
        self.assertEqual(first.shape, (32, 48, 3))
        camera.default_pixel_shape = (80, 50)
        camera.resize_target()
        second = frame(camera, Square(fill_color=RED, fill_opacity=1))
        self.assertEqual(camera.get_pixel_shape(), (80, 50))
        self.assertEqual(second.shape, (50, 80, 3))
        self.assertEqual(len(camera.get_frame_bytes()), 80 * 50 * 4)
        with camera.at_output_resolution():
            inside = frame(camera, Square(fill_color=RED, fill_opacity=1))
            self.assertEqual(inside.shape, (50, 80, 3))

    def test_render_scale_sizes_written_and_preview_frames(self):
        class FakeWindow:
            def get_size(self):
                return (60, 40)

        camera = Camera(resolution=(48, 32), render_scale=2.0)
        self.assertEqual(camera.get_pixel_shape(), (96, 64))
        self.assertEqual(camera.get_output_pixel_shape(), (48, 32))
        # Supersampling is for written frames only.
        camera.window = FakeWindow()
        camera.draw_at_window_size = True
        self.assertEqual(camera.get_target_shape(), (60, 40))
        with camera.at_output_resolution():
            self.assertEqual(camera.get_pixel_shape(), (96, 64))
        camera.render_scale = 0.5
        self.assertEqual(camera.get_target_shape(), (30, 20))
        # The slider in the window replaces the scale of preview frames only.
        camera.window.preview_render_scale = 0.25
        self.assertEqual(camera.get_target_shape(), (15, 10))
        with camera.at_output_resolution():
            self.assertEqual(camera.get_pixel_shape(), (24, 16))
        with self.assertRaisesRegex(ValueError, "cannot draw frames"):
            Camera(resolution=(48, 32), render_scale=1e5)
        for scale in (0.0, -1.0, float("nan")):
            with self.assertRaises(ValueError):
                Camera(render_scale=scale)

    def test_fsr_preview_is_closer_to_full_resolution_than_bilinear(self):
        size = (240, 160)

        def scene(scale):
            camera = Camera(resolution=size, render_scale=scale, samples=4)
            camera.capture(
                Circle(radius=2.5, stroke_color=WHITE, stroke_width=3).rotate(0.2),
                Square(side_length=2, fill_color=RED, fill_opacity=1).rotate(0.4),
            )
            return camera

        full = scene(1.0)
        expected = np.asarray(full.get_image(), dtype=np.int16)[..., :3]
        # A frame which already fits the window is passed through.
        for upscaler in ("bilinear", "fsr"):
            shown, _ = full.renderer.preview_scaled(size, upscaler)
            np.testing.assert_array_equal(shown[..., :3], expected)

        small = scene(0.6)
        error = {}
        for upscaler in ("bilinear", "fsr"):
            shown, _ = small.renderer.preview_scaled(size, upscaler)
            again, _ = small.renderer.preview_scaled(size, upscaler)
            np.testing.assert_array_equal(shown, again)
            error[upscaler] = float(np.square(shown[..., :3] - expected).mean())
        self.assertLess(error["fsr"], 0.9 * error["bilinear"])

    def test_custom_mobject_dtype_and_shader(self):
        with tempfile.TemporaryDirectory() as temporary:
            shader_path = Path(temporary) / "custom_quad.wgsl"
            shader_path.write_text(CUSTOM_SHADER, encoding="utf-8")
            custom = CustomQuad()
            custom.shader_file = str(shader_path)
            camera = Camera(resolution=(64, 64))
            image = frame(camera, custom)
        center = image[32, 32]
        self.assertGreater(int(center[0]), 200)
        self.assertLess(int(center[1]), 100)
        self.assertLess(int(center[2]), 100)
        self.assertEqual(image[0, 0].tolist(), [0, 0, 0])

    def test_white_surfaces_reflect_all_light(self):
        with tempfile.TemporaryDirectory() as temporary:
            shader_path = Path(temporary) / "furnace.wgsl"
            shader_path.write_text(FURNACE_SHADER, encoding="utf-8")
            quad = CustomQuad()
            quad.shader_file = str(shader_path)
            image = frame(Camera(resolution=(32, 32), tone_mapping="standard"), quad)
        reflected = 2.0 * srgb_to_linear(np.asarray(image)[..., :3] / 255.0)
        for channel, name in enumerate(("metal", "dielectric", "flat")):
            with self.subTest(name):
                np.testing.assert_allclose(reflected[..., channel], 1.0, atol=0.02)

    def test_a_highlight_does_not_show_through_an_opaque_ball(self):
        camera = Camera(resolution=(400, 400))
        camera.frame.set_height(2.2)
        camera.frame.reorient(18, 65)
        camera.set_lighting(
            ambient_intensity=0.0,
            key=Light([-4, -3, 7], color=WHITE, intensity=1.2),
            fill=Light([5, -2, 3], color=WHITE, intensity=0.0),
            rim=Light([0, 4, 5], color=WHITE, intensity=0.0),
        )
        ball = Sphere(radius=0.8, resolution=(24, 16), color=WHITE)
        ball.set_pbr(metallic=1.0, roughness=0.08)
        image = np.asarray(frame(camera, ball)).astype(int)[..., :3].max(axis=2)
        self.assertGreater(int(image.max()), 250)
        # Opposite to the highlight, where the far wall has one on its inside
        opposite = image[230:262, 222:254]
        self.assertLess(int(opposite.max()) - int(np.median(opposite)), 12)

    def test_plane_fractal_renders_with_total_vertex_count(self):
        from phanimlib import ComplexPlane, MandelbrotFractal

        plane = ComplexPlane(x_range=(-2, 2, 1), y_range=(-1.5, 1.5, 1))
        fractal = MandelbrotFractal(plane, n_steps=60)
        image = frame(Camera(resolution=(48, 48)), fractal)
        self.assertGreater(float(image.std()), 1.0)

    def test_flat_true_dot_receives_ambient_light(self):
        from phanimlib import TrueDot
        from phanimlib.constants import GREY_C

        def center_pixel(ambient_intensity: float) -> list[int]:
            camera = Camera(resolution=(32, 32), samples=1)
            camera.set_lighting(ambient_intensity=ambient_intensity)
            dot = TrueDot(color=GREY_C, radius=1.0)
            return frame(camera, dot)[16, 16].tolist()

        unlit = center_pixel(0.0)
        lit = center_pixel(0.5)
        self.assertGreater(int(lit[0]), int(unlit[0]))
        self.assertGreater(int(lit[1]), int(unlit[1]))
        self.assertGreater(int(lit[2]), int(unlit[2]))

    def test_style_snippet_applies_and_can_change(self):
        circle = Circle(radius=1.6, fill_color=BLUE, fill_opacity=1, stroke_width=0)
        camera = Camera(resolution=(64, 64))
        before = frame(camera, circle)
        self.assertGreater(int(before[32, 32, 2]), int(before[32, 32, 0]))
        style = ShaderStyle(
            "color = vec4f(1.0, 0.0, 0.0, color.a);",
            stage="fragment",
            target="fill",
        )
        style.apply(circle)
        after = frame(camera, circle)
        self.assertGreater(int(after[32, 32, 0]), 200)
        self.assertLess(int(after[32, 32, 2]), 80)

    def test_a_change_reaches_a_recorded_bundle(self):
        # Draws are merged and recorded once they settle. Whatever changes after that has to
        # undo as much of it as it affects, or the old picture stays.
        green = ShaderStyle(
            "color = vec4f(0.0, 1.0, 0.0, color.a);", stage="fragment", target="fill"
        )

        def scene(folder):
            ball = Sphere(radius=1, resolution=(24, 12)).shift(OUT).set_color(YELLOW)
            ball.set_pbr_material(PBRMaterial(roughness=0.5))
            floor = Square3D(side_length=8).set_color(WHITE)
            floor.set_pbr_material(PBRMaterial(roughness=0.5)).shift(2 * DOWN)
            # Three lines which are drawn as one, and fills which are not
            lines = [
                Line(
                    [-3, 0.1 * index, 0], [3, 0.1 * index, 0],
                    stroke_width=20, stroke_color=color,
                ).set_flat_stroke(True)
                for index, color in enumerate((RED, WHITE, BLUE))
            ]
            squares = VGroup(*(
                Square(side_length=1.5, fill_color=RED, fill_opacity=0.5)
                .set_stroke(WHITE, 12).shift([0.5 * index - 5, 2, 0])
                for index in range(3)
            ))
            green.apply(squares[0])
            picture = ImageMobject(str(folder / "0.png"), height=2).shift([4.5, 2, 0])
            # Far behind a label, which hides it only while the label writes depth
            label = Square(side_length=1.5, fill_color=BLUE, fill_opacity=1, stroke_width=0)
            back = Square3D(side_length=30).set_color(TEAL).shift(3 * IN)
            return SimpleNamespace(
                ball=ball, floor=floor, lines=lines, squares=squares, picture=picture,
                label=label.shift([-5, -2, 0]), back=back,
            )

        def set_picture(mobs, camera, folder):
            mobs.picture.textures = {"Texture": ImageFile(str(folder / "1.png"))}

        def add_ambient_occlusion(mobs, camera, folder):
            camera.set_pbr_quality("low")

        def remove_ambient_occlusion(mobs, camera, folder):
            camera.set_pbr_quality("off")

        def show_reflections(mobs, camera, folder):
            camera.set_pbr_quality("medium")

        def hide_reflections(mobs, camera, folder):
            camera.set_pbr_quality("medium", reflections=False)

        def fade_in_bounced_light(mobs, camera, folder):
            # The order of its triangles was sorted before too, but it is no longer opaque
            mobs.ball.set_opacity(0.5)

        def bounce_light_on_sorted_ball(mobs, camera, folder):
            camera.set_pbr_quality("low")
            mobs.ball.sort_to_camera = True

        changes = {
            "depth test": lambda mobs, *_: mobs.lines[1].apply_depth_test(),
            "stroke order": lambda mobs, *_: mobs.squares[0].set_stroke(behind=True),
            "fill group": lambda mobs, *_: mobs.squares.draw_fills_together(),
            "fill off": lambda mobs, *_: mobs.squares[1].set_fill(opacity=0),
            "fill on": lambda mobs, *_: mobs.squares[1].set_fill(opacity=0.5),
            "uniform value": lambda mobs, *_: mobs.lines[1].set_flat_stroke(False),
            "fixed in frame": lambda mobs, *_: mobs.label.fix_in_frame(),
            # Fewer than the merged lines have, so that no buffer has to change
            "record count": lambda mobs, *_: mobs.label.set_points_as_corners(
                [[-6, -3, 0], [-4, -3, 0], [-4, -1, 0], [-6, -3, 0]]
            ),
            "first points": lambda mobs, *_: mobs.label.set_points_as_corners(
                [[-6, -3, 0], [-4, -3, 0], [-4, -1, 0], [-6, -3, 0]]
            ),
            "points gone": lambda mobs, *_: mobs.label.clear_points(),
            "surface opacity": lambda mobs, *_: mobs.ball.set_opacity(0.5),
            "transmission on": lambda mobs, *_: mobs.ball.set_pbr(transmission=1.0),
            "transmission off": lambda mobs, *_: mobs.ball.set_pbr(transmission=0.0),
            "texture": set_picture,
            "texture filter": lambda mobs, *_: mobs.picture.set_texture_filter("nearest"),
            "z order": lambda mobs, *_: mobs.lines[0].set_z_index(1),
            "occlusion on": add_ambient_occlusion,
            "occlusion off": remove_ambient_occlusion,
            "reflections on": show_reflections,
            "reflections off": hide_reflections,
            "see-through under bounced light": fade_in_bounced_light,
            "samples": lambda mobs, camera, _: setattr(camera, "samples", 4),
            "material": lambda mobs, *_: green.apply(mobs.squares[1]),
            "one draw less": lambda mobs, *_: mobs.lines.pop(0),
        }

        # What some of them need to have been otherwise before
        prepare = {
            "fill on": changes["fill off"],
            "first points": changes["points gone"],
            "transmission off": lambda mobs, *_: mobs.ball.set_pbr(transmission=1.0),
            "occlusion off": add_ambient_occlusion,
            "reflections on": hide_reflections,
            "reflections off": show_reflections,
            "see-through under bounced light": bounce_light_on_sorted_ball,
        }

        def capture(camera, mobs):
            camera.capture(
                mobs.floor, mobs.ball, *mobs.lines, *mobs.squares, mobs.picture,
                mobs.label, mobs.back,
            )
            return np.asarray(camera.get_image(), dtype=np.int16)

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as temporary:
            folder = Path(temporary)
            for index in range(2):
                pixels = np.random.default_rng(index).integers(0, 256, (4, 4, 3), np.uint8)
                Image.fromarray(pixels).save(folder / f"{index}.png")
            for name, change in changes.items():
                with self.subTest(name):
                    mobs = scene(folder)
                    camera = Camera(resolution=(160, 90), bundle_draws=True)
                    camera.frame.reorient(20, 40)
                    if name in prepare:
                        prepare[name](mobs, camera, folder)
                    for _ in range(5):
                        before = capture(camera, mobs)
                    change(mobs, camera, folder)
                    changed = capture(camera, mobs)
                    plain = Camera(
                        resolution=(160, 90), bundle_draws=False, samples=camera.samples
                    )
                    plain.frame.reorient(20, 40)
                    plain.set_pbr_quality(
                        camera.pbr_quality, reflections=camera.render_state.reflections,
                    )
                    expected = capture(plain, mobs)
                    self.assertGreater(int(np.abs(before - expected).max()), 20)
                    np.testing.assert_array_equal(changed, expected)
                mobs.picture.image.close()

    def test_edited_image_is_uploaded_again(self):
        def center(camera):
            return np.asarray(camera.get_image())[45, 80, :3].tolist()

        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "edited.png"
            Image.new("RGB", (16, 16), (255, 0, 0)).save(path)
            camera = Camera(resolution=(160, 90))
            image = ImageMobject(str(path))
            image.image.load()  # releases the file, which Windows keeps locked
            camera.capture(image)
            self.assertEqual(center(camera), [255, 0, 0])
            # The second edit also changes the size, so the texture is recreated.
            edits = (((0, 255, 0), 16), ((0, 0, 255), 32))
            for step, (color, size) in enumerate(edits, start=1):
                Image.new("RGB", (size, size), color).save(path)
                stamp = path.stat().st_mtime + 5 * step
                os.utime(path, (stamp, stamp))
                camera.capture(image)
                self.assertEqual(center(camera), list(color))

    def test_the_preview_asks_for_an_edited_image_now_and_then(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "edited.png"
            Image.new("RGB", (16, 16)).save(path)
            camera = Camera(resolution=(32, 32))
            engine, source = camera.renderer, ImageFile(str(path))

            def width(now):
                with patch("phanimlib.renderer.rust_backend.time.perf_counter", lambda: now):
                    return engine._describe_texture(source, 0, "Texture")[3]

            self.assertEqual(width(10.0), 16)
            Image.new("RGB", (32, 32)).save(path)
            with patch.object(camera, "window", object()):
                self.assertEqual(width(10.1), 16)
                self.assertEqual(width(10.5), 32)
            # Without a window, every frame has the image as it is then
            Image.new("RGB", (64, 64)).save(path)
            self.assertEqual(width(10.5), 64)

    def test_image_edited_before_a_reload_is_uploaded_by_the_next_engine(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "edited.png"
            Image.new("RGB", (16, 16), (255, 0, 0)).save(path)
            camera = Camera(resolution=(160, 90))
            image = ImageMobject(str(path))
            image.image.load()  # releases the file, which Windows keeps locked
            camera.capture(image)
            Image.new("RGB", (16, 16), (0, 255, 0)).save(path)
            stamp = path.stat().st_mtime + 5
            os.utime(path, (stamp, stamp))
            # A preview window keeps the native renderer, while the reloaded
            # scene starts with a new engine that knows nothing of its textures.
            engine = camera.renderer
            engine.new_generation()
            engine._textures_sent.clear()
            engine._image_cache.clear()
            image = ImageMobject(str(path))
            image.image.load()  # releases the file, which Windows keeps locked
            camera.capture(image)
            pixel = np.asarray(camera.get_image())[45, 80, :3].tolist()
            self.assertEqual(pixel, [0, 255, 0])

    def test_edited_postprocess_shaders_are_picked_up_by_a_reload(self):
        with tempfile.TemporaryDirectory() as folder:
            shaders = Path(folder, "shaders")
            shutil.copytree(get_shader_dir(), shaders)
            with patch("phanimlib.renderer.rust_backend.get_shader_dir", lambda: str(shaders)):
                camera = Camera(resolution=(32, 32))
            camera.add_post_processing_effect(ShaderPostProcessingEffect("color = color;"))
            square = Square(side_length=20, fill_color=WHITE, fill_opacity=1)

            def pixel():
                camera.capture(square)
                return np.asarray(camera.get_image())[16, 16, :3].tolist()

            self.assertEqual(pixel(), [255, 255, 255])
            path = shaders / "postprocess" / "shader_postprocess.wgsl"
            marker = "///// INSERT POSTPROCESS COLOR HERE /////"
            source = path.read_text(encoding="utf-8")
            self.assertIn(marker, source)
            path.write_text(
                source.replace(marker, marker + "\n    color = vec4f(0.0, 1.0, 0.0, 1.0);"),
                encoding="utf-8",
            )
            camera.renderer.new_generation()
            self.assertEqual(pixel(), [0, 255, 0])

    def test_a_missing_insert_is_named(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder, "outer.wgsl")
            path.write_text("#INSERT no_such_file.wgsl\n", encoding="utf-8")
            with self.assertRaisesRegex(FileNotFoundError, "outer.wgsl.*no_such_file.wgsl"):
                read_shader_file(str(path))

    def test_a_video_which_does_not_start_at_zero(self):
        import av

        from phanimlib.mobject.types.video_mobject import VideoSource

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
            path = Path(folder, "late.mkv")
            with av.open(str(path), mode="w") as container:
                stream = container.add_stream("ffv1", rate=10)
                stream.width = stream.height = 16
                stream.pix_fmt = "bgr0"
                for index in range(8):
                    pixels = np.full((16, 16, 3), 30 * index, dtype=np.uint8)
                    video_frame = av.VideoFrame.from_ndarray(pixels, format="rgb24")
                    video_frame.pts = 20 + index
                    video_frame.time_base = Fraction(1, 10)
                    container.mux(stream.encode(video_frame))
                container.mux(stream.encode())
            source = VideoSource(str(path), preload=False)
            self.assertGreater(source.start_time, 1)
            for index in (0, 5, 2):
                self.assertEqual(int(source.get_frame(index)[0, 0, 0]), 30 * index)
            VideoSource._sources[str(path)] = source
            # One which is still read from stays open
            VideoSource.clear()
            self.assertEqual(int(source.get_frame(7)[0, 0, 0]), 210)
            source.close()

    def test_too_many_textures_are_refused_by_name(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as temporary:
            path = Path(temporary) / "plain.png"
            Image.new("RGB", (4, 4), "white").save(path)
            picture = ImageMobject(str(path))
            source = picture.textures["Texture"]
            picture.textures = {
                "Texture": source, **{f"Extra{i}": source for i in range(19)}
            }
            with patch.dict(os.environ, PHANIM_GPU_TIER="minimum"):
                camera = Camera(resolution=(16, 9))
            with self.assertRaisesRegex(Exception, "20 textures.*Extra18.*allows 6"):
                camera.capture(picture)
            picture.image.close()

    def test_image_and_video_textures(self):
        try:
            import av
        except ImportError:
            self.skipTest("PyAV is not installed")
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as temporary:
            directory = Path(temporary)
            image_path = directory / "checker.png"
            pixels = np.zeros((16, 16, 3), dtype=np.uint8)
            rows, cols = np.indices((16, 16))
            pixels[..., 0] = 255 * ((rows // 4 + cols // 4) % 2)
            pixels[..., 1] = 255 * (rows / 15)
            pixels[..., 2] = 255 * (cols / 15)
            Image.fromarray(pixels).save(image_path)
            image_camera = Camera(resolution=(64, 64))
            picture_mob = ImageMobject(str(image_path), height=2.5)
            picture = frame(image_camera, picture_mob)
            picture_mob.image.close()
            self.assertGreater(int(picture.max()), 100)

            video_path = directory / "clip.mov"
            with av.open(str(video_path), mode="w") as container:
                stream = container.add_stream("qtrle", rate=12)
                stream.width = 16
                stream.height = 16
                stream.pix_fmt = "rgb24"
                for color in ((255, 0, 0), (0, 255, 0)):
                    frame_pixels = np.empty((16, 16, 3), dtype=np.uint8)
                    frame_pixels[..., 0] = color[0]
                    frame_pixels[..., 1] = color[1]
                    frame_pixels[..., 2] = color[2]
                    video_frame = av.VideoFrame.from_ndarray(frame_pixels, format="rgb24")
                    container.mux(stream.encode(video_frame))
                container.mux(stream.encode())
            from phanimlib.mobject.types.video_mobject import VideoSource

            try:
                video = VideoMobject(str(video_path), height=2.5, preload=True)
                video_camera = Camera(resolution=(64, 64))
                video.set_frame(0)
                first = frame(video_camera, video)
                video.set_frame(1)
                second = frame(video_camera, video)
                self.assertGreater(int(first[..., 0].mean()), int(first[..., 1].mean()))
                self.assertGreater(int(second[..., 1].mean()), int(second[..., 0].mean()))
            finally:
                VideoSource.clear()

    def test_unique_texture_is_reuploaded_after_eviction(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as temporary:
            image_path = Path(temporary) / "unique.png"
            pixels = np.zeros((8, 8, 3), dtype=np.uint8)
            pixels[..., 0] = 255
            pixels[..., 1] = 80
            pixels[..., 2] = 20
            Image.fromarray(pixels).save(image_path)
            camera = Camera(resolution=(64, 64))
            picture = UniqueImage(str(image_path), height=2.5)
            first = frame(camera, picture)
            self.assertGreater(int(first[..., 0].max()), 100)
            # Hide the mobject without removing it, so its drawing id is kept while
            # the Rust renderer evicts its unique texture.
            saved_points = picture.data.array.copy()
            picture.resize_points(0)
            blank = frame(camera, picture)
            self.assertEqual(int(blank.max()), 0)
            picture.set_data(saved_points)
            second = frame(camera, picture)
            self.assertGreater(int(second[..., 0].max()), 100)
            ok, report = parity.frames_close(
                first, second, max_tolerance=2 / 255.0
            )
            self.assertTrue(ok, f"re-shown unique texture changed: {report}")
            picture.image.close()

    def test_bloom_and_shader_postprocessing(self):
        circle = Circle(radius=1.5, fill_color=WHITE, fill_opacity=1, stroke_width=0)
        camera = Camera(resolution=(80, 64))
        plain = frame(camera, circle)
        bloom = Bloom(intensity=1.0, threshold=0.1, radius=2)
        camera.add_post_processing_effect(bloom)
        bloomed = frame(camera, circle)
        self.assertGreater(int(np.abs(bloomed - plain).max()), 0)
        invert = ShaderPostProcessingEffect(
            "color = vec4f(vec3f(1.0) - color.rgb, color.a);",
        )
        camera.add_post_processing_effect(invert)
        inverted = frame(camera, circle)
        self.assertGreater(int(np.abs(inverted - bloomed).max()), 20)
        camera.remove_post_processing_effect(invert)
        camera.remove_post_processing_effect(bloom)
        restored = frame(camera, circle)
        ok, report = parity.frames_close(plain, restored, max_tolerance=4 / 255.0)
        self.assertTrue(ok, f"removing effects did not restore frame: {report}")

    def test_bloom_grows_with_the_light_and_not_with_the_resolution(self):
        off = Light([0, 0, 5], intensity=0.0)

        def glow(height, emission, radius=10):
            """Light around a white lamp, as a share of the frame, and how far it reaches."""
            camera = Camera(resolution=(height * 16 // 9, height), samples=4)
            camera.set_lighting(ambient_intensity=0.0, key=off, fill=off, rim=off)
            lamp = Sphere(radius=0.6, resolution=(48, 32), color=BLACK)
            lamp.set_pbr(emission=WHITE, emission_strength=emission, specular=0.0)

            def capture():
                camera.capture(lamp)
                image = camera.get_image().convert("RGB")
                return np.asarray(image, dtype=float).max(axis=2) / 255

            outside = capture() < 0.01
            camera.add_post_processing_effect(
                Bloom(intensity=1.5, threshold=1.0, radius=radius)
            )
            picture = capture() * outside
            reach = (picture[height // 2] > 0.03).sum() / height
            return srgb_to_linear(picture).sum() / height**2, reach

        some, near = glow(360, 2.0)
        more, far = glow(360, 5.0)
        # From 1 above the threshold to 4 above it
        self.assertAlmostEqual(more / some, 4.0, delta=0.3)
        self.assertGreater(far, 1.3 * near)
        self.assertGreater(glow(360, 5.0, radius=20)[1], 1.3 * far)
        for height in (720, 1080):
            light, reach = glow(height, 5.0)
            self.assertAlmostEqual(light / more, 1.0, delta=0.2)
            self.assertAlmostEqual(reach / far, 1.0, delta=0.1)

    def test_bloom_on_a_transparent_background_is_exported(self):
        circle = Circle(radius=1.5, fill_color=WHITE, fill_opacity=1, stroke_width=0)
        pictures = []
        for opacity in (0.0, 1.0):
            camera = Camera(resolution=(320, 180), background_opacity=opacity)
            camera.add_post_processing_effect(Bloom(1.5, threshold=0.2, radius=10))
            camera.capture(circle)
            pictures.append(np.asarray(camera.get_image(), dtype=float))
        transparent, opaque = pictures
        around = transparent[..., 3] < 60
        self.assertGreater(transparent[around][:, 3].max(), 30)
        # Put on black, as a video editor does, it is the same picture
        over = transparent[..., :3] * transparent[..., 3:] / 255
        np.testing.assert_allclose(over[around], opaque[around][:, :3], atol=2)

    def test_readback_ring_preserves_frames_and_row_padding(self):
        camera = Camera(resolution=(65, 40))
        dot = Square(side_length=1.2, fill_color=RED, fill_opacity=1).set_stroke(WHITE, 2)
        sink = Sink()
        stream = FrameStream(camera, sink, behind=1)
        expected = []
        for step in range(3):
            dot.shift(0.2 * np.array([1.0, 0.0, 0.0]))
            camera.capture(dot)
            expected.append(bytes(camera.get_frame_bytes()))
            stream.send()
        stream.close()
        # Closing again is a no-op, and the ring is gone.
        stream.close()
        self.assertEqual(len(sink.frames), 3)
        for index, (actual, wanted) in enumerate(zip(sink.frames, expected)):
            self.assertEqual(actual, wanted, f"frame {index} changed in readback")
        self.assertEqual(len(sink.frames[0]), 65 * 40 * 4)

    def test_present_falls_back_without_a_shared_window(self):
        camera = Camera(resolution=(32, 32))
        # No window was passed, so the renderer owns its device and cannot
        # present directly; the camera falls back to RGBA presentation.
        self.assertFalse(camera._rust_renderer.present_to(object()))

    def test_transparency_sorting_and_drawing_info(self):
        torus = Torus(
            u_range=(0.0, 2 * np.pi),
            v_range=(0.0, 2 * np.pi),
            r1=2.0,
            r2=0.8,
            resolution=(17, 17),
        )
        torus.set_color(BLUE, opacity=0.4)
        other = Torus(
            u_range=(np.pi, np.pi + 2 * np.pi),
            v_range=(np.pi, np.pi + 2 * np.pi),
            r1=2.0,
            r2=0.8,
            resolution=(17, 17),
        )
        other.set_color(BLUE, opacity=0.4)
        camera = Camera(resolution=(72, 60))
        camera.frame.reorient(30, 70)
        first = frame(camera, torus)
        second = frame(camera, other)
        self.assertGreater(int(first.max()), 0)
        ok, report = parity.frames_close(first, second, max_tolerance=12 / 255.0, bad_fraction=0.03)
        self.assertTrue(ok, f"see-through torus depends on winding: {report}")

        mesh = Surface()
        mesh.set_resolution((0, 0))
        corners = []
        for index in range(12):
            angle = 2 * np.pi * index / 12
            step = 2 * np.pi / 12
            corners += [
                np.array([2 * np.cos(angle), 2 * np.sin(angle), -1.0]),
                np.array([2 * np.cos(angle + step), 2 * np.sin(angle + step), 1.0]),
                np.array([0.4 * np.cos(angle), 0.4 * np.sin(angle), 1.0]),
            ]
        mesh.set_points(np.array(corners))
        mesh.set_color(TEAL, opacity=0.45)
        frame(camera, mesh)
        drawing = camera.renderer.drawings[mesh]
        self.assertTrue(drawing.ordered)
        self.assertEqual(drawing.order_count, len(mesh.data))


@unittest.skipUnless(HAS_GPU, "no GPU adapter available")
class RayTracingAccelerationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.enterClassContext(parity.shared_renderer())

    def setUp(self):
        self.camera = Camera(resolution=(32, 32))
        if not self.camera.renderer.ray_tracing_supported:
            self.skipTest("hardware ray queries are not supported")

    def group(self, *mobjects, mode="on"):
        return PBRGroup(
            *mobjects,
            default_material=PBRMaterial(metallic=0.4),
            ray_tracing=mode,
        )

    def test_acceleration_structures_are_cached_and_rebuilt(self):
        sphere = Sphere(radius=1.0, resolution=(6, 4))
        group = self.group(sphere)
        frame(self.camera, group)
        first = self.camera.renderer.acceleration_info
        self.assertEqual(first["instances"], 1)
        self.assertEqual(first["blas"], 1)
        self.assertGreater(first["triangles"], 0)
        frame(self.camera, group)
        second = self.camera.renderer.acceleration_info
        self.assertEqual(second["builds"], first["builds"])
        sphere.shift(np.array([0.25, 0.0, 0.0]))
        frame(self.camera, group)
        third = self.camera.renderer.acceleration_info
        self.assertGreater(third["builds"], second["builds"])
        self.assertEqual(third["triangles"], first["triangles"])
        # A move keeps the mesh and its BLAS, and even a flat one is still traced
        self.assertEqual(third["blas_builds"], first["blas_builds"])
        for change, built in (
            (lambda: sphere.rotate(1.0).stretch(-2.0, 0), 0),
            (lambda: sphere.stretch(0.0, 2), 1),
            (lambda: sphere.set_color(RED), 1),
        ):
            before = self.camera.renderer.acceleration_info["blas_builds"]
            change()
            frame(self.camera, group)
            info = self.camera.renderer.acceleration_info
            self.assertEqual(info["blas_builds"] - before, built)
            self.assertEqual(info["instances"], 1)

    def test_emitters_are_listed_as_they_change(self):
        lamp, other = (Sphere(radius=0.5, resolution=(6, 4)) for _ in range(2))
        group = self.group(lamp, other)

        def emitters():
            frame(self.camera, group)
            return self.camera.renderer.acceleration_info["emitters"]

        self.assertEqual(emitters(), 0)
        lamp.set_pbr(emission=RED, emission_strength=2.0)
        self.assertEqual(emitters(), 1)
        other.set_pbr(emission=BLUE, emission_strength=1.0)
        self.assertEqual(emitters(), 2)
        lamp.set_pbr(cast_light=False)
        self.assertEqual(emitters(), 1)
        lamp.set_pbr(cast_light=True)
        other.set_opacity(0.0)
        self.assertEqual(emitters(), 1)
        group.remove(lamp)
        self.assertEqual(emitters(), 0)

    def test_vector_and_fixed_mobjects_stay_out(self):
        sphere = Sphere(radius=1.0, resolution=(6, 4))
        square = Square(side_length=1.0, fill_color=RED)
        fixed = Sphere(radius=0.5, resolution=(5, 3)).fix_in_frame()
        frame(self.camera, self.group(sphere, square, fixed))
        info = self.camera.renderer.acceleration_info
        self.assertEqual(info["instances"], 1)
        self.assertEqual(info["blas"], 1)

    def test_auto_and_off_modes(self):
        sphere = Sphere(radius=1.0, resolution=(6, 4))
        frame(self.camera, self.group(sphere, mode="off"))
        self.assertEqual(self.camera.renderer.acceleration_info["instances"], 0)
        self.assertFalse(self.camera.renderer.ray_tracing_active)
        frame(self.camera, self.group(sphere, mode="auto"))
        self.assertEqual(self.camera.renderer.acceleration_info["instances"], 1)
        self.assertTrue(self.camera.renderer.ray_tracing_active)

    def test_hud_toggles_change_only_preview_frames(self):
        window = SimpleNamespace(
            get_size=lambda: (32, 32),
            show=lambda view: None,
            ray_tracing_enabled=True,
            effects_enabled=True,
        )
        camera = Camera(window=window, resolution=(32, 32))
        camera.set_lighting(ambient_intensity=0.6)
        sphere = Sphere(radius=3.0, resolution=(12, 8), color=RED)
        group = self.group(sphere)
        renderer = camera.renderer

        def written():
            with camera.at_output_resolution():
                return frame(camera, group)

        plain = frame(camera, group)
        invert = camera.add_post_processing_effect(
            ShaderPostProcessingEffect("color = vec4f(1.0 - color.rgb, color.a);")
        )
        inverted = frame(camera, group)
        expected_written = written()
        self.assertFalse(np.array_equal(plain, inverted))

        window.effects_enabled = False
        np.testing.assert_array_equal(frame(camera, group), plain)
        np.testing.assert_array_equal(written(), expected_written)
        camera.remove_post_processing_effect(invert)

        camera.set_exposure(4.0)

        def preview():
            # Without the frames before it, which ray tracing accumulates
            camera.reset_history()
            return frame(camera, group)

        standard, expected_written = preview(), written()
        window.preview_tone_mapping = "khronos"
        chosen = preview()
        self.assertFalse(np.array_equal(chosen, standard))
        np.testing.assert_array_equal(written(), expected_written)
        self.assertEqual(camera.tone_mapping, "standard")
        window.preview_tone_mapping = None
        np.testing.assert_array_equal(preview(), standard)
        camera.set_tone_mapping("khronos")
        np.testing.assert_array_equal(preview(), chosen)
        camera.set_tone_mapping("standard").set_exposure(1.0)

        window.ray_tracing_enabled = False
        frame(camera, group)
        self.assertFalse(renderer.ray_tracing_active)
        self.assertTrue(renderer.ray_tracing_wanted)
        self.assertEqual(renderer.acceleration_info["instances"], 0)
        written()
        self.assertTrue(renderer.ray_tracing_active)
        window.ray_tracing_enabled = True
        np.testing.assert_array_equal(frame(camera, group), plain)


@unittest.skipUnless(HAS_GPU, "no GPU adapter available")
class EmissiveLightTests(unittest.TestCase):
    """Light from emissive surfaces, against what it should be exactly."""

    HEIGHT = 2.0
    RADIUS = 0.3

    @classmethod
    def setUpClass(cls):
        cls.enterClassContext(parity.shared_renderer())

    def setUp(self):
        self.camera = Camera(resolution=(192, 108), samples=1)
        if not self.camera.renderer.ray_tracing_supported:
            self.skipTest("hardware ray queries are not supported")
        dark = Light([0, 0, 5], intensity=0.0)
        self.camera.set_lighting(ambient_intensity=0.0, key=dark, fill=dark, rim=dark)
        self.camera.add_post_processing_effect(RTDenoise(enabled=False))

    def lamp(self, x=0.0, strength=4.0, color=WHITE):
        lamp = Sphere(radius=self.RADIUS, resolution=(48, 24), color="#000000")
        lamp.move_to([x, 0.0, self.HEIGHT])
        return lamp.set_pbr_material(
            PBRMaterial(emission=color, emission_strength=strength, specular=0.0)
        )

    @staticmethod
    def scene(*lamps, **options):
        floor = Square3D(side_length=12, resolution=(2, 2), color=WHITE)
        group = PBRGroup(
            floor, *lamps,
            default_material=PBRMaterial(metallic=0.0, roughness=1.0, specular=0.0),
            ray_tracing="on",
        )
        group.set_pbr(rt_emissive_samples=32, **options)
        return group

    def light(self, group, seeds=8):
        """The linear light of every pixel, averaged over sample seeds."""
        return sum(self.seeded(group, seed) for seed in range(seeds)) / seeds

    def seeded(self, group, seed):
        """The linear light of one frame."""
        group.set_pbr(sample_seed=float(seed))
        self.camera.capture(group)
        image = np.asarray(self.camera.get_image().convert("RGB"), dtype=np.float64)
        return srgb_to_linear(image / 255)

    def at(self, light, x, y=0.0):
        """The mean around a place on the floor, which fills the 8 unit frame."""
        column, row = int(round(96 + 13.5 * x)), int(round(54 - 13.5 * y))
        return light[row - 3:row + 3, column - 3:column + 3].mean(axis=(0, 1))

    def exact(self, x, y):
        """The light of the default lamp on a white floor."""
        distance2 = x * x + y * y + self.HEIGHT ** 2
        cosine = self.HEIGHT / np.sqrt(distance2)
        return 4.0 * self.RADIUS ** 2 / distance2 * cosine

    def test_floor_under_a_sphere_matches_the_exact_light(self):
        light = self.light(self.scene(self.lamp()))
        for x, y in ((1.5, 0.0), (0.0, 2.0), (-2.5, 1.0), (3.0, -3.0)):
            with self.subTest(x=x, y=y):
                np.testing.assert_allclose(
                    self.at(light, x, y), self.exact(x, y), rtol=0.05
                )

    def test_lights_add_up_and_can_be_turned_off(self):
        first, second = self.lamp(-1.5, 3.0, RED), self.lamp(1.5, 6.0, BLUE)
        group = self.scene(first, second)
        both = self.light(group)
        first.set_pbr(cast_light=False)
        only_second = self.light(group)
        first.set_pbr(cast_light=True)
        second.set_pbr(cast_light=False)
        only_first = self.light(group)
        for x, y in ((0.0, 1.5), (0.0, -2.0), (-3.0, 1.0)):
            with self.subTest(x=x, y=y):
                np.testing.assert_allclose(
                    self.at(both, x, y),
                    self.at(only_first, x, y) + self.at(only_second, x, y),
                    rtol=0.06, atol=0.002,
                )
        # Without any the floor is black, but the lamps still show
        first.set_pbr(cast_light=False)
        off = self.light(group, seeds=1)
        self.assertLess(self.at(off, 0.0, 1.5).max(), 1e-3)
        self.assertGreater(off.max(), 0.5)
        first.set_pbr(cast_light=True)
        second.set_pbr(cast_light=True)
        group.set_pbr(rt_emissive_samples=0)
        np.testing.assert_array_equal(self.light(group, seeds=1), off)

    def test_only_shadow_casters_stand_in_the_way(self):
        blocker = Square3D(side_length=1.0, resolution=(2, 2), color="#000000")
        blocker.move_to([0.75, 0.0, 1.0])
        group = self.scene(self.lamp(), blocker)
        open_light = self.at(self.light(self.scene(self.lamp())), 1.9)
        self.assertLess(self.at(self.light(group, seeds=2), 1.9).max(), 1e-3)
        blocker.set_pbr(cast_shadows=False)
        np.testing.assert_allclose(
            self.at(self.light(group), 1.9), open_light, rtol=0.05
        )

    def test_a_lamp_without_a_shadow_shines_from_its_outside_only(self):
        # Its far side is not hidden by the near one, and must not count too
        plain = self.at(self.light(self.scene(self.lamp())), 1.5)
        lamp = self.lamp().set_pbr(cast_shadows=False)
        np.testing.assert_allclose(
            self.at(self.light(self.scene(lamp)), 1.5), plain, rtol=0.05
        )
        # A mirrored mesh is wound the other way round
        flipped = self.lamp().stretch(-1.0, 0).set_pbr(cast_shadows=False)
        np.testing.assert_allclose(
            self.at(self.light(self.scene(flipped)), 1.5), plain, rtol=0.05
        )

    def test_a_long_strip_glows_on_what_is_next_to_it(self):
        length, width, gap = 7.0, 0.06, 0.3
        strip = Square3D(side_length=length, resolution=(2, 2), color="#000000")
        strip.set_height(width, stretch=True).move_to([0.0, 0.0, gap])
        strip.set_pbr_material(
            PBRMaterial(emission=WHITE, emission_strength=2.0, specular=0.0)
        )
        light = self.light(self.scene(strip), seeds=16)
        # The sum over the strip, both of whose cosines are gap / distance
        x = np.linspace(-length / 2, length / 2, 4001)
        for y in (0.4, 0.8):
            with self.subTest(y=y):
                row = int(round(54 - 13.5 * y))
                middle = (54 - row - 0.5) / 13.5
                distance2 = x ** 2 + middle ** 2 + gap ** 2
                expected = (
                    2.0 / PI * width * length * np.mean(gap ** 2 / distance2 ** 2)
                )
                measured = light[row, 82:110].mean()
                self.assertAlmostEqual(measured / expected, 1.0, delta=0.1)

    def test_exposure_scales_a_lamp_and_its_light_alike(self):
        lamp = self.lamp(strength=0.8)
        group = self.scene(lamp)
        plain = self.light(group, seeds=2)
        self.camera.set_exposure(2.0)
        lamp.set_pbr(emission_strength=0.4)
        np.testing.assert_allclose(self.light(group, seeds=2), plain, atol=0.01)

    def test_denoising_brings_a_lamp_lit_frame_closer_to_a_converged_one(self):
        blocker = Square3D(side_length=1.0, resolution=(2, 2), color=WHITE)
        blocker.move_to([0.75, 0.0, 1.0])
        group = self.scene(self.lamp(), blocker)
        reference = self.light(group, seeds=32)
        group.set_pbr(rt_emissive_samples=4)
        noisy = self.seeded(group, 100)
        self.camera.post_processing_effects[0].set_enabled(True)
        denoised = self.seeded(group, 100)
        errors = [np.sqrt(np.mean((x - reference) ** 2)) for x in (denoised, noisy)]
        self.assertLess(errors[0], 0.7 * errors[1])

    def test_one_frame_is_almost_free_of_noise_next_to_a_lamp(self):
        ball = Sphere(radius=0.5, resolution=(48, 24), color="#000000")
        ball.move_to([0.0, 0.0, 0.5])
        strip = Square3D(side_length=7.0, color="#000000")
        strip.set_height(0.06, stretch=True).move_to([0.0, 0.0, 0.1])
        for name, lamp in (("ball", ball), ("strip", strip)):
            with self.subTest(lamp=name):
                lamp.set_pbr_material(
                    PBRMaterial(emission=WHITE, emission_strength=4.0, specular=0.0)
                )
                group = self.scene(lamp)
                group.set_pbr(rt_emissive_samples=16)
                frames = np.array([self.seeded(group, seed) for seed in range(8)])
                # From next to the lamp to about its width away
                near = frames[:, 38:46, 80:112].mean(axis=-1)
                noise = near.std(axis=0) / near.mean(axis=0)
                self.assertLess(noise.mean(), 0.1)

    def test_reflection_rays_and_samples_do_not_count_a_lamp_twice(self):
        # A rough floor shows the lamp by rays or by samples, alike
        group = self.scene(self.lamp())
        floor = group.submobjects[0]
        floor.set_pbr(roughness=0.5, metallic=0.5, specular=0.5)
        sampled = self.light(group, seeds=16)
        group.set_pbr(rt_reflections=True, rt_reflection_samples=32)
        traced = self.light(group, seeds=16)
        for x in (1.0, 1.5, 2.0):
            with self.subTest(x=x):
                ratio = self.at(traced, x).mean() / self.at(sampled, x).mean()
                self.assertLess(abs(ratio - 1.0), 0.25)

    def test_a_mirror_shows_the_floor_lit(self):
        # Seen in a mirror, the light is an estimate from the lamp's center
        center, tilt = np.array([1.5, 1.5, 3.0]), 70 * PI / 180
        mirror = Square3D(side_length=2.0, resolution=(2, 2), color=WHITE)
        mirror.rotate(tilt, axis=RIGHT).move_to(center)
        mirror.set_pbr_material(PBRMaterial(metallic=1.0, roughness=0.0))
        group = self.scene(self.lamp(), mirror)
        group.set_pbr(rt_reflections=True)
        light = self.light(group, seeds=1)
        # Follow the ray through the middle of the mirror to the floor
        camera = self.camera.frame.get_implied_camera_location()
        ray = center - camera
        normal = np.array([0.0, -np.sin(tilt), np.cos(tilt)])
        reflected = ray - 2 * np.dot(ray, normal) * normal
        spot = center - reflected * center[2] / reflected[2]
        shown = camera - ray * camera[2] / ray[2]
        np.testing.assert_allclose(
            self.at(light, *shown[:2]), self.exact(*spot[:2]), rtol=0.15
        )


def _sky(code: str, **kwargs) -> ProceduralSkybox:
    return ProceduralSkybox(
        "fn procedural_skybox_color(direction: vec3f, time: f32, params: vec4f) -> vec4f "
        f"{{ return vec4f({code}, 1.0); }}",
        **kwargs,
    )


@unittest.skipUnless(HAS_GPU, "no GPU adapter available")
class SkyLightTests(unittest.TestCase):
    """How a sky lights PBR surfaces and shows in them."""

    @classmethod
    def setUpClass(cls):
        # Only the newest camera may capture; see shared_renderer.
        cls.enterClassContext(parity.shared_renderer())

    @staticmethod
    def camera(**lighting) -> Camera:
        """A camera whose lamps are off."""
        camera = Camera(resolution=(96, 96))
        off = {name: Light([0, 0, 5], intensity=0.0) for name in ("key", "fill", "rim")}
        return camera.set_lighting(**off, **lighting)

    @staticmethod
    def panel(metallic=1.0, roughness=0.0, tilt=0.0, axis=UP) -> Square3D:
        panel = Square3D(side_length=6, color=WHITE).rotate(tilt, axis)
        return panel.set_pbr(metallic=metallic, roughness=roughness)

    @staticmethod
    def light(camera, *mobjects) -> np.ndarray:
        """The linear light in the middle of the picture."""
        camera.capture(*mobjects)
        pixels = np.asarray(camera.get_image().convert("RGB"), dtype=float)
        return srgb_to_linear(pixels[46:50, 46:50].mean(axis=(0, 1)) / 255)

    def test_a_mirror_shows_the_sky_in_its_direction(self):
        sky = _sky("0.5 + 0.4 * direction")
        for tilt, axis, direction in (
            (0, UP, OUT),
            (PI / 4, UP, RIGHT), (-PI / 4, UP, LEFT),
            (-PI / 4, RIGHT, UP), (PI / 4, RIGHT, DOWN),
        ):
            with self.subTest(direction=direction):
                camera = self.camera().set_environment(sky)
                seen = self.light(camera, self.panel(tilt=tilt, axis=axis))
                np.testing.assert_allclose(seen, 0.5 + 0.4 * direction, atol=0.03)

    def test_white_surfaces_under_an_even_sky_are_as_bright_as_it(self):
        camera = self.camera().set_environment(_sky("vec3f(0.5)"))
        for metallic in (0.0, 1.0):
            for roughness in (0.0, 0.3, 0.7, 1.0):
                with self.subTest(metallic=metallic, roughness=roughness):
                    seen = self.light(camera, self.panel(metallic, roughness))
                    np.testing.assert_allclose(seen, 0.5, atol=0.01)

    def test_a_fading_sky_takes_the_place_of_the_built_in_light_evenly(self):
        for metallic in (0.0, 1.0):
            panel = self.panel(metallic, 0.6)
            for lighting in ({}, {"ambient_intensity": 0.2}):
                with self.subTest(metallic=metallic, lighting=lighting):
                    camera = self.camera(**lighting)
                    without = self.light(camera, panel)
                    sky = _sky("vec3f(0.6)")
                    shown = [
                        self.light(camera, sky.set_opacity(opacity), panel)
                        for opacity in (0.0, 0.5, 1.0)
                    ]
                    np.testing.assert_allclose(shown[0], without)
                    middle = (shown[0] + shown[2]) / 2
                    np.testing.assert_allclose(shown[1], middle, atol=0.01)
                    # The light which the scene set is added, the built-in one replaced
                    added = 0.2 if lighting and metallic == 0 else 0.0
                    if metallic == 0:
                        np.testing.assert_allclose(shown[2], 0.6 + added, atol=0.02)

    def test_light_strength_changes_the_light_but_not_the_background(self):
        camera = self.camera()
        sky, panel = _sky("vec3f(0.2)", light_strength=3.0), self.panel(0.0, 1.0)
        np.testing.assert_allclose(self.light(camera, sky, panel), 0.6, atol=0.01)
        np.testing.assert_allclose(self.light(camera, sky), 0.2, atol=0.01)
        for strength in (-1.0, float("nan")):
            with self.assertRaises(ValueError):
                sky.set_light_strength(strength)

    def test_an_environment_lights_without_being_seen_and_wins_over_a_sky(self):
        camera = self.camera()
        panel, shown = self.panel(), _sky("vec3f(0.2)")
        with self.assertRaises(TypeError):
            camera.set_environment(panel)
        camera.set_environment(_sky("vec3f(0.7)"))
        np.testing.assert_allclose(self.light(camera), 0.0)
        np.testing.assert_allclose(self.light(camera, shown, panel), 0.7, atol=0.01)
        camera.set_environment(None)
        np.testing.assert_allclose(self.light(camera, shown, panel), 0.2, atol=0.01)

    def test_a_changed_sky_is_drawn_again(self):
        camera, panel = self.camera(), self.panel()
        still, moving = _sky("params.rgb"), _sky("vec3f(time)")
        for value in (0.2, 0.6, 0.2):
            still.set_uniform(style_params=np.full(4, value))
            np.testing.assert_allclose(self.light(camera, still, panel), value, atol=0.01)
            camera.animation_time = value
            np.testing.assert_allclose(self.light(camera, moving, panel), value, atol=0.01)

    def test_hdr_pictures_hold_light_far_above_white(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "sky.hdr"
            # 0.25 everywhere, but 12 in one of the 32 columns
            pixels = np.tile(np.array([128, 128, 128, 127], np.uint8), (16, 32, 1))
            pixels[:, 3] = [192, 192, 192, 132]
            header = b"#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y 16 +X 32\n"
            path.write_bytes(header + pixels.tobytes())
            sky = Skybox(str(path))
            camera = self.camera()
            camera.frame.reorient(0, 90)
            np.testing.assert_allclose(self.light(camera, sky), 0.25, atol=0.01)
            camera.frame.reorient(0, 0)
            matte = self.panel(0.0, 1.0)
            seen = self.light(camera.set_exposure(0.5), sky, matte)
            np.testing.assert_allclose(2 * seen, 0.25 + 11.75 / 32, atol=0.05)

            path.write_bytes(header + pixels.tobytes()[:-9])
            with self.assertRaisesRegex(ValueError, "sky.hdr.*cut off"):
                self.light(self.camera(), Skybox(str(path)))

    def test_a_sky_shader_of_ones_own_without_the_entry_only_warns(self):
        with tempfile.TemporaryDirectory() as folder:
            code = Path(get_shader_dir(), "procedural_skybox.wgsl").read_text(encoding="utf-8")
            path = Path(folder) / "old_sky.wgsl"
            path.write_text(code.replace("fs_environment", "unused_entry"), encoding="utf-8")
            sky = _sky("vec3f(0.5)")
            sky.shader_file = str(path)
            camera, panel = self.camera(), self.panel()
            without = self.light(camera, panel)
            with self.assertLogs("phanimlib.renderer.rust_backend", "WARNING"):
                np.testing.assert_allclose(self.light(camera, sky, panel), without)


@unittest.skipUnless(HAS_GPU, "no GPU adapter available")
class EffectSettingsTests(unittest.TestCase):
    def test_rt_denoise_defaults_setters_tuple_and_timeline(self):
        from phanimlib.renderer.rust_backend import RustEngineRenderer

        effect = RTDenoise()
        self.assertIs(effect.set_levels(0), effect)
        effect.set_noise_sigma(100.0).set_strength(-1.0).set_enabled(False)
        self.assertEqual(effect.levels, 1)
        self.assertEqual(effect.noise_sigma, 16.0)
        self.assertEqual(effect.strength, 0.0)
        self.assertFalse(effect.enabled)
        with self.assertRaises(ValueError):
            effect.set_levels(float("nan"))
        with self.assertRaises(ValueError):
            effect.set_noise_sigma(float("inf"))

        tuned = RTDenoise(
            strength=0.8, levels=9, noise_sigma=1.5, firefly_clamp=False
        )
        renderer = object.__new__(RustEngineRenderer)
        renderer.camera = SimpleNamespace(
            post_processing_effects=[Bloom(intensity=1.0), tuned]
        )
        self.assertIn(
            _phanim.PostEffect.denoise(
                strength=0.8, levels=5, noise_sigma=1.5, firefly_clamp=False
            ),
            renderer._effects(),
        )
        state = tuned._timeline_state()
        tuned.set_params(levels=1, noise_sigma=3.0, firefly_clamp=True, enabled=False)
        tuned._restore_timeline_state(state)
        self.assertEqual(tuned.get_params(), state)

        renderer.camera = SimpleNamespace(post_processing_effects=[effect])
        self.assertEqual(renderer._effects(), [_phanim.PostEffect.denoise(
            strength=0.0, levels=1, noise_sigma=16.0, firefly_clamp=True
        )])

    def test_removed_effects_name_what_replaces_them(self):
        for effect in (SSGI, SSAO):
            with self.assertRaisesRegex(RuntimeError, "set_pbr_quality"):
                effect(radius=1.0)


class RayTracingFallbackTests(unittest.TestCase):
    def setUp(self):
        self.camera = Camera(resolution=(32, 32))

    def test_modes_without_support_fall_back_and_only_on_warns(self):
        from phanimlib._engine import hardware_capability, set_hardware_capability

        previous = hardware_capability("ray_tracing")
        set_hardware_capability("ray_tracing", False)
        try:
            group = PBRGroup(
                Sphere(radius=1.0, resolution=(6, 4)),
                default_material=PBRMaterial(metallic=0.4),
                ray_tracing="auto",
            )
            log = "phanimlib.renderer.rust_backend"
            with self.assertNoLogs(log, level="WARNING"):
                frame(self.camera, group)
            group.ray_tracing = "on"
            with self.assertLogs(log, level="WARNING"):
                image = frame(self.camera, group)
            self.assertEqual(image.shape[:2], (32, 32))
            # None on a device that really has no support
            info = self.camera.renderer.acceleration_info or {"instances": 0}
            self.assertEqual(info["instances"], 0)
            self.assertFalse(self.camera.renderer.ray_tracing_active)
        finally:
            if previous is None:
                from phanimlib._engine import _HARDWARE_CAPABILITIES

                _HARDWARE_CAPABILITIES.pop("ray_tracing", None)
            else:
                set_hardware_capability("ray_tracing", bool(previous))


@unittest.skipUnless(HAS_GPU, "no GPU adapter available")
class ToneMappingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Only the newest camera may capture; see shared_renderer.
        cls.enterClassContext(parity.shared_renderer())

    @staticmethod
    def _shot(camera, *mobjects) -> np.ndarray:
        # Ambient light brightens flat colors too, under any curve
        camera.ambient_intensity = 0.0
        camera.capture(*mobjects)
        return np.asarray(camera.get_image().convert("RGBA"), dtype=int)

    @staticmethod
    def _bright_wall() -> Square3D:
        wall = Square3D(side_length=20, resolution=(2, 2), color=WHITE)
        return wall.set_pbr(emission=WHITE, emission_strength=20.0)

    def test_settings_are_validated(self):
        camera = Camera(resolution=(16, 16))
        self.assertIn("khronos", TONE_MAPPINGS)
        with self.assertRaisesRegex(ValueError, "'khronos'.*'agx'"):
            camera.set_tone_mapping("filmic")
        with self.assertRaises(ValueError):
            Camera(resolution=(16, 16), tone_mapping="filmic")
        for exposure in (-1.0, float("nan")):
            with self.assertRaises(ValueError):
                camera.set_exposure(exposure)

    def test_a_camera_configuration_wins_over_the_scene_class(self):
        class Configured(ThreeDScene):
            default_camera_config = {"tone_mapping": "agx"}

        writer = {"write_to_movie": False, "quiet": True}
        for scene_class, expected in ((ThreeDScene, "khronos"), (Configured, "agx")):
            scene = scene_class(file_writer_config=writer)
            self.assertEqual(scene.camera.tone_mapping, expected)

    def test_fixed_objects_get_exposure_and_curve_like_the_world(self):
        square = Square(side_length=2, stroke_width=0).set_fill("#808080", 1)
        fixed = square.copy().fix_in_frame()
        for samples in (1, 4):
            camera = Camera(resolution=(48, 48), samples=samples)
            for name, exposure in (("standard", 1.0), ("khronos", 1.0), ("agx", 2.0)):
                with self.subTest(samples=samples, tone_mapping=name):
                    camera.set_tone_mapping(name).set_exposure(exposure)
                    pixel = self._shot(camera, fixed)[24, 24, 0]
                    self.assertEqual(pixel, self._shot(camera, square)[24, 24, 0])
                    self.assertEqual(pixel == 128, name == "standard")

    def test_a_fade_looks_even_on_both_kinds_of_background(self):
        """Halfway, white on black and black on white are both about middle gray"""
        for color, background in ((WHITE, BLACK), (BLACK, WHITE)):
            square = Square(side_length=2, stroke_width=0).set_fill(color, 1)
            fade = FadeIn(square, rate_func=linear)
            fade.begin()
            fade.interpolate(0.5)
            camera = Camera(resolution=(32, 32), background_color=background)
            self.assertAlmostEqual(self._shot(camera, square)[16, 16, 0], 128, delta=4)

    def test_a_pixel_of_2d_and_pbr_gets_one_curve(self):
        """A veil lets 70% of a light through that is still far brighter than white"""
        veil = Square(side_length=20, stroke_width=0).set_fill(BLUE, 0.3)
        for samples in (1, 4):
            camera = Camera(resolution=(32, 32), samples=samples, tone_mapping="khronos")
            image = self._shot(camera, self._bright_wall(), veil)
            self.assertGreater(image[16, 16, :3].min(), 235)

    def test_transparent_output_has_straight_alpha(self):
        square = Square(side_length=2, stroke_width=0).set_fill(WHITE, 0.5)
        for fixed in (False, True):
            for samples in (1, 4):
                with self.subTest(fixed=fixed, samples=samples):
                    camera = Camera(resolution=(32, 32), samples=samples, background_opacity=0)
                    shape = square.copy().fix_in_frame() if fixed else square
                    image = self._shot(camera, shape)
                    np.testing.assert_allclose(image[16, 16], [255, 255, 255, 128], atol=1)
                    np.testing.assert_array_equal(image[0, 0], [0, 0, 0, 0])

    def test_effects_run_on_their_side_of_the_curve(self):
        square = Square(side_length=2, stroke_width=0).set_fill("#808080", 1)
        halve = "color = vec4f(color.rgb * 0.5, color.a);"
        halved_light = 255 * float(linear_to_srgb(srgb_to_linear(128 / 255) / 2))
        for space, expected in (("display", 64), ("linear", halved_light)):
            camera = Camera(resolution=(32, 32))
            camera.add_post_processing_effect(ShaderPostProcessingEffect(halve, space=space))
            self.assertAlmostEqual(self._shot(camera, square)[16, 16, 0], expected, delta=1)
        with self.assertRaises(ValueError):
            ShaderPostProcessingEffect(halve, space="srgb")

    def test_color_snippets_read_and_write_linear_light(self):
        square = Square(side_length=2, stroke_width=0).set_fill("#c04080", 1)
        written = square.copy().set_color_by_code("color = color;")
        picked = square.copy().set_color_by_code(
            "color = vec4f(srgb_to_linear(vec3f(192.0, 64.0, 128.0) / 255.0), color.a);"
        )
        camera = Camera(resolution=(32, 32))
        for shape in (square, written, picked):
            np.testing.assert_allclose(
                self._shot(camera, shape)[16, 16, :3], [192, 64, 128], atol=1
            )

    def test_ray_tracing_keeps_group_settings(self):
        camera = Camera(resolution=(64, 64), tone_mapping="khronos")
        if not camera.renderer.ray_tracing_supported:
            self.skipTest("hardware ray queries are not supported")
        floor = Square3D(side_length=6, resolution=(4, 4), color="#999999")
        sphere = Sphere(radius=0.9, resolution=(20, 14), color="#f0f0f0")
        sphere.move_to([0, 0, 1.0])
        sphere.set_pbr_material(
            PBRMaterial(metallic=1.0, roughness=0.05, base_color="#f0f0f0")
        )
        group = PBRGroup(
            floor,
            sphere,
            default_material=PBRMaterial(metallic=0.0, roughness=0.7),
            ray_tracing="on",
            ray_tracing_settings=RayTracingSettings(
                ao=True, reflections=True, shadows=True
            ),
        )
        self.assertGreater(self._shot(camera, group)[..., :3].mean(), 0.0)
        # The override member receives the group's RT options.
        self.assertEqual(sphere.uniforms["pbr_options"][2], 1.0)


@unittest.skipUnless(HAS_GPU, "no GPU adapter available")
class RayTracingShadingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Only the newest camera may capture; see shared_renderer.
        cls.enterClassContext(parity.shared_renderer())

    def setUp(self):
        probe = Camera(resolution=(32, 32))
        if not probe.renderer.ray_tracing_supported:
            self.skipTest("hardware ray queries are not supported")

    @staticmethod
    def _render(
        *, rt_shadows=True, rt_ao=False, lights=True, seed=0.0, preview=False
    ):
        camera = Camera(resolution=(96, 96))
        if preview:
            camera._is_interactive_preview = lambda: True
            # These compare the caps of a frame that is not averaged
            camera.temporal_history = False
        if lights:
            camera.set_lighting(
                ambient_intensity=0.1,
                key=Light([-3, -2, 8], color=WHITE, intensity=1.5, radius=0.3),
                fill=Light([3, -1, 5], color=BLUE, intensity=0.4, radius=0.3),
                rim=Light([0, 4, 6], color=WHITE, intensity=0.4, radius=0.3),
            )
        else:
            camera.set_lighting(
                ambient_intensity=0.5,
                key=Light([0, 0, 5], intensity=0.0),
                fill=Light([0, 0, 5], intensity=0.0),
                rim=Light([0, 0, 5], intensity=0.0),
            )
        floor = Square3D(side_length=8, resolution=(4, 4), color="#999999")
        sphere = Sphere(radius=1.0, resolution=(24, 16), color="#cccccc")
        sphere.move_to([0, 0, 1.2])
        group = PBRGroup(
            floor,
            sphere,
            default_material=PBRMaterial(metallic=0.0, roughness=0.7),
            ray_tracing="on",
        )
        group.set_pbr(
            rt_shadows=rt_shadows,
            rt_ao=rt_ao,
            sample_seed=seed,
        )
        camera.capture(group)
        return np.asarray(camera.get_image().convert("RGB"), dtype=np.int16), camera, group

    def test_rt_shadows_darken_the_floor_without_a_shadow_map(self):
        plain, _, _ = self._render(rt_shadows=False)
        traced, _, _ = self._render(rt_shadows=True)
        difference = np.abs(plain - traced).max(axis=2)
        changed = difference > 10
        self.assertGreater(int(changed.sum()), 50)
        self.assertLess(float(traced[changed].mean()), float(plain[changed].mean()))

    def test_rt_ao_darkens_ambient_deterministically(self):
        plain, _, _ = self._render(lights=False, rt_ao=False)
        occluded, camera, group = self._render(lights=False, rt_ao=True)
        difference = np.abs(plain - occluded).max(axis=2)
        self.assertGreater(int((difference > 5).sum()), 50)
        self.assertLess(float(occluded.mean()), float(plain.mean()))
        camera.capture(group)
        again = np.asarray(camera.get_image().convert("RGB"), dtype=np.int16)
        np.testing.assert_array_equal(occluded, again)

    def test_ao_leaves_traced_reflections_alone(self):
        _, camera, group = self._render(rt_shadows=False)
        floor, sphere = group.submobjects
        camera.set_environment(_sky("0.5 + 0.4 * direction"))
        floor.set_pbr(metallic=1.0, roughness=0.02, rt_reflections=True)

        def image():
            camera.capture(group)
            return np.asarray(camera.get_image().convert("RGB"), dtype=np.int16)

        plain = image()
        floor.set_pbr(rt_ao=True)
        np.testing.assert_array_equal(image(), plain)

    def test_cast_shadows_removes_the_shadow_and_ao_but_not_the_mirror_image(self):
        def image(camera, group):
            camera.capture(group)
            return np.asarray(camera.get_image().convert("RGB"), dtype=np.int16)

        for keywords in (
            dict(rt_shadows=True), dict(lights=False, rt_shadows=False, rt_ao=True),
        ):
            with self.subTest(keywords=keywords):
                before, camera, group = self._render(**keywords)
                floor, sphere = group.submobjects
                builds = camera.renderer.acceleration_info["builds"]
                sphere.set_pbr(cast_shadows=False)
                after = image(camera, group)
                self.assertGreater(int((after - before).max(axis=2).__gt__(5).sum()), 50)
                self.assertGreater(camera.renderer.acceleration_info["builds"], builds)
                sphere.set_pbr(cast_shadows=True)
                np.testing.assert_array_equal(image(camera, group), before)

        # Glass in front of the light, out of view, makes the shadow rays take
        # the walk through see-through surfaces instead
        before, camera, group = self._render()
        pane = Square3D(side_length=1.0, resolution=(2, 2), color=WHITE)
        pane.set_pbr_material(PBRMaterial(transmission=1.0))
        group.add(pane.move_to([-2.6, -1.75, 7.0]))
        walked = image(camera, group)
        self.assertLess(int(np.abs(walked - before).max()), 60)
        group.submobjects[1].set_pbr(cast_shadows=False)
        difference = (image(camera, group) - walked).max(axis=2)
        self.assertGreater(int((difference > 5).sum()), 50)

        # A mirror floor shows the sphere either way
        _, camera, group = self._render(rt_shadows=False)
        floor, sphere = group.submobjects
        floor.set_pbr(metallic=1.0, roughness=0.02)
        group.set_pbr(rt_reflections=True)
        mirrored = image(camera, group)
        sphere.set_pbr(cast_shadows=False)
        np.testing.assert_array_equal(image(camera, group), mirrored)

    def test_rough_reflections_keep_the_raster_brightness(self):
        # A lone convex metal only reflects the studio environment, which the
        # raster path looks up once. Averaging it over the GGX lobe may blur
        # it, but must not darken it.
        means = []
        for mode in ("off", "on"):
            camera = Camera(resolution=(128, 128), samples=1)
            camera.set_lighting(
                ambient_intensity=0.5,
                key=Light([0, 0, 5], intensity=0.0),
                fill=Light([0, 0, 5], intensity=0.0),
                rim=Light([0, 0, 5], intensity=0.0),
            )
            sphere = Sphere(radius=3.0, resolution=(32, 20), color=WHITE)
            group = PBRGroup(
                sphere,
                default_material=PBRMaterial(metallic=1.0, roughness=0.5),
                ray_tracing=mode,
            )
            group.set_pbr(rt_shadows=False, rt_reflections=True)
            camera.capture(group)
            image = np.asarray(camera.get_image().convert("RGB"), dtype=np.float64)
            means.append(image[34:94, 34:94].mean())
        self.assertGreater(means[0], 20.0)
        self.assertAlmostEqual(means[0], means[1], delta=3.0)

    def test_preview_caps_shadow_and_ao_ray_samples(self):
        recorded_shadow, _, _ = self._render(rt_shadows=True)
        preview_shadow, camera, group = self._render(rt_shadows=True, preview=True)
        self.assertFalse(np.array_equal(recorded_shadow, preview_shadow))
        camera.capture(group)
        again = np.asarray(camera.get_image().convert("RGB"), dtype=np.int16)
        np.testing.assert_array_equal(preview_shadow, again)

        recorded_ao, _, _ = self._render(lights=False, rt_ao=True)
        preview_ao, _, _ = self._render(lights=False, rt_ao=True, preview=True)
        self.assertFalse(np.array_equal(recorded_ao, preview_ao))

    @staticmethod
    def _make_striped_floor(stripes: int = 24, width: float = 0.6):
        colors = ["#e23c3c", "#3ce23c", "#3c5ce2", "#e2d23c"]
        start = -0.5 * (stripes - 1) * width
        floor = []
        for index in range(stripes):
            stripe = Square3D(
                side_length=width, resolution=(2, 2),
                color=colors[index % len(colors)],
            )
            stripe.set_height(6, stretch=True)
            stripe.move_to([start + index * width, 0.0, 0.0])
            floor.append(stripe)
        return floor

    @staticmethod
    def _render_secondary(
        *,
        rt_reflections=False,
        transmission=0.0,
        ior=1.5,
        mode="on",
        glass=False,
        target_color="#e23c3c",
        mirror_roughness=0.02,
        reflection_samples=None,
        rt_ao=False,
        samples=1,
        resolution=(128, 128),
        post_effects=(),
        abbe=None,
        spectral_samples=None,
        dispersion_bench=False,
        grating=None,
        thin_film=None,
        target_texture=None,
        target_normal_texture=None,
        target_uv_scale=1.0,
        target_wrap_repeat=False,
    ):
        camera = Camera(resolution=resolution, samples=samples)
        if dispersion_bench:
            # Zoom in: the per-band direction split is a fraction of a degree,
            # so it only spans pixels when the prism fills the frame.
            camera.frame.set_height(3.0)
        camera.set_lighting(
            ambient_intensity=0.18,
            key=Light([-4, -3, 8], color=WHITE, intensity=1.3, radius=0.3),
            fill=Light([4, -2, 5], color=BLUE, intensity=0.35, radius=0.3),
            rim=Light([0, 4, 6], color=WHITE, intensity=0.35, radius=0.3),
        )
        floor = Square3D(side_length=10, resolution=(5, 5), color="#8c8c8c")
        wall = Square3D(side_length=10, resolution=(4, 4), color="#5577bb")
        wall.rotate(np.pi / 2, axis=np.array([1.0, 0.0, 0.0]))
        wall.move_to([0.0, 3.0, 2.0])
        if glass:
            if dispersion_bench:
                # A prism has slanted faces, so the per-band IOR spread
                # actually bends the rays apart; a sphere seen near its
                # centre is close to normal incidence and barely disperses.
                focus = TriangularPrism(
                    width=2.4, height=2.4, depth=1.5, color="#f4fbff",
                )
                focus.move_to([0.0, 0.0, 1.1])
                focus.rotate(np.pi / 5, axis=OUT)
            else:
                focus = Sphere(radius=1.0, resolution=(32, 20), color="#f4fbff")
                focus.move_to([0.0, 0.0, 1.1])
            members = [floor, wall, focus]
            if dispersion_bench:
                # A uniform backdrop hides dispersion: the bands land on the
                # same color, so the image barely changes. Stripes behind the
                # prism turn the band spread into visible color fringes.
                members = [*RayTracingShadingTests._make_striped_floor(), focus]
            material = PBRMaterial(
                metallic=0.0,
                roughness=0.04,
                transmission=transmission,
                ior=ior,
                base_color="#f4fbff",
            )
            focus.set_pbr_material(material)
            options = {
                "rt_reflections": rt_reflections,
                "rt_ao": rt_ao,
                "rt_shadows": True,
            }
        else:
            mirror = Sphere(radius=1.0, resolution=(32, 20), color="#fff7e8")
            mirror.move_to([-1.0, 0.0, 1.1])
            if target_texture is not None:
                center = np.array([1.3, 0.3, 1.0])
                radius = 0.8
                nu, nv = 8, 6
                directions = []
                positions = []
                uvs = []
                for row in range(nv + 1):
                    theta = np.pi * row / nv
                    for column in range(nu + 1):
                        phi = 2 * np.pi * column / nu
                        direction = np.array([
                            np.sin(theta) * np.cos(phi),
                            np.sin(theta) * np.sin(phi),
                            np.cos(theta),
                        ])
                        directions.append(direction)
                        positions.append(center + direction * radius)
                        uvs.append([
                            column / nu * target_uv_scale,
                            row / nv * target_uv_scale,
                        ])
                triangles = []
                for row in range(nv):
                    for column in range(nu):
                        a = row * (nu + 1) + column
                        b = a + nu + 1
                        c = a + 1
                        d = b + 1
                        triangles.extend([a, b, c, c, b, d])
                ids = np.asarray(triangles, dtype=np.int64)
                textures = {
                    "BaseColorTexture": ImageFile(target_texture),
                    "MetallicRoughnessTexture": ImageFile(
                        neutral_texture_path("MetallicRoughnessTexture")
                    ),
                    "NormalTexture": ImageFile(
                        target_normal_texture
                        or neutral_texture_path("NormalTexture")
                    ),
                    "EmissiveTexture": ImageFile(
                        neutral_texture_path("EmissiveTexture")
                    ),
                    "OcclusionTexture": ImageFile(
                        neutral_texture_path("OcclusionTexture")
                    ),
                }
                target = TriangleMeshSurface(
                    np.asarray(positions)[ids],
                    np.asarray(directions)[ids],
                    np.asarray(uvs)[ids],
                    np.array([1.0, 1.0, 1.0, 1.0]),
                    metallic=0.0,
                    roughness=0.8,
                    textures=textures,
                )
                if target_wrap_repeat:
                    target._texture_wrap = "repeat,repeat"
            else:
                target = Sphere(radius=0.8, resolution=(20, 14), color=target_color)
                target.move_to([1.3, 0.3, 1.0])
            members = [floor, wall, mirror, target]
            mirror.set_pbr_material(
                PBRMaterial(
                    metallic=1.0,
                    roughness=mirror_roughness,
                    base_color="#fff7e8",
                )
            )
            target.set_pbr_material(
                PBRMaterial(metallic=0.0, roughness=0.8, base_color=target_color)
            )
            options = {
                "rt_reflections": rt_reflections,
                "rt_ao": rt_ao,
                "rt_shadows": True,
            }
        if reflection_samples is not None:
            options["rt_reflection_samples"] = reflection_samples
        if abbe is not None:
            options["abbe"] = abbe
        if spectral_samples is not None:
            options["spectral_samples"] = spectral_samples
        if grating is not None:
            (
                options["grating_spacing"],
                options["grating_orders"],
                options["grating_efficiency"],
            ) = grating
        if thin_film is not None:
            options["thin_film_thickness"], options["thin_film_ior"] = thin_film
        group = PBRGroup(
            *members,
            default_material=PBRMaterial(metallic=0.0, roughness=0.7),
            ray_tracing=mode,
        )
        group.set_pbr(**options)
        for effect in post_effects:
            camera.add_post_processing_effect(effect)
        camera.capture(group)
        image = np.asarray(camera.get_image().convert("RGB"), dtype=np.int16).copy()
        return image, camera, group

    @staticmethod
    def _render_transparent_shadow(
        *,
        transmission=0.0,
        color="#e04040",
        opacity=1.0,
        rt_shadows=True,
        rt_ao=False,
        lights=True,
    ):
        camera = Camera(resolution=(96, 96))
        if lights:
            camera.set_lighting(
                ambient_intensity=0.1,
                key=Light([-3, -2, 8], color=WHITE, intensity=1.8, radius=0.0),
                fill=Light([3, -1, 5], color=WHITE, intensity=0.0, radius=0.0),
                rim=Light([0, 4, 6], color=WHITE, intensity=0.0, radius=0.0),
            )
        else:
            camera.set_lighting(
                ambient_intensity=0.5,
                key=Light([0, 0, 5], intensity=0.0),
                fill=Light([0, 0, 5], intensity=0.0),
                rim=Light([0, 0, 5], intensity=0.0),
            )
        floor = Square3D(side_length=8, resolution=(4, 4), color="#999999")
        sphere = Sphere(radius=1.0, resolution=(24, 16), color=color)
        sphere.move_to([0, 0, 1.2])
        sphere.set_pbr_material(
            PBRMaterial(
                metallic=0.0,
                roughness=0.7,
                transmission=transmission,
                ior=1.5,
                base_color=color,
            )
        )
        if opacity < 1.0:
            sphere.set_opacity(opacity)
        group = PBRGroup(
            floor,
            sphere,
            default_material=PBRMaterial(metallic=0.0, roughness=0.7),
            ray_tracing="on",
        )
        group.set_pbr(
            rt_shadows=rt_shadows,
            rt_ao=rt_ao,
            rt_reflections=False,
            sample_seed=0.0,
            rt_shadow_samples=1,
            rt_ao_samples=16,
        )
        camera.capture(group)
        image = np.asarray(camera.get_image().convert("RGB"), dtype=np.int16).copy()
        return image, camera, group

    @staticmethod
    def _render_shadow_stack(*, layers=1, transmission=1.0, color="#e04040"):
        camera = Camera(resolution=(96, 96))
        camera.set_lighting(
            ambient_intensity=0.08,
            key=Light([0, 0, 10], color=WHITE, intensity=1.8, radius=0.0),
            fill=Light([0, 0, 5], intensity=0.0),
            rim=Light([0, 0, 5], intensity=0.0),
        )
        floor = Square3D(side_length=8, resolution=(4, 4), color="#999999")
        panes = []
        for index in range(layers):
            pane = Square3D(side_length=6, resolution=(2, 2), color=color)
            pane.move_to([0, 0, 3.0 + index * 0.4])
            pane.set_pbr_material(
                PBRMaterial(
                    metallic=0.0,
                    roughness=0.3,
                    transmission=transmission,
                    ior=1.5,
                    base_color=color,
                )
            )
            panes.append(pane)
        group = PBRGroup(
            floor,
            *panes,
            default_material=PBRMaterial(metallic=0.0, roughness=0.8),
            ray_tracing="on",
        )
        group.set_pbr(
            rt_shadows=True,
            rt_ao=False,
            rt_reflections=False,
            sample_seed=0.0,
            rt_shadow_samples=1,
        )
        camera.capture(group)
        image = np.asarray(camera.get_image().convert("RGB"), dtype=np.int16).copy()
        return image, camera, group

    def test_shadow_through_a_stack_of_glass_panes(self):
        single, _, _ = self._render_shadow_stack(layers=1)
        opaque, _, _ = self._render_shadow_stack(layers=3, transmission=0.0)
        stack, camera, group = self._render_shadow_stack(layers=3)
        self.assertLess(float(stack.mean()), float(single.mean()) - 1.0)
        self.assertFalse(np.array_equal(stack, opaque))
        camera.capture(group)
        again = np.asarray(camera.get_image().convert("RGB"), dtype=np.int16)
        np.testing.assert_array_equal(stack, again)

    @staticmethod
    def _render_transparent_layers(*, layers=5, preview=False):
        camera = Camera(resolution=(64, 64))
        if preview:
            camera._is_interactive_preview = lambda: True
            # These compare the caps of a frame that is not averaged
            camera.temporal_history = False
        camera.set_lighting(
            ambient_intensity=0.05,
            key=Light([0, 0, 20], color=WHITE, intensity=1.5, radius=0.0),
            fill=Light([0, 0, 5], intensity=0.0),
            rim=Light([0, 0, 5], intensity=0.0),
        )
        floor = Square3D(side_length=8, resolution=(4, 4), color="#999999")
        panes = []
        for index in range(layers):
            pane = Square3D(side_length=20, resolution=(2, 2), color="#c08040")
            pane.move_to([0, 0, 10.0 + index * 0.5])
            pane.set_opacity(0.5)
            panes.append(pane)
        group = PBRGroup(
            floor,
            *panes,
            default_material=PBRMaterial(metallic=0.0, roughness=0.8),
            ray_tracing="on",
        )
        group.set_pbr(
            rt_shadows=True,
            rt_ao=False,
            rt_reflections=False,
            sample_seed=0.0,
            rt_shadow_samples=1,
            rt_ao_samples=1,
        )
        camera.capture(group)
        image = np.asarray(camera.get_image().convert("RGB"), dtype=np.int16).copy()
        return image, camera, group

    @staticmethod
    def _render_glass_path(
        *,
        panes=0,
        pane_transmission=1.0,
        pane_ior=1.5,
        nested=False,
        prism=False,
        prism_ior=2.2,
        mirror_reflects_glass=False,
        absorption=0.0,
        abbe=None,
        spectral_samples=None,
        preview=False,
        resolution=(96, 96),
        target_color="#e23c3c",
    ):
        camera = Camera(resolution=resolution)
        if preview:
            camera._is_interactive_preview = lambda: True
            # These compare the caps of a frame that is not averaged
            camera.temporal_history = False
        camera.set_lighting(
            ambient_intensity=0.18,
            key=Light([-4, -3, 8], color=WHITE, intensity=1.4, radius=0.3),
            fill=Light([4, -2, 5], color=BLUE, intensity=0.35, radius=0.3),
            rim=Light([0, 4, 6], color=WHITE, intensity=0.35, radius=0.3),
        )
        floor = Square3D(side_length=10, resolution=(5, 5), color="#8c8c8c")
        wall = Square3D(side_length=10, resolution=(4, 4), color="#5577bb")
        wall.rotate(np.pi / 2, axis=np.array([1.0, 0.0, 0.0]))
        wall.move_to([0.0, 4.0, 2.0])
        target = Sphere(radius=0.9, resolution=(24, 16), color=target_color)
        target.move_to([0.0, 0.0, 1.1])
        members = [floor, wall, target]

        def glass_material(ior=pane_ior):
            return PBRMaterial(
                metallic=0.0,
                roughness=0.04,
                transmission=pane_transmission,
                ior=ior,
                base_color="#f4fbff",
            )

        for index in range(panes):
            pane = Square3D(side_length=4.0, resolution=(2, 2), color="#f4fbff")
            # Square3D lies in the xy plane, which faces the default camera
            # (it looks along -z). Stack the panes between camera and target.
            pane.move_to([0.0, 0.0, 3.0 + index * 0.45])
            pane.set_pbr_material(glass_material())
            members.append(pane)
        if nested:
            outer = Sphere(radius=1.7, resolution=(32, 20), color="#f4fbff")
            outer.move_to([0.0, 0.0, 1.2])
            outer.set_pbr_material(glass_material())
            inner = Sphere(radius=1.25, resolution=(28, 18), color="#f4fbff")
            inner.move_to([0.0, 0.0, 1.2])
            inner.set_pbr_material(glass_material(1.7))
            members.extend([outer, inner])
        if prism:
            prism_mob = TriangularPrism(
                width=1.8, height=2.0, depth=1.4, color="#f4fbff"
            )
            prism_mob.move_to([0.0, 0.0, 3.0])
            prism_mob.set_pbr_material(
                PBRMaterial(
                    metallic=0.0,
                    roughness=0.04,
                    transmission=1.0,
                    ior=prism_ior,
                    base_color="#f4fbff",
                )
            )
            prism_mob.set_pbr(absorption=absorption)
            members.append(prism_mob)
        if mirror_reflects_glass:
            mirror = Sphere(radius=1.0, resolution=(32, 20), color="#fff7e8")
            mirror.move_to([-1.3, 0.4, 1.1])
            mirror.set_pbr_material(
                PBRMaterial(metallic=1.0, roughness=0.02, base_color="#fff7e8")
            )
            bubble = Sphere(radius=0.8, resolution=(28, 18), color="#f4fbff")
            bubble.move_to([0.9, 0.0, 1.0])
            bubble.set_pbr_material(glass_material())
            members.extend([mirror, bubble])
        group = PBRGroup(
            *members,
            default_material=PBRMaterial(metallic=0.0, roughness=0.7),
            ray_tracing="on",
        )
        options = {
            "rt_reflections": True,
            "rt_shadows": True,
            "rt_ao": False,
            "sample_seed": 0.0,
            "rt_reflection_samples": 1,
        }
        if abbe is not None:
            options["abbe"] = abbe
        if spectral_samples is not None:
            options["spectral_samples"] = spectral_samples
        group.set_pbr(**options)
        camera.capture(group)
        image = np.asarray(camera.get_image().convert("RGB"), dtype=np.int16).copy()
        return image, camera, group

    @staticmethod
    def _red_pixels(image):
        return (
            (image[..., 0] > image[..., 2] + 20)
            & (image[..., 0] > 60)
        )

    def test_stacked_glass_panes_show_the_scene_behind_them(self):
        plain, _, _ = self._render_glass_path(panes=0)
        opaque, _, _ = self._render_glass_path(panes=2, pane_transmission=0.0)
        glass, camera, group = self._render_glass_path(panes=2)
        plain_red = int(self._red_pixels(plain).sum())
        glass_red = int(self._red_pixels(glass).sum())
        opaque_red = int(self._red_pixels(opaque).sum())
        self.assertGreater(plain_red, 50)
        self.assertGreater(glass_red, opaque_red + 30)
        self.assertGreater(glass_red, plain_red // 3)
        camera.capture(group)
        again = np.asarray(camera.get_image().convert("RGB"), dtype=np.int16)
        np.testing.assert_array_equal(glass, again)

    def test_an_open_pane_neither_bends_nor_absorbs_light(self):
        def card(width, height, z, color=WHITE):
            square = Square3D(side_length=1, resolution=(2, 2), color=color)
            square.set_width(width, stretch=True).set_height(height, stretch=True)
            return square.move_to([0, 0, z])

        def picture(*glass):
            # A bright bar on a black wall, with the sky around both
            bar = card(0.3, 3, -1.9).set_pbr(emission=WHITE, emission_strength=2.0)
            camera = Camera(resolution=(160, 90))
            camera.capture(PBRGroup(card(6, 3, -2, BLACK), bar, *glass, ray_tracing="on"))
            return np.asarray(camera.get_image().convert("RGB"), dtype=float).mean(axis=2)

        def bar_center(image):
            row = image[45] * (image[45] > 0.5 * image[45].max())
            return (row * np.arange(row.size)).sum() / row.sum()

        def pane(**material):
            glass = card(5, 3, 1).rotate(0.9, axis=UP)
            return glass.set_pbr_material(
                PBRMaterial(transmission=1.0, roughness=0.02, **material)
            )

        clear = picture(pane())
        self.assertAlmostEqual(bar_center(clear), bar_center(picture()), delta=0.5)
        np.testing.assert_array_equal(picture(pane(absorption=2.0)), clear)
        # A closed mesh still does both
        ball = [
            picture(Sphere(radius=1).set_pbr_material(
                PBRMaterial(transmission=1.0, roughness=0.02, absorption=absorption)
            ))
            for absorption in (0.0, 2.0)
        ]
        self.assertLess(ball[1][45, 80], 0.5 * ball[0][45, 80])
        # So does a cube, whose faces are one mesh
        cube = [
            picture(Cube(side_length=1).set_pbr_material(
                PBRMaterial(transmission=1.0, roughness=0.02, absorption=absorption)
            ))
            for absorption in (0.0, 2.0)
        ]
        self.assertLess(cube[1][45, 80], 0.5 * cube[0][45, 80])

    def test_light_does_not_leak_through_the_edges_of_glass(self):
        # A ray which reaches a face near an edge has to meet the next face too. In a small
        # cube the edges are the nearest to each other.
        scale = 0.05
        floor = Square3D(side_length=60, color=WHITE).move_to([0, 0, -1.5])
        floor.set_pbr(emission=WHITE, emission_strength=1.0)
        cube = Cube(color=WHITE).set_pbr_material(PBRMaterial(transmission=1.0, roughness=0.02))
        for mob in (floor, cube):
            mob.scale(scale, about_point=np.zeros(3))
        camera = Camera(resolution=(480, 360))
        camera.frame.reorient(35, 60).set_height(4 * scale)
        camera.capture(PBRGroup(floor, cube, ray_tracing="on"))
        image = np.asarray(camera.get_image().convert("RGB"), dtype=float).mean(axis=2)
        # A part of one side which mirrors the same thing throughout
        side = image[230:255, 125:165]
        self.assertLess(np.ptp(side), 10)
        self.assertGreater(image[60, 60] - side.mean(), 30)

    def test_antialiased_glass_does_not_show_its_triangles(self):
        # The point of a pixel at the edge of a triangle can lie outside of a round solid
        floor = Square3D(side_length=60, color=WHITE).move_to([0, 0, -1.5])
        floor.set_pbr(emission=WHITE, emission_strength=1.0)
        ball = Sphere(radius=1.2, resolution=(21, 11), color=WHITE).rotate(1, RIGHT)
        ball.set_pbr_material(
            PBRMaterial(transmission=1.0, roughness=0.02, base_color="#8090a0", absorption=0.4)
        )
        images = []
        for samples in (1, 4):
            camera = Camera(resolution=(320, 180), samples=samples)
            camera.frame.set_height(3)
            camera.capture(PBRGroup(floor, ball, ray_tracing="on"))
            image = np.asarray(camera.get_image().convert("RGB"), dtype=float).mean(axis=2)
            images.append(image[60:120, 130:190])
        self.assertLess(np.abs(images[1] - images[0]).max(), 6)

    def test_nested_glass_still_shows_the_target(self):
        single, _, _ = self._render_glass_path()
        nested, camera, group = self._render_glass_path(nested=True)
        self.assertGreater(int(self._red_pixels(nested).sum()), 20)
        self.assertGreater(
            int(np.abs(single - nested).max(axis=2).astype(bool).sum()), 100
        )
        camera.capture(group)
        again = np.asarray(camera.get_image().convert("RGB"), dtype=np.int16)
        np.testing.assert_array_equal(nested, again)

    def test_prism_path_handles_total_internal_reflection_and_absorption(self):
        # A high-IOR prism turns rays past the critical angle back inside
        # (total internal reflection), so the path can be longer than the
        # straight-through one and absorption has more medium to act on.
        clear, _, _ = self._render_glass_path(
            prism=True, prism_ior=2.4, absorption=0.0
        )
        low_ior, _, _ = self._render_glass_path(
            prism=True, prism_ior=1.1, absorption=0.0
        )
        dark, camera, group = self._render_glass_path(
            prism=True, prism_ior=2.4, absorption=0.8
        )
        self.assertLess(float(dark.mean()), float(clear.mean()))
        self.assertFalse(np.array_equal(clear, low_ior))
        camera.capture(group)
        again = np.asarray(camera.get_image().convert("RGB"), dtype=np.int16)
        np.testing.assert_array_equal(dark, again)

    def test_preview_caps_the_refractive_path(self):
        # Fewer panes than PBR_RT_PREVIEW_MAX_PATH_SEGMENTS never reach the cap
        recorded, _, _ = self._render_glass_path(panes=6, preview=False)
        preview, camera, group = self._render_glass_path(panes=6, preview=True)
        self.assertGreater(int(np.abs(recorded - preview).max()), 30)
        camera.capture(group)
        again = np.asarray(camera.get_image().convert("RGB"), dtype=np.int16)
        np.testing.assert_array_equal(preview, again)

    def test_glass_casts_a_faint_tinted_shadow_and_opaque_blocks_fully(self):
        opaque_plain, _, _ = self._render_transparent_shadow(
            transmission=0.0, rt_shadows=False
        )
        opaque_shadow, _, _ = self._render_transparent_shadow(
            transmission=0.0, rt_shadows=True
        )
        glass_plain, _, _ = self._render_transparent_shadow(
            transmission=1.0, rt_shadows=False
        )
        glass_shadow, _, _ = self._render_transparent_shadow(
            transmission=1.0, rt_shadows=True
        )
        opaque_delta = opaque_plain - opaque_shadow
        neutral = (
            opaque_plain.max(axis=2) - opaque_plain.min(axis=2)
        ) < 15
        mask = (np.abs(opaque_delta).max(axis=2) > 10) & neutral
        self.assertGreater(int(mask.sum()), 30)
        # An opaque sphere blocks the key light almost completely.
        opaque_drop = float(opaque_plain[mask].mean() - opaque_shadow[mask].mean())
        self.assertGreater(opaque_drop, 25.0)
        # Glass passes a faint tinted shadow: the red channel drops less.
        glass_delta = glass_plain - glass_shadow
        glass_mask = (np.abs(glass_delta).max(axis=2) > 3) & neutral
        self.assertGreater(int(glass_mask.sum()), 20)
        glass_drop = float(glass_plain[mask].mean() - glass_shadow[mask].mean())
        self.assertLess(glass_drop, opaque_drop)
        red_drop = float(
            glass_plain[..., 0][mask].mean() - glass_shadow[..., 0][mask].mean()
        )
        blue_drop = float(
            glass_plain[..., 2][mask].mean() - glass_shadow[..., 2][mask].mean()
        )
        self.assertLess(red_drop, blue_drop)

    def test_rt_ao_sees_through_glass(self):
        opaque_plain, _, _ = self._render_transparent_shadow(
            transmission=0.0, rt_ao=False, rt_shadows=False, lights=False
        )
        opaque_ao, _, _ = self._render_transparent_shadow(
            transmission=0.0, rt_ao=True, rt_shadows=False, lights=False
        )
        glass_plain, _, _ = self._render_transparent_shadow(
            transmission=1.0, rt_ao=False, rt_shadows=False, lights=False
        )
        glass_ao, _, _ = self._render_transparent_shadow(
            transmission=1.0, rt_ao=True, rt_shadows=False, lights=False
        )
        neutral = (
            opaque_plain.max(axis=2) - opaque_plain.min(axis=2)
        ) < 15
        mask = ((opaque_plain - opaque_ao).max(axis=2) > 3) & neutral
        self.assertGreater(int(mask.sum()), 20)
        opaque_drop = float(opaque_plain[mask].mean() - opaque_ao[mask].mean())
        glass_drop = float(glass_plain[mask].mean() - glass_ao[mask].mean())
        self.assertGreater(opaque_drop, 3.0)
        self.assertLess(glass_drop, opaque_drop * 0.75)
        self.assertGreater(float(glass_ao[mask].mean()), float(opaque_ao[mask].mean()))

    def test_preview_frame_caps_the_transparent_hit_limit(self):
        recorded_four, _, _ = self._render_transparent_layers(
            layers=4, preview=False
        )
        recorded_five, _, _ = self._render_transparent_layers(
            layers=5, preview=False
        )
        preview_five, _, _ = self._render_transparent_layers(
            layers=5, preview=True
        )
        self.assertLess(float(recorded_five.mean()), float(recorded_four.mean()))
        np.testing.assert_array_equal(preview_five, recorded_four)

    def test_rt_reflection_reads_the_hit_instance_color(self):
        red, _, _ = self._render_secondary(rt_reflections=True, target_color="#e23c3c")
        blue, _, _ = self._render_secondary(rt_reflections=True, target_color="#3c5ce2")
        difference = np.abs(red - blue).max(axis=2)
        self.assertGreater(int((difference > 8).sum()), 30)

    def test_partial_hit_scene_updates_match_a_full_upload(self):
        last, camera, group = self._render_secondary(
            rt_reflections=True, resolution=(96, 96)
        )
        target = group.submobjects[-1]
        extra = Sphere(radius=0.5, resolution=(30, 20), color="#40c0ff")
        extra.move_to([1.0, -1.4, 0.6])
        coarse = Sphere(radius=0.8, resolution=(9, 7)).move_to([1.3, 0.3, 1.0])
        fine = Sphere(radius=0.8, resolution=(40, 30)).move_to([1.3, 0.3, 1.0])

        def frame():
            camera.capture(group)
            return np.asarray(camera.get_image().convert("RGB"), dtype=np.int16)

        def remesh(source):
            target.uniforms["resolution"] = source.uniforms["resolution"]
            target.set_data(source.data.copy())

        steps = {
            "material": lambda: target.set_pbr(
                emission="#30ff60", emission_strength=1.0
            ),
            "see-through material": lambda: target.set_pbr(transmission=0.9),
            "opaque material": lambda: target.set_pbr(transmission=0.0),
            "move": lambda: target.shift([0.0, -0.5, 0.2]),
            "fade": lambda: target.set_opacity(0.4),
            "smaller mesh": lambda: remesh(coarse),
            "larger mesh": lambda: remesh(fine),
            "add": lambda: group.add(extra),
            "remove": lambda: group.remove(target),
            "add back": lambda: group.add(target),
        }
        for name, change in steps.items():
            with self.subTest(name):
                change()
                partial = frame()
                self.assertGreater(
                    int((np.abs(partial - last).max(axis=2) > 8).sum()), 20
                )
                camera.renderer.new_generation()
                np.testing.assert_array_equal(partial, frame())
                last = partial

    def test_rt_reflection_fits_large_textures_in_the_atlas(self):
        with tempfile.TemporaryDirectory() as temporary:
            big_path = str(Path(temporary) / "big.png")
            small_path = str(Path(temporary) / "small.png")
            color = np.array([40, 60, 230], dtype=np.uint8)
            Image.fromarray(
                np.full((2048, 2048, 3), color, dtype=np.uint8)
            ).save(big_path)
            Image.fromarray(np.full((2, 2, 3), color, dtype=np.uint8)).save(
                small_path
            )
            big, _, _ = self._render_secondary(
                rt_reflections=True, target_texture=big_path
            )
            small, _, _ = self._render_secondary(
                rt_reflections=True, target_texture=small_path
            )
            ok, report = parity.frames_close(
                big, small, mean_tolerance=2 / 255.0, max_tolerance=8 / 255.0
            )
            self.assertTrue(ok, f"large atlas texture differs: {report}")

    def test_rt_reflection_samples_hit_normal_map(self):
        with tempfile.TemporaryDirectory() as temporary:
            base_path = str(Path(temporary) / "base.png")
            flat_path = str(Path(temporary) / "flat_normal.png")
            tilted_path = str(Path(temporary) / "tilted_normal.png")
            Image.fromarray(
                np.full((2, 2, 3), [200, 200, 200], dtype=np.uint8)
            ).save(base_path)
            Image.fromarray(
                np.full((2, 2, 3), [128, 128, 255], dtype=np.uint8)
            ).save(flat_path)
            Image.fromarray(
                np.full((2, 2, 3), [200, 70, 235], dtype=np.uint8)
            ).save(tilted_path)
            flat, _, _ = self._render_secondary(
                rt_reflections=True,
                target_texture=base_path,
                target_normal_texture=flat_path,
            )
            tilted, _, _ = self._render_secondary(
                rt_reflections=True,
                target_texture=base_path,
                target_normal_texture=tilted_path,
            )
            difference = np.abs(flat - tilted).max(axis=2)
            self.assertGreater(int((difference > 4).sum()), 20)

    def test_rt_reflection_hit_texture_wrap_modes(self):
        with tempfile.TemporaryDirectory() as temporary:
            checker_path = str(Path(temporary) / "checker.png")
            checker = np.zeros((2, 2, 3), dtype=np.uint8)
            checker[0, 0] = [240, 30, 30]
            checker[0, 1] = [30, 240, 30]
            checker[1, 0] = [30, 30, 240]
            checker[1, 1] = [240, 240, 30]
            Image.fromarray(checker).save(checker_path)
            clamped, _, _ = self._render_secondary(
                rt_reflections=True,
                target_texture=checker_path,
                target_uv_scale=2.0,
                target_wrap_repeat=False,
            )
            repeated, _, _ = self._render_secondary(
                rt_reflections=True,
                target_texture=checker_path,
                target_uv_scale=2.0,
                target_wrap_repeat=True,
            )
            difference = np.abs(clamped - repeated).max(axis=2)
            self.assertGreater(int((difference > 8).sum()), 20)

    def test_rt_reflection_samples_blur_rough_mirror(self):
        sharp, _, _ = self._render_secondary(
            rt_reflections=True, mirror_roughness=0.35, reflection_samples=1
        )
        blurred, camera, group = self._render_secondary(
            rt_reflections=True, mirror_roughness=0.35, reflection_samples=16
        )
        difference = np.abs(sharp - blurred).max(axis=2)
        self.assertGreater(int((difference > 4).sum()), 30)
        camera.capture(group)
        again = np.asarray(camera.get_image().convert("RGB"), dtype=np.int16)
        np.testing.assert_array_equal(blurred, again)

    def test_dispersion_changes_refraction_and_is_deterministic(self):
        plain, _, _ = self._render_secondary(
            glass=True,
            rt_reflections=True,
            transmission=1.0,
            ior=1.6,
            dispersion_bench=True,
        )
        dispersed, camera, group = self._render_secondary(
            glass=True,
            rt_reflections=True,
            transmission=1.0,
            ior=1.6,
            abbe=20,
            dispersion_bench=True,
        )
        difference = np.abs(plain - dispersed).max(axis=2)
        # Each spectral band refracts with its own IOR. The stripes give the
        # refracted image edges, so the band spread shows as color fringes.
        self.assertGreater(int((difference > 4).sum()), 100)
        camera.capture(group)
        again = np.asarray(camera.get_image().convert("RGB"), dtype=np.int16)
        np.testing.assert_array_equal(dispersed, again)

    def test_thin_film_tints_the_reflection_and_is_deterministic(self):
        plain, _, _ = self._render_secondary(rt_reflections=True)
        coated, camera, group = self._render_secondary(
            rt_reflections=True, thin_film=(420.0, 1.33)
        )
        difference = np.abs(plain - coated).max(axis=2)
        self.assertGreater(int((difference > 4).sum()), 30)
        camera.capture(group)
        again = np.asarray(camera.get_image().convert("RGB"), dtype=np.int16)
        np.testing.assert_array_equal(coated, again)

    def test_grating_splits_the_transmitted_image(self):
        plain, _, _ = self._render_secondary(
            glass=True,
            rt_reflections=True,
            transmission=1.0,
            ior=1.6,
            dispersion_bench=True,
        )
        diffracted, camera, group = self._render_secondary(
            glass=True,
            rt_reflections=True,
            transmission=1.0,
            ior=1.6,
            dispersion_bench=True,
            grating=(900.0, 1, 0.6),
        )
        difference = np.abs(plain - diffracted).max(axis=2)
        # The orders leave the prism in different directions, so the
        # transmitted image is split instead of a single refracted one.
        self.assertGreater(int((difference > 4).sum()), 50)
        camera.capture(group)
        again = np.asarray(camera.get_image().convert("RGB"), dtype=np.int16)
        np.testing.assert_array_equal(diffracted, again)

    def test_grating_orders_are_colored_and_follow_the_direction(self):
        def card(width, height, position, color=WHITE):
            square = Square3D(side_length=1, resolution=(2, 2), color=color)
            square.set_width(width, stretch=True)
            square.set_height(height, stretch=True)
            square.rotate(PI / 2, axis=RIGHT)
            return square.move_to(position)

        def colored_pixels(direction):
            # A thin white bar on a black wall, seen through a grating
            wall = card(20, 12, [0, 4.1, 0], BLACK)
            bar = card(0.15, 6.0, [0, 4.0, 0])
            bar.set_pbr(emission=WHITE, emission_strength=3.0)
            grating = card(5.0, 3.0, [0, 0, 0])
            grating.set_pbr_material(
                GratingMaterial(spacing=2500, efficiency=0.7, direction=direction)
            )
            camera = Camera(resolution=(160, 90))
            camera.frame.rotate(PI / 2, axis=RIGHT)
            camera.capture(PBRGroup(wall, bar, grating, ray_tracing="on"))
            image = np.asarray(camera.get_image().convert("RGB"), dtype=np.int16)
            return int((np.ptp(image, axis=2) > 40).sum())

        self.assertGreater(colored_pixels(RIGHT), 100)
        # Spread along the bar, every order lands back on it
        self.assertLess(colored_pixels(OUT), 20)

    def test_one_spectral_band_matches_the_plain_refraction(self):
        plain, _, _ = self._render_secondary(
            glass=True, rt_reflections=True, transmission=1.0, ior=1.6
        )
        one_band, _, _ = self._render_secondary(
            glass=True,
            rt_reflections=True,
            transmission=1.0,
            ior=1.6,
            abbe=20,
            spectral_samples=1,
        )
        np.testing.assert_array_equal(plain, one_band)

    def test_rt_denoise_settings_are_adjustable_and_disableable(self):
        def noise(image: np.ndarray) -> float:
            luma = image.astype(np.float32).mean(axis=2) / 255.0
            laplacian = np.abs(
                4 * luma[1:-1, 1:-1]
                - luma[:-2, 1:-1]
                - luma[2:, 1:-1]
                - luma[1:-1, :-2]
                - luma[1:-1, 2:]
            )
            return float(laplacian[30:100, 35:90].mean())

        common = dict(
            rt_reflections=True,
            mirror_roughness=0.35,
            reflection_samples=1,
            rt_ao=True,
            resolution=(144, 144),
        )
        default_image, _, _ = self._render_secondary(**common)
        disabled_image, _, _ = self._render_secondary(
            **common, post_effects=[RTDenoise(enabled=False)]
        )
        tuned_image, camera, group = self._render_secondary(
            **common,
            post_effects=[RTDenoise(levels=4, noise_sigma=6.0)],
        )
        self.assertLess(noise(default_image), noise(disabled_image))
        self.assertFalse(np.array_equal(default_image, tuned_image))
        camera.capture(group)
        again = np.asarray(camera.get_image().convert("RGB"), dtype=np.int16)
        np.testing.assert_array_equal(tuned_image, again)

        plain, _, _ = self._render_secondary(mode="off", resolution=(64, 64))
        ignored, _, _ = self._render_secondary(
            mode="off", resolution=(64, 64), post_effects=[RTDenoise(levels=4)]
        )
        np.testing.assert_array_equal(plain, ignored)

    def test_rt_denoise_msaa_and_post_effects_are_deterministic(self):
        image, camera, group = self._render_secondary(
            rt_reflections=True,
            mirror_roughness=0.35,
            reflection_samples=8,
            rt_ao=True,
            samples=4,
            resolution=(96, 96),
            post_effects=[RTDenoise(levels=3), Bloom(intensity=0.6, threshold=0.5, radius=3.0)],
        )
        self.assertTrue(camera.renderer.ray_tracing_active)
        self.assertGreater(int(image.max()), 0)
        camera.capture(group)
        again = np.asarray(camera.get_image().convert("RGB"), dtype=np.int16)
        np.testing.assert_array_equal(image, again)

    def test_atrous_denoise_is_closer_to_a_converged_frame(self):
        common = dict(
            rt_reflections=True,
            mirror_roughness=0.35,
            rt_ao=True,
            resolution=(144, 144),
        )
        for samples in (1, 4):
            with self.subTest(samples=samples):
                setup = dict(common, samples=samples)
                _, camera, group = self._render_secondary(
                    **setup, post_effects=[RTDenoise(enabled=False)]
                )

                def capture():
                    camera.capture(group)
                    return np.asarray(camera.get_image().convert("RGB"), dtype=float)

                converged = 0.0
                for seed in range(16):
                    group.set_pbr(sample_seed=float(seed), rt_reflection_samples=32)
                    converged = converged + capture() / 16

                def error(image):
                    return float(np.sqrt(((image - converged) ** 2).mean()))

                noisy = dict(setup, reflection_samples=4)
                raw, _, _ = self._render_secondary(
                    **noisy, post_effects=[RTDenoise(enabled=False)]
                )
                atrous, camera, group = self._render_secondary(**noisy)
                # Measured: 0.71 to 0.74 of the unfiltered error
                self.assertLess(error(atrous), 0.85 * error(raw))
                np.testing.assert_array_equal(atrous, capture())

    def test_a_hidden_fill_does_not_keep_the_denoiser_from_a_surface(self):
        # Behind the floor, so only the stencil bit of the floor could change
        hidden = Square(side_length=20.0, fill_color=RED, fill_opacity=1.0, stroke_width=0)
        hidden.move_to([0.0, 0.0, -3.0]).apply_depth_test()
        images = {}
        for denoised in (False, True):
            for extra in ((), (hidden,)):
                camera, group = self._noisy_scene(samples=1, rt_shadows=True)
                camera.post_processing_effects[0].set_params(strength=float(denoised))
                camera.capture(group, *extra)
                images[denoised, bool(extra)] = np.asarray(camera.get_image()).copy()
        self.assertFalse(np.array_equal(images[False, False], images[True, False]))
        for denoised in (False, True):
            np.testing.assert_array_equal(images[denoised, False], images[denoised, True])

    @staticmethod
    def _noisy_scene(samples=4, **rt):
        camera = Camera(resolution=(192, 192), samples=samples)
        camera.set_lighting(
            ambient_intensity=0.4, key=Light([-3, -2, 5], intensity=1.2, radius=1.0)
        )
        floor = Square3D(side_length=8, resolution=(2, 2), color="#999999")
        ball = Sphere(radius=1.0, resolution=(32, 20), color="#cccccc")
        ball.move_to([0, 0, 1.2])
        group = PBRGroup(
            floor, ball,
            default_material=PBRMaterial(metallic=0.5, roughness=0.4),
            ray_tracing="on",
        )
        group.set_pbr(**{"rt_shadows": False, **rt})
        # Filters nothing, but has the noise measured
        camera.add_post_processing_effect(RTDenoise(strength=1e-6))
        return camera, group

    def test_atrous_is_given_the_noise_of_the_samples(self):
        """The shader's estimate of one frame against the spread over many seeds."""
        for kind in ("rt_shadows", "rt_ao", "rt_reflections", "lamp"):
            for samples in (1, 4):
                with self.subTest(kind=kind, samples=samples):
                    if kind == "lamp":
                        # Its soft shadows are what is noisy, with no other light
                        camera, group = self._noisy_scene(samples, rt_shadows=True)
                        camera.key_light.intensity = 0.0
                        lamp = Sphere(radius=0.4, resolution=(24, 12)).move_to([2, -1, 1.5])
                        group.add(lamp.set_pbr_material(
                            PBRMaterial(emission=WHITE, emission_strength=8.0)
                        ))
                    else:
                        camera, group = self._noisy_scene(samples, **{kind: True})
                    images, noise = [], []
                    for seed in range(12):
                        group.set_pbr(sample_seed=float(seed))
                        camera.capture(group)
                        image = camera.get_image().convert("RGB")
                        light = srgb_to_linear(np.asarray(image, dtype=float) / 255)
                        # As compared_light in color_space.wgsl
                        images.append(np.sqrt(light / (1 + light)))
                        noise.append(camera.renderer.temporal_buffer("noise"))
                    spread = np.var(images, axis=0, ddof=1).sum(axis=-1)
                    noise = np.mean(noise, axis=0)

                    def blocks(pixels):
                        return pixels.reshape(12, 16, 12, 16).mean(axis=(1, 3)).ravel()

                    spread, noise = blocks(spread), blocks(noise)
                    ratio = noise.sum() / spread.sum()
                    self.assertGreater(ratio, 0.5)
                    # The even samples of a lamp are 4 to 6 times better than they tell,
                    # but correcting that left more error in the denoised picture
                    self.assertLess(ratio, 6.0 if kind == "lamp" else 2.5)
                    self.assertGreater(np.corrcoef(spread, noise)[0, 1], 0.7)

    def test_atrous_ignores_what_covers_a_noisy_surface(self):
        camera, group = self._noisy_scene(rt_shadows=True, rt_ao=True)
        # In front of the ball's shadow: raster PBR, see-through PBR, text, an image
        raster = Sphere(radius=0.6, resolution=(24, 16), color=BLUE)
        raster.set_pbr_material(PBRMaterial(roughness=0.5)).move_to([1.6, 1.4, 2.0])
        pane = Square3D(side_length=1.0, resolution=(2, 2), color=WHITE)
        pane.set_opacity(0.5).move_to([-1.6, 1.4, 1.0])
        group.add(pane)
        label = Square(side_length=1.0, fill_color=WHITE, fill_opacity=1, stroke_width=4)
        label.move_to([1.6, -1.4, 2.0])
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "gray.png"
            Image.new("RGB", (8, 8), (200, 200, 200)).save(path)
            image = UniqueImage(str(path), height=1.0)
            image.image.load()
        image.move_to([-1.6, -1.4, 2.0])
        mobjects = (group, raster, label, image)

        def capture():
            camera.capture(*mobjects)
            return np.asarray(camera.get_image().convert("RGB"), dtype=int)

        def shown(mob):
            """Pixels well inside of what ``mob`` alone covers."""
            camera.background_rgba = [0.0] * 4
            camera.capture(mob)
            mask = np.asarray(camera.get_image())[..., 3] > 254
            camera.background_rgba = [0.0, 0.0, 0.0, 1.0]
            for _ in range(2):
                mask[1:-1, 1:-1] &= (
                    mask[:-2, 1:-1] & mask[2:, 1:-1] & mask[1:-1, :-2] & mask[1:-1, 2:]
                )
            self.assertGreater(int(mask.sum()), 50)
            return mask

        raw = capture()
        noise = camera.renderer.temporal_buffer("noise")
        self.assertGreater(float(noise.max()), 0.0)
        masks = {mob: shown(mob) for mob in (raster, label, image)}
        self.assertEqual(float(noise[masks[raster]].max()), 0.0)
        camera.post_processing_effects[0].set_strength(1.0)
        filtered = capture()
        self.assertFalse(np.array_equal(raw, filtered))
        for mask in masks.values():
            np.testing.assert_allclose(filtered[mask], raw[mask], atol=1)

    def test_a_fill_lying_on_a_noisy_surface_is_not_denoised(self):
        """Fills clear the PBR mark, or the noisy floor blends into their rim."""
        for samples in (1, 4):
            with self.subTest(samples=samples):
                camera, group = self._noisy_scene(
                    samples, rt_shadows=True, rt_ao=True,
                    rt_shadow_samples=1, rt_ao_samples=1,
                )
                denoise = camera.post_processing_effects[0]
                denoise.set_noise_sigma(16.0)
                label = Square(
                    side_length=1.0, fill_color="#333333", fill_opacity=1, stroke_width=0
                ).move_to([1.2, 0.8, 0.01])

                def capture(*mobjects):
                    camera.capture(*mobjects)
                    return np.asarray(camera.get_image(), dtype=int)

                camera.background_rgba = [0.0] * 4
                inside = capture(label)[..., 3] > 254
                self.assertGreater(int(inside.sum()), 100)
                camera.background_rgba = [0.0, 0.0, 0.0, 1.0]
                raw = capture(group, label)
                denoise.set_strength(1.0)
                filtered = capture(group, label)
                self.assertGreater(np.abs(filtered - raw)[~inside].max(), 20)
                # About 10 steps off if the mark stays
                np.testing.assert_allclose(filtered[inside], raw[inside], atol=1)

    def test_atrous_is_given_the_colors_without_shadows(self):
        """They match a frame that traces nothing, whatever the samples."""
        rays = {"rt_shadows": True, "rt_ao": True, "rt_reflections": True}
        for samples in (1, 4):
            with self.subTest(samples=samples):
                camera, group = self._noisy_scene(samples, **rays)
                camera.capture(group)
                given = camera.renderer.temporal_buffer("unshadowed")
                group.set_pbr(**dict.fromkeys(rays, False))
                camera.capture(group)
                plain = np.asarray(camera.get_image().convert("RGB"), dtype=float)
                given = linear_to_srgb(np.minimum(given[..., :3], 1.0))
                np.testing.assert_allclose(given * 255, plain, atol=1.5)

    def test_denoising_depends_on_the_exposed_light(self):
        """Dim light with a high exposure is the same picture, denoised the same."""
        off = Light([0, 0, 5], intensity=0.0)

        def render(factor, strength=1.0):
            camera, group = self._noisy_scene(rt_shadows=True, rt_ao=True)
            # Smoother surfaces reflect a sky that no light changes
            group.set_pbr(metallic=0.0, roughness=1.0)
            camera.set_lighting(
                ambient_intensity=0.4 * factor, fill=off, rim=off,
                key=Light([-3, -2, 5], intensity=1.2 * factor, radius=1.0),
            )
            camera.set_exposure(1 / factor)
            camera.post_processing_effects[0].set_strength(strength)
            camera.capture(group)
            return np.asarray(camera.get_image().convert("RGB"), dtype=float)

        filtered = render(1.0)
        self.assertGreater(np.abs(filtered - render(1.0, 0.0)).max(), 3)
        np.testing.assert_allclose(render(1 / 64), filtered, atol=1)

    def test_atrous_smooths_soft_shadows_but_not_the_texture_in_them(self):
        # About one texel per pixel, as in a detailed model
        grain = np.random.default_rng(0).choice([90, 110, 130], size=(192, 192))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "grain.png"
            Image.fromarray(grain.astype(np.uint8)).convert("RGB").save(path)
            self._check_texture_in_shadow(str(path))

    def _check_texture_in_shadow(self, texture):
        camera, group = self._noisy_scene()
        floor = TexturedSurface(Square3D(side_length=8, resolution=(2, 2)), texture)
        floor.pbr_eligible = True
        group = PBRGroup(
            floor, group.submobjects[1],
            default_material=PBRMaterial(metallic=0.0, roughness=0.8),
            ray_tracing="on",
        )

        def capture(samples, seed=0.0):
            group.set_pbr(
                rt_shadows=True, rt_ao=True, sample_seed=seed,
                rt_shadow_samples=samples, rt_ao_samples=samples,
            )
            camera.capture(group)
            return np.asarray(camera.get_image().convert("L"), dtype=float)

        converged = np.mean([capture(32, float(seed)) for seed in range(12)], axis=0)
        raw = capture(4)
        camera.post_processing_effects[0].set_strength(1.0)
        filtered = capture(4)

        def error(image):
            return float(np.sqrt(((image - converged) ** 2).mean()))

        def fine_detail(image):
            steps = [(step, axis) for step in (1, -1) for axis in (0, 1)]
            return image - sum(np.roll(image, *step) for step in steps) / 4

        # Without the ratio to the unshadowed color it was no closer than the raw frame
        self.assertLess(error(filtered), 0.5 * error(raw))
        detail = fine_detail(converged)
        kept = float((fine_detail(filtered) * detail).sum() / (detail * detail).sum())
        self.assertGreater(kept, 0.95)

    def test_glass_without_ray_tracing_builds_nothing_for_rays(self):
        clear, camera0, _ = self._render_secondary(
            glass=True, mode="off", rt_reflections=False, transmission=0.0
        )
        tinted, camera1, _ = self._render_secondary(
            glass=True, mode="off", rt_reflections=True, transmission=1.0
        )
        self.assertGreater(np.abs(clear.astype(float) - tinted).max(), 20)
        self.assertFalse(camera0.renderer.ray_tracing_active)
        self.assertFalse(camera1.renderer.ray_tracing_active)
        self.assertEqual(camera0.renderer.acceleration_info["instances"], 0)
        self.assertEqual(camera1.renderer.acceleration_info["instances"], 0)


if __name__ == "__main__":
    unittest.main()
