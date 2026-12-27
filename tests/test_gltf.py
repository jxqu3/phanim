import base64
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

TESTS = Path(__file__).parent
FIXTURES = TESTS / "fixtures"
if str(TESTS) not in sys.path:
    sys.path.insert(0, str(TESTS))

import parity

from phanimlib import _phanim
from phanimlib import Light
from phanimlib.camera.camera import Camera
from phanimlib.mobject.mobject import PBRGroup, PBRMaterial
from phanimlib.mobject.types.surface import ThreeDModel
from phanimlib.mobject.types.three_d_model import GLTFModel, TriangleMeshSurface
from phanimlib.scene.scene import Scene

TRIANGLE = str(FIXTURES / "gltf_triangle.gltf")
CUBE = str(FIXTURES / "gltf_cube.glb")


def _write_triangle_gltf(path: Path, material: dict, image_png: bytes | None = None) -> None:
    """Write a one-triangle glTF with the given material and optional image."""
    positions = np.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32
    )
    indices = np.array([0, 1, 2], dtype=np.uint16)
    blob = positions.tobytes() + indices.tobytes()
    blob += b"\0" * (-len(blob) % 4)
    views = [
        {"buffer": 0, "byteOffset": 0, "byteLength": positions.nbytes},
        {"buffer": 0, "byteOffset": positions.nbytes, "byteLength": indices.nbytes},
    ]
    accessors = [
        {
            "bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3",
            "min": [0.0, 0.0, 0.0], "max": [1.0, 1.0, 0.0],
        },
        {"bufferView": 1, "componentType": 5123, "count": 3, "type": "SCALAR"},
    ]
    document = {
        "asset": {"version": "2.0"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0}],
        "meshes": [{
            "primitives": [{
                "mode": 4,
                "attributes": {"POSITION": 0},
                "indices": 1,
                "material": 0,
            }],
        }],
        "materials": [material],
        "bufferViews": views,
        "accessors": accessors,
    }
    if image_png is not None:
        offset = len(blob)
        blob += image_png
        views.append({"buffer": 0, "byteOffset": offset, "byteLength": len(image_png)})
        document["images"] = [{"bufferView": len(views) - 1, "mimeType": "image/png"}]
        document["textures"] = [{"source": 0}]
    blob += b"\0" * (-len(blob) % 4)
    document["buffers"] = [{
        "byteLength": len(blob),
        "uri": "data:application/octet-stream;base64,"
        + base64.b64encode(blob).decode("ascii"),
    }]
    path.write_text(json.dumps(document), encoding="utf-8")


def _one_pixel_png() -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (1, 1), (255, 255, 255)).save(buffer, format="PNG")
    return buffer.getvalue()


def _write_vertex_color_uv_gltf(path: Path, tex_coord: int) -> None:
    """One triangle with TEXCOORD_0, TEXCOORD_1 and linear COLOR_0."""
    positions = np.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32
    )
    indices = np.array([0, 1, 2], dtype=np.uint16)
    uv0 = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    uv1 = np.array([[0.25, 0.5], [0.75, 0.5], [0.25, 0.9]], dtype=np.float32)
    colors = np.array(
        [
            [1.0, 0.5, 0.25, 1.0],
            [0.5, 1.0, 0.5, 0.5],
            [0.25, 0.5, 1.0, 0.25],
        ],
        dtype=np.float32,
    )
    chunks = [positions, indices, uv0, uv1, colors]
    blob = b""
    views = []
    for chunk in chunks:
        while len(blob) % 4 != 0:
            blob += b"\0"
        views.append({
            "buffer": 0, "byteOffset": len(blob), "byteLength": chunk.nbytes,
        })
        blob += chunk.tobytes()
    while len(blob) % 4 != 0:
        blob += b"\0"
    document = {
        "asset": {"version": "2.0"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0}],
        "meshes": [{
            "primitives": [{
                "mode": 4,
                "attributes": {
                    "POSITION": 0,
                    "TEXCOORD_0": 2,
                    "TEXCOORD_1": 3,
                    "COLOR_0": 4,
                },
                "indices": 1,
                "material": 0,
            }],
        }],
        "materials": [{
            "alphaMode": "MASK",
            "pbrMetallicRoughness": {
                "baseColorFactor": [0.8, 0.5, 1.0, 0.8],
                "baseColorTexture": {"index": 0, "texCoord": tex_coord},
            },
        }],
        "textures": [{"source": 0}],
        "images": [{
            "uri": "data:image/png;base64,"
            + base64.b64encode(_one_pixel_png()).decode("ascii"),
        }],
        "bufferViews": views,
        "accessors": [
            {
                "bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3",
                "min": [0.0, 0.0, 0.0], "max": [1.0, 1.0, 0.0],
            },
            {"bufferView": 1, "componentType": 5123, "count": 3, "type": "SCALAR"},
            {"bufferView": 2, "componentType": 5126, "count": 3, "type": "VEC2"},
            {"bufferView": 3, "componentType": 5126, "count": 3, "type": "VEC2"},
            {"bufferView": 4, "componentType": 5126, "count": 3, "type": "VEC4"},
        ],
        "buffers": [{
            "byteLength": len(blob),
            "uri": "data:application/octet-stream;base64,"
            + base64.b64encode(blob).decode("ascii"),
        }],
    }
    path.write_text(json.dumps(document), encoding="utf-8")


class GLTFParserTests(unittest.TestCase):
    def setUp(self):
        _phanim.import_clear_gltf_cache()

    def tearDown(self):
        _phanim.import_clear_gltf_cache()

    def test_triangle_gltf_geometry_material_and_image(self):
        scene = _phanim.import_gltf(TRIANGLE)
        self.assertEqual(len(scene["nodes"]), 2)
        root, child = scene["nodes"]
        self.assertEqual(root["name"], "root")
        self.assertEqual(root["children"], [1])
        self.assertEqual(child["parent"], 0)
        self.assertEqual(child["mesh"], 0)
        # glTF matrices are column-major: translation sits in the last column.
        self.assertEqual(child["transform"][12], 1.0)
        self.assertEqual(root["transform"][13], 2.0)

        mesh = scene["meshes"][0]
        self.assertEqual(mesh["name"], "paint_triangle")
        primitive = mesh["primitives"][0]
        self.assertEqual(primitive["mode"], 4)
        self.assertEqual(len(primitive["positions"]), 9)
        self.assertEqual(list(primitive["indices"]), [0, 1, 2])
        self.assertEqual(primitive["material"], 0)
        np.testing.assert_allclose(
            primitive["normals"].reshape(-1, 3), [[0, 0, 1]] * 3
        )
        np.testing.assert_allclose(
            primitive["uvs"].reshape(-1, 2), [[0, 0], [1, 0], [0, 1]]
        )

        material = scene["materials"][0]
        self.assertEqual(material["name"], "paint")
        np.testing.assert_allclose(
            material["base_color_factor"], [0.8, 0.2, 0.1, 1.0]
        )
        self.assertAlmostEqual(material["metallic"], 0.2)
        self.assertAlmostEqual(material["roughness"], 0.6)
        np.testing.assert_allclose(material["emissive"], [0.1, 0.05, 0.0])
        self.assertEqual(material["alpha_mode"], "OPAQUE")
        self.assertTrue(material["double_sided"])
        self.assertEqual(material["base_color_texture"], 0)
        self.assertIsNone(material["normal_texture"])

        texture = scene["textures"][0]
        self.assertEqual(texture["image"], 0)
        image = scene["images"][0]
        self.assertEqual(image["mime_type"], "image/png")
        self.assertTrue(bytes(image["bytes"]).startswith(b"\x89PNG"))

    def test_glb_cube_has_two_primitives_and_materials(self):
        scene = _phanim.import_gltf(CUBE)
        primitive_count = len(scene["meshes"][0]["primitives"])
        self.assertEqual(primitive_count, 2)
        self.assertEqual(len(scene["materials"]), 2)
        first, second = scene["materials"]
        self.assertEqual(first["name"], "metal")
        self.assertAlmostEqual(first["metallic"], 1.0)
        self.assertAlmostEqual(first["roughness"], 0.2)
        self.assertEqual(second["name"], "matte")
        self.assertAlmostEqual(second["metallic"], 0.0)
        self.assertAlmostEqual(second["roughness"], 0.9)
        # No normals/uvs in this fixture, so indexed geometry still loads.
        primitive = scene["meshes"][0]["primitives"][0]
        self.assertEqual(len(primitive["positions"]), 3 * 4 * 3)
        self.assertEqual(len(primitive["indices"]), 3 * 6)

    def test_cache_hit_and_clear(self):
        _phanim.import_clear_gltf_cache()
        self.assertEqual(_phanim.import_gltf_cache_size(), 0)
        _phanim.import_gltf(TRIANGLE)
        size = _phanim.import_gltf_cache_size()
        self.assertEqual(size, 1)
        _phanim.import_gltf(TRIANGLE)
        self.assertEqual(_phanim.import_gltf_cache_size(), size)
        _phanim.import_clear_gltf_cache()
        self.assertEqual(_phanim.import_gltf_cache_size(), 0)

    def test_invalid_input_raises(self):
        with self.assertRaises(Exception):
            _phanim.import_gltf(str(FIXTURES / "missing.gltf"))
        bad = FIXTURES / "_invalid.gltf"
        bad.write_text("not a gltf", encoding="utf-8")
        try:
            with self.assertRaises(Exception):
                _phanim.import_gltf(str(bad))
        finally:
            bad.unlink(missing_ok=True)


class GLTFModelTests(unittest.TestCase):
    def test_triangle_child_count_and_name(self):
        model = GLTFModel(TRIANGLE, height=2)
        self.assertEqual(len(model.submobjects), 1)
        surface = model.submobjects[0]
        self.assertIsInstance(surface, TriangleMeshSurface)
        self.assertEqual(surface.name, "triangle")
        self.assertEqual(surface.get_num_points(), 3)
        self.assertEqual(surface.get_resolution(), (0, 0))
        self.assertEqual(surface.verts_per_record, 1)
        self.assertEqual(surface.shader_file, "gltf_surface.wgsl")
        np.testing.assert_allclose(
            surface.data["im_coords"],
            [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]],
            atol=1e-6,
        )
        # The fixture's texture has no sampler, and glTF's default wrap is repeat.
        self.assertEqual(surface._texture_wrap, "repeat,repeat")
        self.assertEqual(
            set(surface.data.dtype.names),
            {"mesh_point", "normal", "im_coords", "opacity", "rgba"},
        )
        self.assertIn(
            "///// INSERT TRIANGLE NORMAL OVERRIDE /////",
            surface.shader_code_replacements,
        )

    def test_y_up_conversion_and_height(self):
        model = GLTFModel(TRIANGLE, height=2)
        # glTF +Y (up) became Phanim +Z, so the triangle that stood in the
        # glTF XY plane lies flat in Phanim's XZ plane (height 0 along Y).
        self.assertAlmostEqual(model.get_width(), 1.0, places=5)
        self.assertAlmostEqual(model.get_depth(), 1.0, places=5)
        self.assertAlmostEqual(model.get_height(), 0.0, places=5)
        self.assertAlmostEqual(model.get_center()[2], 0.0, places=5)
        surface = model.submobjects[0]
        # Node translation (1, 2, 0) plus Y-up->Z-up puts the points at
        # x in [1, 2], y = 0, z in [2, 3]; center() shifts them to origin.
        expected = np.array([
            [-0.5, 0.0, -0.5],
            [0.5, 0.0, -0.5],
            [-0.5, 0.0, 0.5],
        ])
        np.testing.assert_allclose(surface.get_points(), expected, atol=1e-5)
        # The stored glTF normal +Z maps to Phanim -Y.
        np.testing.assert_allclose(
            surface.data["normal"][0], [0.0, -1.0, 0.0], atol=1e-5
        )

    def test_material_mapping_and_textures(self):
        model = GLTFModel(TRIANGLE, height=2)
        surface = model.submobjects[0]
        np.testing.assert_allclose(
            surface.uniforms["pbr_params"], [0.2, 0.6, 0.5, 1.0], atol=1e-6
        )
        np.testing.assert_allclose(
            surface.uniforms["pbr_emission"], [0.1, 0.05, 0.0, 1.0], atol=1e-6
        )
        np.testing.assert_allclose(
            surface.uniforms["gltf_options"], [1.0, 0.0, 1.0, 1.0], atol=1e-6
        )
        np.testing.assert_allclose(
            surface.data["rgba"][0], [0.8, 0.2, 0.1, 1.0], atol=1e-6
        )
        self.assertEqual(
            list(surface.textures),
            [
                "BaseColorTexture",
                "MetallicRoughnessTexture",
                "NormalTexture",
                "EmissiveTexture",
                "OcclusionTexture",
            ],
        )
        base_path = Path(surface.textures["BaseColorTexture"].path)
        self.assertTrue(base_path.exists())
        self.assertTrue(base_path.read_bytes().startswith(b"\x89PNG"))
        # Missing textures point at cached neutral one-pixel images.
        normal_path = surface.textures["NormalTexture"].path
        self.assertTrue(Path(normal_path).exists())
        self.assertEqual(Path(normal_path).name, "neutral_NormalTexture.png")

    def test_vertex_colors_and_non_zero_uv_set(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "colored.gltf"
            _write_vertex_color_uv_gltf(path, tex_coord=1)
            scene = _phanim.import_gltf(str(path))
            primitive = scene["meshes"][0]["primitives"][0]
            np.testing.assert_allclose(
                np.asarray(primitive["uvs"]).reshape(-1, 2),
                [[0.25, 0.5], [0.75, 0.5], [0.25, 0.9]],
            )
            np.testing.assert_allclose(
                np.asarray(primitive["colors"]).reshape(-1, 4),
                [[1.0, 0.5, 0.25, 1.0], [0.5, 1.0, 0.5, 0.5],
                 [0.25, 0.5, 1.0, 0.25]],
            )
            surface = GLTFModel(str(path), height=2).submobjects[0]
            np.testing.assert_allclose(
                surface.data["im_coords"],
                [[0.25, 0.5], [0.75, 0.5], [0.25, 0.9]],
                atol=1e-6,
            )
            expected = np.array([
                [0.8 * 1.0, 0.5 * 0.5, 1.0 * 0.25, 0.8 * 1.0],
                [0.8 * 0.5, 0.5 * 1.0, 1.0 * 0.5, 0.8 * 0.5],
                [0.8 * 0.25, 0.5 * 0.5, 1.0 * 1.0, 0.8 * 0.25],
            ])
            np.testing.assert_allclose(surface.data["rgba"], expected, atol=1e-6)

    def test_opaque_material_ignores_base_color_alpha(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "opaque.gltf"
            _write_triangle_gltf(path, {
                "alphaMode": "OPAQUE",
                "pbrMetallicRoughness": {
                    "baseColorFactor": [1.0, 0.0, 0.0, 0.4],
                },
            })
            surface = GLTFModel(str(path), height=2).submobjects[0]
            self.assertAlmostEqual(float(surface.data["rgba"][0, 0]), 1.0)
            self.assertAlmostEqual(float(surface.data["rgba"][0, 3]), 1.0)

    def test_cube_two_materials(self):
        model = GLTFModel(CUBE, height=2)
        self.assertEqual(len(model.submobjects), 2)
        first, second = model.submobjects
        self.assertAlmostEqual(first.uniforms["pbr_params"][0], 1.0)
        self.assertAlmostEqual(first.uniforms["pbr_params"][1], 0.2)
        self.assertAlmostEqual(second.uniforms["pbr_params"][0], 0.0)
        self.assertAlmostEqual(second.uniforms["pbr_params"][1], 0.9)
        self.assertAlmostEqual(model.get_height(), 2.0, places=5)
        # No normals in the fixture: the shader keeps the cross-product path.
        self.assertEqual(first.shader_code_replacements, {})
        # No textures on the fixture, so the draw keeps the clamp sampler.
        self.assertEqual(first._texture_wrap, "clamp,clamp")

    def test_pbr_group_keeps_gltf_factors_and_emission(self):
        model = GLTFModel(TRIANGLE, height=2)
        surface = model.submobjects[0]
        original_params = surface.uniforms["pbr_params"].copy()
        original_emission = surface.uniforms["pbr_emission"].copy()
        original_color = surface.data["rgba"].copy()
        PBRGroup(
            model,
            default_material=PBRMaterial(
                metallic=0.9, roughness=0.1, emission=[1.0, 0.0, 0.0],
                emission_strength=2.0, base_color=[0.0, 1.0, 0.0],
            ),
        )
        np.testing.assert_allclose(surface.uniforms["pbr_params"], original_params)
        np.testing.assert_allclose(surface.uniforms["pbr_emission"], original_emission)
        np.testing.assert_allclose(surface.data["rgba"], original_color)
        np.testing.assert_allclose(original_params, [0.2, 0.6, 0.5, 1.0], atol=1e-6)
        np.testing.assert_allclose(original_emission, [0.1, 0.05, 0.0, 1.0], atol=1e-6)

    def test_material_override(self):
        override = PBRMaterial(metallic=0.33, roughness=0.44)
        model = GLTFModel(CUBE, height=2, material_override=override)
        for surface in model.submobjects:
            self.assertAlmostEqual(surface.uniforms["pbr_params"][0], 0.33, places=5)
            self.assertAlmostEqual(surface.uniforms["pbr_params"][1], 0.44, places=5)
            self.assertEqual(surface.uniforms["pbr_params"][3], 1.0)

    def test_height_must_be_positive(self):
        with self.assertRaises(ValueError):
            GLTFModel(CUBE, height=0)
        with self.assertRaises(ValueError):
            GLTFModel(CUBE, height=float("nan"))

    def test_three_d_model_dispatches_by_suffix(self):
        model = ThreeDModel(CUBE, height=2)
        self.assertIsInstance(model, GLTFModel)
        self.assertEqual(len(model.submobjects), 2)

    def test_empty_model_raises(self):
        empty = FIXTURES / "_empty.gltf"
        empty.write_text(
            '{"asset":{"version":"2.0"},"nodes":[],"meshes":[],'
            '"scenes":[{"nodes":[]}],"scene":0}',
            encoding="utf-8",
        )
        try:
            with self.assertRaises(ValueError):
                GLTFModel(str(empty), height=2)
        finally:
            empty.unlink(missing_ok=True)

    def test_copy_become_and_pbr_group(self):
        model = GLTFModel(CUBE, height=2)
        clone = model.copy()
        self.assertEqual(len(clone.submobjects), 2)
        np.testing.assert_allclose(
            clone.submobjects[0].uniforms["pbr_params"],
            model.submobjects[0].uniforms["pbr_params"],
        )
        self.assertEqual(
            clone.submobjects[0].shader_code_replacements,
            model.submobjects[0].shader_code_replacements,
        )
        # A PBRGroup is a shading scope: glTF surfaces keep their imported
        # material instead of taking the group's default.
        group = PBRGroup(model, default_material=PBRMaterial(metallic=0.77))
        self.assertAlmostEqual(model.submobjects[0].get_pbr()[0], 1.0, places=5)
        model.submobjects[0].set_pbr_material(PBRMaterial(metallic=0.77))
        self.assertAlmostEqual(model.submobjects[0].get_pbr()[0], 0.77, places=5)
        model.submobjects[0].clear_pbr_material()
        self.assertAlmostEqual(model.submobjects[0].get_pbr()[0], 1.0, places=5)

        saved = GLTFModel(CUBE, height=2)
        model.become(saved)
        self.assertAlmostEqual(model.submobjects[0].get_pbr()[0], 1.0, places=5)
        self.assertEqual(len(model.submobjects), 2)


class GLTFSeekScene(Scene):
    def construct(self):
        self.model = GLTFModel(CUBE, height=2)
        self.add(self.model)
        self.wait(0.5)
        self.model.set_pbr(metallic=0.1, roughness=0.95)
        self.wait(0.5)


class GLTFSnapshotTests(unittest.TestCase):
    def test_timeline_seek_restores_gltf_material_uniforms(self):
        scene = GLTFSeekScene(
            camera_config={"fps": 10},
            file_writer_config={"write_to_movie": False, "quiet": True},
        )
        scene.setup()
        scene.timeline.begin_recording()
        scene.construct()
        scene.timeline.finish_recording()
        scene.seek(0.25)
        first = scene.model.submobjects[0]
        np.testing.assert_allclose(first.get_pbr(), [1.0, 0.2, 0.5, 1.0], atol=1e-5)
        scene.seek(0.75)
        np.testing.assert_allclose(first.get_pbr(), [0.1, 0.95, 0.5, 1.0], atol=1e-5)
        scene.seek(0.25)
        np.testing.assert_allclose(first.get_pbr(), [1.0, 0.2, 0.5, 1.0], atol=1e-5)


@unittest.skipUnless(parity.gpu_available(), "no GPU adapter available")
class GLTFRenderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.enterClassContext(parity.shared_renderer())

    def test_cube_renders_two_material_primitives(self):
        camera = Camera(resolution=(128, 128))
        model = GLTFModel(CUBE, height=2)
        PBRGroup(model, default_material=PBRMaterial(metallic=0.5, roughness=0.5))
        camera.frame.reorient(30, 70)
        camera.capture(model)
        image = np.asarray(camera.get_image().convert("RGB"), dtype=np.int16)
        self.assertGreater(float(image.std()), 1.0)
        # Both materials shade differently, so the frame is not a flat block.
        self.assertGreater(len(np.unique(image.reshape(-1, 3), axis=0)), 8)

    def test_mask_material_draws_opaque_once_it_passes_the_cutoff(self):
        def render(factor_alpha: float) -> np.ndarray:
            with tempfile.TemporaryDirectory() as temporary:
                path = Path(temporary) / "mask.gltf"
                _write_triangle_gltf(path, {
                    "alphaMode": "MASK",
                    "alphaCutoff": 0.25,
                    "pbrMetallicRoughness": {
                        "baseColorFactor": [1.0, 0.0, 0.0, factor_alpha],
                        "metallicFactor": 0.0,
                        "roughnessFactor": 1.0,
                    },
                })
                camera = Camera(resolution=(48, 48))
                camera.frame.reorient(20, 70)
                camera.capture(GLTFModel(str(path), height=2))
                image = np.asarray(camera.get_image().convert("RGB"), dtype=np.int16)
                self.assertGreater(int(image.max()), 0)
                return image

        # 0.5 passes the 0.25 cutoff; the drawn alpha is still binary.
        np.testing.assert_array_equal(render(1.0), render(0.5))

    def test_emissive_texture_is_decoded_from_srgb(self):
        with tempfile.TemporaryDirectory() as temporary:
            buffer = io.BytesIO()
            Image.new("RGB", (2, 2), (128, 128, 128)).save(buffer, format="PNG")
            path = Path(temporary) / "emissive.gltf"
            _write_triangle_gltf(path, {
                "emissiveFactor": [1.0, 1.0, 1.0],
                "emissiveTexture": {"index": 0},
                "pbrMetallicRoughness": {
                    "baseColorFactor": [0.0, 0.0, 0.0, 1.0],
                    "metallicFactor": 0.0,
                    "roughnessFactor": 1.0,
                },
            }, image_png=buffer.getvalue())
            camera = Camera(resolution=(64, 64))
            camera.frame.reorient(20, 70)
            # No lights and no ambient: the texture's emission is the whole frame.
            camera.set_lighting(
                ambient_intensity=0.0,
                key=Light([0.0, 0.0, 0.0], intensity=0.0),
                fill=Light([0.0, 0.0, 0.0], intensity=0.0),
                rim=Light([0.0, 0.0, 0.0], intensity=0.0),
            )
            camera.capture(GLTFModel(str(path), height=2))
            image = np.asarray(camera.get_image().convert("RGB"), dtype=np.int16)
            brightest = int(image.max())
            # 128 sRGB is ~0.216 linear, which tone maps and encodes to ~153.
            # Reading it as linear instead put it near 205.
            self.assertGreater(brightest, 80)
            self.assertLess(brightest, 180)



if __name__ == "__main__":
    unittest.main()
