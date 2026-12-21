"""glTF/GLB model imported through the Rust parser.

One ``TriangleMeshSurface`` child is built for each triangle primitive in the
scene. Node transforms are accumulated and applied to the points and normals,
and glTF's Y-up, right-handed frame is rotated once into Phanim's Z-up frame.
The material factors map onto the PBR uniforms and the glTF textures are bound
as the shader's five fixed texture slots. Missing textures use neutral one-pixel
images, so the shader can always sample every slot.
"""

from __future__ import annotations

import hashlib
import logging
from functools import lru_cache
from pathlib import Path

import numpy as np

from phanimlib.constants import WHITE
from phanimlib.mobject.mobject import Group
from phanimlib.mobject.types.surface import Surface
from phanimlib.renderer.texture import ImageFile
from phanimlib.renderer.uniform_block import COMMON_UNIFORMS
from phanimlib.renderer.uniform_block import uniform_block_dtype
from phanimlib.utils.directories import get_cache_dir
from phanimlib.utils.images import get_full_three_d_model_path

log = logging.getLogger("phanim")

# glTF is Y-up right-handed; Phanim is Z-up. This one rotation maps +Y to +Z
# and +Z to -Y, and is applied to points and normals alike.
_Y_UP_TO_Z_UP = np.array([
    [1.0, 0.0, 0.0],
    [0.0, 0.0, -1.0],
    [0.0, 1.0, 0.0],
], dtype=np.float64)

TEXTURE_SLOTS = (
    "BaseColorTexture",
    "MetallicRoughnessTexture",
    "NormalTexture",
    "EmissiveTexture",
    "OcclusionTexture",
)

_NEUTRAL_PIXELS = {
    "BaseColorTexture": (255, 255, 255, 255),
    "MetallicRoughnessTexture": (255, 255, 255, 255),
    "NormalTexture": (128, 128, 255, 255),
    "EmissiveTexture": (0, 0, 0, 255),
    "OcclusionTexture": (255, 255, 255, 255),
}

_MIME_EXTENSIONS = {
    "image/png": ".png",
    "image/jpeg": ".jpg",
    "image/webp": ".webp",
}

_NORMAL_OVERRIDE_MARKER = "///// INSERT TRIANGLE NORMAL OVERRIDE /////"
_NORMAL_OVERRIDE_CODE = (
    "out.normal = normalize(read_vec3(vertex_index, DATA_OFFSET_normal));"
)


def _image_cache_dir() -> Path:
    path = Path(get_cache_dir()) / "gltf_images"
    path.mkdir(parents=True, exist_ok=True)
    return path


@lru_cache(maxsize=None)
def neutral_texture_path(slot: str) -> str:
    """Path to the one-pixel neutral image for a glTF texture slot."""
    from PIL import Image

    if slot not in _NEUTRAL_PIXELS:
        raise KeyError(f"Unknown glTF texture slot {slot!r}")
    path = _image_cache_dir() / f"neutral_{slot}.png"
    if not path.exists():
        pixel = _NEUTRAL_PIXELS[slot]
        Image.new("RGBA", (1, 1), pixel).save(path)
    return str(path)


def _cache_image_bytes(name: str | None, mime_type: str, data: bytes) -> str:
    """Write encoded image bytes to a content-addressed cache file."""
    from PIL import Image

    digest = hashlib.sha256(data).hexdigest()
    extension = _MIME_EXTENSIONS.get(mime_type.lower())
    directory = _image_cache_dir()
    if extension is None:
        try:
            with Image.open(__import__("io").BytesIO(data)) as image:
                extension = "." + (image.format or "png").lower()
        except Exception:
            extension = ".bin"
    path = directory / f"{digest}{extension}"
    if not path.exists():
        path.write_bytes(data)
    try:
        with Image.open(path) as image:
            image.verify()
    except Exception as err:
        path.unlink(missing_ok=True)
        raise ValueError(
            f"glTF image {name or digest!r} is not a valid image: {err}"
        ) from err
    return str(path)


class TriangleMeshSurface(Surface):
    """A triangle-list surface shaded with the glTF PBR material shader."""

    pbr_eligible = True
    # The imported glTF material already supplies metallic/roughness factors and
    # emission; a surrounding PBRGroup is only a shading scope for it.
    _keeps_pbr_material = True
    shader_file = "gltf_surface.wgsl"
    verts_per_record = 1
    data_dtype = np.dtype([
        ("point", np.float32, (3,)),
        ("normal", np.float32, (3,)),
        ("im_coords", np.float32, (2,)),
        ("opacity", np.float32, (1,)),
        ("rgba", np.float32, (4,)),
    ])
    uniform_dtype = uniform_block_dtype(
        *COMMON_UNIFORMS,
        ("resolution", 2),
        ("closed_axes", 2),
        ("gltf_options", 4),
    )

    def __init__(
        self,
        points: np.ndarray,
        normals: np.ndarray,
        uvs: np.ndarray,
        base_color: np.ndarray,
        *,
        has_normals: bool = True,
        opacity: float = 1.0,
        metallic: float = 1.0,
        roughness: float = 1.0,
        specular: float = 0.5,
        emissive: np.ndarray | None = None,
        emissive_strength: float = 1.0,
        double_sided: bool = False,
        alpha_cutoff: float = 0.0,
        normal_scale: float = 1.0,
        occlusion_strength: float = 1.0,
        textures: dict[str, ImageFile] | None = None,
        name: str | None = None,
        **kwargs,
    ):
        self._mesh_points = np.asarray(points, dtype=np.float32).reshape((-1, 3))
        self._mesh_normals = np.asarray(normals, dtype=np.float32).reshape((-1, 3))
        self._mesh_uvs = np.asarray(uvs, dtype=np.float32).reshape((-1, 2))
        self._base_color = np.asarray(base_color, dtype=np.float32).reshape(4)
        self._mesh_opacity = float(opacity)
        self._has_normals = bool(has_normals)
        self._metallic = float(metallic)
        self._roughness = float(roughness)
        self._specular = float(specular)
        self._emissive = (
            np.zeros(3, dtype=np.float32)
            if emissive is None
            else np.asarray(emissive, dtype=np.float32).reshape(3)
        )
        self._emissive_strength = float(emissive_strength)
        self._double_sided = float(bool(double_sided))
        self._alpha_cutoff = float(alpha_cutoff)
        self._normal_scale = float(normal_scale)
        self._occlusion_strength = float(occlusion_strength)
        if name is not None:
            self.name = str(name)
        super().__init__(
            color=WHITE,
            resolution=(0, 0),
            closed_axes=(False, False),
            depth_test=True,
            textures=textures,
            **kwargs,
        )

    def init_points(self):
        self.set_points(self._mesh_points)
        self.data["normal"] = self._mesh_normals
        self.data["im_coords"] = self._mesh_uvs
        self.data["opacity"][:, 0] = self._mesh_opacity

    def init_uniforms(self):
        super().init_uniforms()
        self.uniforms["gltf_options"] = np.array([
            self._double_sided,
            self._alpha_cutoff,
            self._normal_scale,
            self._occlusion_strength,
        ], dtype=np.float32)
        self.uniforms["pbr_params"] = np.array([
            self._metallic, self._roughness, self._specular, 1.0,
        ], dtype=np.float32)
        self.uniforms["pbr_emission"] = np.array([
            self._emissive[0], self._emissive[1], self._emissive[2],
            self._emissive_strength,
        ], dtype=np.float32)

    def __init_colors_after_init(self):
        """Set the base color factor once the data array exists."""
        self.data["rgba"][:] = self._base_color

    def init_colors(self):
        super().init_colors()
        self.__init_colors_after_init()


def _set_replacement_after_init(surface: TriangleMeshSurface, has_normals: bool):
    if has_normals:
        surface.shader_code_replacements = {
            _NORMAL_OVERRIDE_MARKER: _NORMAL_OVERRIDE_CODE,
        }
    else:
        surface.shader_code_replacements = {}


def _world_matrices(nodes: list[dict]) -> list[np.ndarray]:
    matrices: list[np.ndarray] = [np.eye(4)] * len(nodes)
    for index, node in enumerate(nodes):
        matrix = np.asarray(node["transform"], dtype=np.float64).reshape((4, 4), order="F")
        parent = node["parent"]
        if parent is not None and 0 <= parent < len(nodes):
            matrices[index] = matrices[parent] @ matrix
        else:
            matrices[index] = matrix
    # Parents may be listed after children; resolve in repeated passes.
    for _ in range(len(nodes)):
        changed = False
        for index, node in enumerate(nodes):
            parent = node["parent"]
            if parent is not None and 0 <= parent < len(nodes):
                matrix = np.asarray(node["transform"], dtype=np.float64).reshape((4, 4), order="F")
                resolved = matrices[parent] @ matrix
                if not np.allclose(resolved, matrices[index]):
                    matrices[index] = resolved
                    changed = True
        if not changed:
            break
    return matrices


def _transform_normals(normals: np.ndarray, world: np.ndarray) -> np.ndarray:
    linear = world[:3, :3]
    try:
        normal_matrix = np.linalg.inv(linear).T
    except np.linalg.LinAlgError:
        normal_matrix = linear
    transformed = normals @ normal_matrix.T
    transformed = transformed @ _Y_UP_TO_Z_UP.T
    lengths = np.linalg.norm(transformed, axis=1, keepdims=True)
    safe = np.where(lengths > 1e-12, lengths, 1.0)
    result = transformed / safe
    result[lengths[:, 0] <= 1e-12] = (0.0, 0.0, 1.0)
    return result


def _default_material() -> dict:
    return {
        "name": None,
        "base_color_factor": [1.0, 1.0, 1.0, 1.0],
        "metallic": 1.0,
        "roughness": 1.0,
        "emissive": [0.0, 0.0, 0.0],
        "emissive_strength": 1.0,
        "alpha_mode": "OPAQUE",
        "alpha_cutoff": 0.5,
        "double_sided": False,
        "base_color_texture": None,
        "metallic_roughness_texture": None,
        "normal_texture": None,
        "normal_scale": 1.0,
        "emissive_texture": None,
        "occlusion_texture": None,
        "occlusion_strength": 1.0,
    }


def _texture_path_for_slot(scene: dict, image_paths: list[str], texture_index, slot=None) -> str:
    if texture_index is not None:
        textures = scene["textures"]
        if 0 <= int(texture_index) < len(textures):
            image_index = textures[int(texture_index)]["image"]
            if image_index is not None and 0 <= int(image_index) < len(image_paths):
                return image_paths[int(image_index)]
    if slot is None:
        raise ValueError("missing texture index without a neutral slot")
    return neutral_texture_path(slot)


def _wrap_token(mode: str) -> str:
    token = str(mode).upper()
    if token == "REPEAT":
        return "repeat"
    if token == "MIRRORED_REPEAT":
        return "mirror"
    return "clamp"


def _material_texture_wrap(scene: dict, material: dict) -> str:
    """Pick the draw sampler wrap from the material's used textures."""
    textures = scene["textures"]
    wraps: list[tuple[str, str]] = []
    for key in (
        "base_color_texture",
        "metallic_roughness_texture",
        "normal_texture",
        "emissive_texture",
        "occlusion_texture",
    ):
        index = material.get(key)
        if index is None or not (0 <= int(index) < len(textures)):
            continue
        texture = textures[int(index)]
        wraps.append((
            _wrap_token(texture.get("wrap_s", "CLAMP_TO_EDGE")),
            _wrap_token(texture.get("wrap_t", "CLAMP_TO_EDGE")),
        ))
    if not wraps:
        return "clamp,clamp"
    if any(item != wraps[0] for item in wraps[1:]):
        log.warning(
            "glTF material %r mixes sampler wrap modes; using %s",
            material.get("name"),
            wraps[0],
        )
    return f"{wraps[0][0]},{wraps[0][1]}"


def _material_textures(scene: dict, material: dict, image_paths: list[str]) -> dict[str, ImageFile]:
    def slot(name: str, key: str) -> ImageFile:
        path = _texture_path_for_slot(scene, image_paths, material.get(key), name)
        return ImageFile(path)

    return {
        "BaseColorTexture": slot("BaseColorTexture", "base_color_texture"),
        "MetallicRoughnessTexture": slot(
            "MetallicRoughnessTexture", "metallic_roughness_texture"
        ),
        "NormalTexture": slot("NormalTexture", "normal_texture"),
        "EmissiveTexture": slot("EmissiveTexture", "emissive_texture"),
        "OcclusionTexture": slot("OcclusionTexture", "occlusion_texture"),
    }


def _build_primitive(
    scene: dict,
    image_paths: list[str],
    primitive: dict,
    world: np.ndarray,
    material: dict,
    name: str | None,
) -> TriangleMeshSurface | None:
    positions = np.asarray(primitive["positions"], dtype=np.float64).reshape((-1, 3))
    if len(positions) == 0:
        return None
    indices = np.asarray(primitive["indices"], dtype=np.int64).reshape(-1)
    if indices.size == 0:
        indices = np.arange(len(positions), dtype=np.int64)
    triangle_count = len(indices) // 3
    if triangle_count <= 0:
        return None
    indices = indices[: triangle_count * 3]
    points = positions[indices]

    normals_field = primitive.get("normals")
    has_normals = normals_field is not None
    if has_normals:
        normals = np.asarray(normals_field, dtype=np.float64).reshape((-1, 3))
        if len(normals) < len(positions):
            has_normals = False
        else:
            normals = normals[indices]
    uvs_field = primitive.get("uvs")
    if uvs_field is not None:
        uvs = np.asarray(uvs_field, dtype=np.float64).reshape((-1, 2))
        uvs = uvs[indices] if len(uvs) >= len(positions) else np.zeros((len(indices), 2))
    else:
        uvs = np.zeros((len(indices), 2), dtype=np.float64)

    # glTF node transform, then Y-up to Z-up.
    linear = world[:3, :3]
    points = points @ linear.T + world[:3, 3]
    points = points @ _Y_UP_TO_Z_UP.T
    if has_normals:
        normals = _transform_normals(normals, world)
    else:
        normals = np.zeros((len(indices), 3), dtype=np.float64)

    base_color = np.asarray(
        material.get("base_color_factor", [1.0, 1.0, 1.0, 1.0]),
        dtype=np.float64,
    ).reshape(4)
    alpha_mode = str(material.get("alpha_mode", "OPAQUE")).upper()
    alpha_cutoff = (
        float(material.get("alpha_cutoff", 0.5)) if alpha_mode == "MASK" else 0.0
    )
    if alpha_mode == "BLEND":
        log.warning(
            "glTF material %r uses BLEND alpha, which is not sorted yet; "
            "drawing it as opaque",
            material.get("name"),
        )
    emissive = np.asarray(
        material.get("emissive", [0.0, 0.0, 0.0]), dtype=np.float64
    ).reshape(3)
    emissive_strength = float(material.get("emissive_strength", 1.0))
    normal_scale = (
        float(material.get("normal_scale", 1.0))
        if material.get("normal_texture") is not None
        else 1.0
    )
    occlusion_strength = (
        float(material.get("occlusion_strength", 1.0))
        if material.get("occlusion_texture") is not None
        else 1.0
    )

    surface = TriangleMeshSurface(
        points,
        normals,
        uvs,
        base_color,
        has_normals=has_normals,
        metallic=float(material.get("metallic", 1.0)),
        roughness=float(material.get("roughness", 1.0)),
        emissive=emissive,
        emissive_strength=emissive_strength,
        double_sided=bool(material.get("double_sided", False)),
        alpha_cutoff=alpha_cutoff,
        normal_scale=normal_scale,
        occlusion_strength=occlusion_strength,
        textures=_material_textures(scene, material, image_paths),
        name=name,
    )
    _set_replacement_after_init(surface, has_normals)
    surface._texture_wrap = _material_texture_wrap(scene, material)
    return surface


class GLTFModel(Group):
    """A glTF/GLB model as a group of PBR-shaded triangle surfaces."""

    def __init__(
        self,
        model_file: str,
        height: float | None = 3,
        material_override=None,
        **kwargs,
    ):
        from phanimlib._engine import import_gltf

        super().__init__(**kwargs)
        path = get_full_three_d_model_path(model_file)
        scene = import_gltf.gltf_scene(path)
        nodes = scene["nodes"]
        meshes = scene["meshes"]
        materials = scene["materials"]
        images = scene["images"]

        image_paths = [
            _cache_image_bytes(
                image.get("name"), image.get("mime_type", ""), image.get("bytes", b"")
            )
            for image in images
        ]
        worlds = _world_matrices(nodes)

        surfaces: list[TriangleMeshSurface] = []
        for node_index, node in enumerate(nodes):
            mesh_index = node.get("mesh")
            if mesh_index is None or not (0 <= int(mesh_index) < len(meshes)):
                continue
            mesh = meshes[int(mesh_index)]
            node_name = node.get("name") or mesh.get("name")
            for primitive_index, primitive in enumerate(mesh["primitives"]):
                material_index = primitive.get("material")
                if material_index is not None and 0 <= int(material_index) < len(materials):
                    material = materials[int(material_index)]
                else:
                    material = _default_material()
                primitive_name = node_name
                if primitive_name is None:
                    primitive_name = f"{mesh.get('name') or 'mesh'}_{primitive_index}"
                surface = _build_primitive(
                    scene,
                    image_paths,
                    primitive,
                    worlds[node_index],
                    material,
                    primitive_name,
                )
                if surface is not None:
                    surfaces.append(surface)

        if not surfaces:
            raise ValueError(f"glTF model {model_file!r} has no triangle geometry")
        self.add(*surfaces)
        self.apply_depth_test()
        if height is not None:
            height = float(height)
            if not np.isfinite(height) or height <= 0:
                raise ValueError("glTF model height must be positive and finite")
            self.set_height(height)
        self.center()

        if material_override is not None:
            for mob in self.get_family():
                if isinstance(mob, TriangleMeshSurface):
                    mob.set_pbr_material(material_override)

    @property
    def surfaces(self) -> list[TriangleMeshSurface]:
        return [mob for mob in self.submobjects if isinstance(mob, TriangleMeshSurface)]


__all__ = ["GLTFModel", "TriangleMeshSurface"]
