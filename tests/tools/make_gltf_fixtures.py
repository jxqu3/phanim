"""Write the tiny glTF/GLB fixtures used by the phase 4 tests.

Run with:

    uv run python tests/tools/make_gltf_fixtures.py
"""

from __future__ import annotations

import base64
import io
import json
import struct
from pathlib import Path

from PIL import Image

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"


def _png_bytes(size: int = 2, color=(200, 80, 40, 255)) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGBA", (size, size), color).save(buffer, format="PNG")
    return buffer.getvalue()


def _pad4(data: bytes, fill: bytes = b"\x00") -> bytes:
    remainder = len(data) % 4
    if remainder:
        data += fill * (4 - remainder)
    return data


def _write_triangle_gltf() -> None:
    positions = [
        0.0, 0.0, 0.0,
        1.0, 0.0, 0.0,
        0.0, 1.0, 0.0,
    ]
    normals = [0.0, 0.0, 1.0] * 3
    uvs = [0.0, 0.0, 1.0, 0.0, 0.0, 1.0]
    indices = [0, 1, 2]
    png = _png_bytes()
    binary = b"".join(struct.pack("<f", value) for value in positions)
    binary += b"".join(struct.pack("<f", value) for value in normals)
    binary += b"".join(struct.pack("<f", value) for value in uvs)
    index_offset = len(binary)
    binary += b"".join(struct.pack("<H", value) for value in indices)
    binary = _pad4(binary)
    image_offset = len(binary)
    binary += png
    binary = _pad4(binary)

    document = {
        "asset": {"version": "2.0"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [
            {"name": "root", "children": [1], "translation": [0.0, 2.0, 0.0]},
            {"name": "triangle", "mesh": 0, "translation": [1.0, 0.0, 0.0]},
        ],
        "meshes": [
            {
                "name": "paint_triangle",
                "primitives": [
                    {
                        "mode": 4,
                        "attributes": {"POSITION": 0, "NORMAL": 1, "TEXCOORD_0": 2},
                        "indices": 3,
                        "material": 0,
                    }
                ],
            }
        ],
        "materials": [
            {
                "name": "paint",
                "doubleSided": True,
                "pbrMetallicRoughness": {
                    "baseColorFactor": [0.8, 0.2, 0.1, 1.0],
                    "metallicFactor": 0.2,
                    "roughnessFactor": 0.6,
                    "baseColorTexture": {"index": 0},
                },
                "emissiveFactor": [0.1, 0.05, 0.0],
                "alphaMode": "OPAQUE",
            }
        ],
        "textures": [{"source": 0}],
        "images": [
            {"name": "pixel", "bufferView": 2, "mimeType": "image/png"}
        ],
        "accessors": [
            {
                "bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3",
                "min": [0.0, 0.0, 0.0], "max": [1.0, 1.0, 0.0],
            },
            {"bufferView": 1, "componentType": 5126, "count": 3, "type": "VEC3"},
            {"bufferView": 3, "componentType": 5126, "count": 3, "type": "VEC2"},
            {"bufferView": 4, "componentType": 5123, "count": 3, "type": "SCALAR"},
        ],
        "bufferViews": [
            {"buffer": 0, "byteOffset": 0, "byteLength": 36},
            {"buffer": 0, "byteOffset": 36, "byteLength": 36},
            {"buffer": 0, "byteOffset": image_offset, "byteLength": len(png)},
            {"buffer": 0, "byteOffset": 72, "byteLength": 24},
            {"buffer": 0, "byteOffset": index_offset, "byteLength": 6},
        ],
        "buffers": [
            {
                "byteLength": len(binary),
                "uri": "data:application/octet-stream;base64,"
                + base64.b64encode(binary).decode("ascii"),
            }
        ],
    }
    path = FIXTURES / "gltf_triangle.gltf"
    path.write_text(json.dumps(document, indent=2), encoding="utf-8")


def _cube_binary():
    # Six faces split into two primitives so a model has two materials.
    faces = [
        # (normal, four corners)
        ((0.0, 0.0, 1.0), [(-0.5, -0.5, 0.5), (0.5, -0.5, 0.5), (0.5, 0.5, 0.5), (-0.5, 0.5, 0.5)]),
        ((0.0, 0.0, -1.0), [(-0.5, 0.5, -0.5), (0.5, 0.5, -0.5), (0.5, -0.5, -0.5), (-0.5, -0.5, -0.5)]),
        ((1.0, 0.0, 0.0), [(0.5, -0.5, 0.5), (0.5, -0.5, -0.5), (0.5, 0.5, -0.5), (0.5, 0.5, 0.5)]),
        ((-1.0, 0.0, 0.0), [(-0.5, -0.5, -0.5), (-0.5, -0.5, 0.5), (-0.5, 0.5, 0.5), (-0.5, 0.5, -0.5)]),
        ((0.0, 1.0, 0.0), [(-0.5, 0.5, 0.5), (0.5, 0.5, 0.5), (0.5, 0.5, -0.5), (-0.5, 0.5, -0.5)]),
        ((0.0, -1.0, 0.0), [(-0.5, -0.5, -0.5), (0.5, -0.5, -0.5), (0.5, -0.5, 0.5), (-0.5, -0.5, 0.5)]),
    ]
    primitives = []
    binary = b""
    accessors = []
    buffer_views = []
    for group in range(2):
        group_faces = faces[group * 3:(group + 1) * 3]
        positions = []
        for normal, corners in group_faces:
            positions.extend(corners)
        indices = []
        for face_index in range(len(group_faces)):
            base = face_index * 4
            indices.extend([base, base + 1, base + 2, base, base + 2, base + 3])
        position_offset = len(binary)
        binary += b"".join(struct.pack("<f", value) for point in positions for value in point)
        index_offset = len(binary)
        binary += b"".join(struct.pack("<H", value) for value in indices)
        binary = _pad4(binary)
        position_view = len(buffer_views)
        buffer_views.append({
            "buffer": 0, "byteOffset": position_offset,
            "byteLength": len(positions) * 12,
        })
        index_view = len(buffer_views)
        buffer_views.append({
            "buffer": 0, "byteOffset": index_offset,
            "byteLength": len(indices) * 2,
        })
        position_accessor = len(accessors)
        accessors.append({
            "bufferView": position_view, "componentType": 5126,
            "count": len(positions), "type": "VEC3",
            "min": [-0.5, -0.5, -0.5], "max": [0.5, 0.5, 0.5],
        })
        index_accessor = len(accessors)
        accessors.append({
            "bufferView": index_view, "componentType": 5123,
            "count": len(indices), "type": "SCALAR",
        })
        primitives.append({
            "mode": 4,
            "attributes": {"POSITION": position_accessor},
            "indices": index_accessor,
            "material": group,
        })
    document = {
        "asset": {"version": "2.0"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"name": "cube", "mesh": 0, "translation": [0.0, 0.5, 0.0]}],
        "meshes": [{"name": "two_material_cube", "primitives": primitives}],
        "materials": [
            {
                "name": "metal",
                "pbrMetallicRoughness": {
                    "baseColorFactor": [1.0, 0.9, 0.5, 1.0],
                    "metallicFactor": 1.0,
                    "roughnessFactor": 0.2,
                },
            },
            {
                "name": "matte",
                "pbrMetallicRoughness": {
                    "baseColorFactor": [0.2, 0.4, 0.9, 1.0],
                    "metallicFactor": 0.0,
                    "roughnessFactor": 0.9,
                },
            },
        ],
        "accessors": accessors,
        "bufferViews": buffer_views,
        "buffers": [{"byteLength": len(binary)}],
    }
    return document, binary


def _write_cube_glb() -> None:
    document, binary = _cube_binary()
    json_bytes = _pad4(json.dumps(document).encode("utf-8"), b" ")
    binary = _pad4(binary)
    total = 12 + 8 + len(json_bytes) + 8 + len(binary)
    output = bytearray()
    output += b"glTF"
    output += struct.pack("<II", 2, total)
    output += struct.pack("<I", len(json_bytes))
    output += b"JSON"
    output += json_bytes
    output += struct.pack("<I", len(binary))
    output += b"BIN\x00"
    output += binary
    (FIXTURES / "gltf_cube.glb").write_bytes(bytes(output))


def main() -> None:
    FIXTURES.mkdir(parents=True, exist_ok=True)
    _write_triangle_gltf()
    _write_cube_glb()
    print(f"Wrote glTF fixtures in {FIXTURES}")


if __name__ == "__main__":
    main()
