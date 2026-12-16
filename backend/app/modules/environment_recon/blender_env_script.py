"""Blender 5.3 headless script: builds 3D environment, exports GLB/FBX, renders 4 views."""

import json
import sys
from pathlib import Path

import bpy
from mathutils import Vector


def _srgb_to_linear(c: float) -> float:
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def _make_mat(name: str, rgb_255: list[int], roughness: float = 0.75, alpha: float = 1.0, tex_path: str | None = None):
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = nt.nodes.get("Principled BSDF")
    r, g, b = [_srgb_to_linear(max(0, min(255, v)) / 255.0) for v in rgb_255]
    if bsdf:
        bsdf.inputs["Base Color"].default_value = (r, g, b, 1.0)
        bsdf.inputs["Roughness"].default_value = roughness
        if alpha < 1.0 and "Alpha" in bsdf.inputs:
            bsdf.inputs["Alpha"].default_value = alpha
        if tex_path and Path(tex_path).exists():
            tex = nt.nodes.new("ShaderNodeTexImage")
            tex.image = bpy.data.images.load(tex_path)
            nt.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
    mat.diffuse_color = (r, g, b, alpha)
    return mat


def _add_box(name: str, loc_roblox: list[float], size_roblox: list[float], mat):
    # Map Roblox (X, Y-up, Z) -> Blender (X, -Z, Y-up)
    rx, ry, rz = loc_roblox
    sx, sy, sz = size_roblox
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(rx, -rz, ry))
    obj = bpy.context.active_object
    obj.name = name
    obj.scale = (sx, sz, sy)
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    obj.data.materials.append(mat)
    return obj


def main() -> None:
    argv = sys.argv
    cfg_path = Path(argv[argv.index("--") + 1])
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))

    bpy.ops.wm.read_factory_settings(use_empty=True)

    floor_mat = _make_mat("FloorWood", cfg["floor_rgb"], roughness=0.45, tex_path=cfg.get("floor_tex"))
    wall_mat = _make_mat("WallPaint", cfg["wall_rgb"], roughness=0.85)
    trim_mat = _make_mat("TrimDark", cfg["trim_rgb"], roughness=0.70)
    door_mat = _make_mat("DoorWood", [98, 66, 44], roughness=0.65)
    glass_mat = _make_mat("FrostedGlass", [185, 198, 212], roughness=0.25, alpha=0.85)

    for obj in cfg["objects"]:
        if not obj["is_static"]:
            continue
        oid = obj["object_id"]
        mat = wall_mat
        if "floor" in oid:
            mat = floor_mat
        elif "door" in oid:
            mat = door_mat
        elif "window" in oid:
            mat = glass_mat
        _add_box(oid, obj["estimated_position_studs"], obj["estimated_dimensions_studs"], mat)

    # Dark baseboard trim along back wall
    rw, rh, rd = cfg["room_dimensions_studs"]
    _add_box("arch_baseboard", [0.0, 0.22, -rd / 2.0 + 0.42], [rw, 0.44, 0.08], trim_mat)

    # Export GLB & FBX
    bpy.ops.export_scene.gltf(filepath=cfg["glb_path"], export_format="GLB")
    bpy.ops.export_scene.fbx(filepath=cfg["fbx_path"], use_selection=False)

    # Render Front, Side, Top, Perspective
    scene = bpy.context.scene
    scene.render.engine = "BLENDER_WORKBENCH"
    scene.display.shading.light = "STUDIO"
    scene.display.shading.color_type = "MATERIAL"
    scene.render.resolution_x = 640
    scene.render.resolution_y = 360
    if scene.world is None:
        scene.world = bpy.data.worlds.new("World")
    scene.world.use_nodes = False
    scene.world.color = (0.04, 0.06, 0.11)

    cam_data = bpy.data.cameras.new("EnvCam")
    cam_obj = bpy.data.objects.new("EnvCam", cam_data)
    bpy.context.collection.objects.link(cam_obj)
    scene.camera = cam_obj

    target = Vector((0.0, 2.0, 4.0))
    views = [
        ("preview_front_path", Vector((0.0, -24.0, 6.0)), Vector((0.0, 0.0, 4.5))),
        ("preview_side_path", Vector((28.0, 0.0, 7.0)), Vector((0.0, 0.0, 4.5))),
        ("preview_top_path", Vector((0.0, -0.01, 34.0)), Vector((0.0, 0.0, 0.0))),
        ("preview_perspective_path", Vector((11.5, -13.5, 9.2)), Vector((-1.0, 4.0, 3.2))),
    ]
    for key, loc, tgt in views:
        cam_obj.location = loc
        cam_obj.rotation_euler = (tgt - loc).to_track_quat("-Z", "Y").to_euler()
        scene.render.filepath = cfg[key]
        bpy.ops.render.render(write_still=True)


if __name__ == "__main__":
    main()
