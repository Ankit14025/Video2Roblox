"""Blender 5.3.0 prototype: video-driven environment with real floor/wall textures & matched camera."""

import json
import math
import sys
from pathlib import Path

import bpy
from mathutils import Vector


def _srgb(c: float) -> float:
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def _mat(name: str, rgb: list[int], roughness: float = 0.70, tex_path: str | None = None, uv_scale: float = 1.0, emission: float = 0.0):
    m = bpy.data.materials.new(name=name)
    m.use_nodes = True
    nt = m.node_tree
    bsdf = nt.nodes.get("Principled BSDF")
    r, g, b = [_srgb(max(0, min(255, v)) / 255.0) for v in rgb]
    if bsdf:
        bsdf.inputs["Base Color"].default_value = (r, g, b, 1.0)
        bsdf.inputs["Roughness"].default_value = roughness
        if emission > 0 and "Emission Color" in bsdf.inputs:
            bsdf.inputs["Emission Color"].default_value = (r, g, b, 1.0)
            bsdf.inputs["Emission Strength"].default_value = emission
        if tex_path and Path(tex_path).exists():
            tex = nt.nodes.new("ShaderNodeTexImage")
            tex.image = bpy.data.images.load(tex_path)
            if uv_scale != 1.0:
                tc = nt.nodes.new("ShaderNodeTexCoord")
                mp = nt.nodes.new("ShaderNodeMapping")
                mp.inputs["Scale"].default_value = (uv_scale, uv_scale, 1.0)
                nt.links.new(tc.outputs["UV"], mp.inputs["Vector"])
                nt.links.new(mp.outputs["Vector"], tex.inputs["Vector"])
            nt.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
    m.diffuse_color = (r, g, b, 1.0)
    return m


def _plane(name: str, loc: tuple[float, float, float], size_xy: tuple[float, float], rot_deg: tuple[float, float, float], mat):
    bpy.ops.mesh.primitive_plane_add(size=1.0, location=loc)
    obj = bpy.context.active_object
    obj.name = name
    obj.scale = (size_xy[0], size_xy[1], 1.0)
    obj.rotation_euler = tuple(math.radians(a) for a in rot_deg)
    bpy.ops.object.transform_apply(location=False, rotation=True, scale=True)
    obj.data.materials.append(mat)
    return obj


def _box(name: str, loc: tuple[float, float, float], size: tuple[float, float, float], mat, rot_z: float = 0.0):
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=loc)
    obj = bpy.context.active_object
    obj.name = name
    obj.scale = size
    obj.rotation_euler = (0.0, 0.0, math.radians(rot_z))
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    obj.data.materials.append(mat)
    return obj


def main() -> None:
    argv = sys.argv
    cfg = json.loads(Path(argv[argv.index("--") + 1]).read_text(encoding="utf-8"))
    bpy.ops.wm.read_factory_settings(use_empty=True)

    rw, rh, rd = cfg["room_dimensions_studs"]
    m_floor = _mat("FloorPlanks", cfg["floor_rgb"], roughness=0.34, tex_path=cfg["floor_tex_path"], uv_scale=3.0)
    m_wall = _mat("WallPlaster", cfg["wall_rgb"], roughness=0.82, tex_path=cfg["wall_tex_path"], uv_scale=2.0)
    m_trim = _mat("WoodBaseboard", [92, 54, 34], roughness=0.55)
    m_frame = _mat("WindowFrame", [42, 44, 50], roughness=0.60)
    m_glass = _mat("FrostedGlass", [195, 210, 226], roughness=0.25, emission=1.15)
    m_door = _mat("WoodDoor", cfg["door_rgb"], roughness=0.52)
    m_lamp = _mat("RedPendantLamp", [135, 32, 36], roughness=0.45)

    # Floor & Walls (UV-mapped planes for crisp real video textures)
    _plane("Floor", (0, 0, 0.0), (rw, rd), (0, 0, 0), m_floor)
    _plane("BackWall", (0, rd * 0.5, rh * 0.5), (rw, rh), (90, 0, 0), m_wall)
    _plane("LeftWall", (-rw * 0.5, 0, rh * 0.5), (rd, rh), (90, 0, 90), m_wall)
    _plane("RightWall", (rw * 0.5, 0, rh * 0.5), (rd, rh), (90, 0, -90), m_wall)
    _box("Ceiling", (0, 0, rh), (rw, rd, 0.3), m_wall)

    # Baseboard trim along back & side walls
    _box("BaseboardBack", (0, rd * 0.5 - 0.05, 0.22), (rw, 0.10, 0.44), m_trim)
    _box("BaseboardLeft", (-rw * 0.5 + 0.05, 0, 0.22), (0.10, rd, 0.44), m_trim)
    _box("BaseboardRight", (rw * 0.5 - 0.05, 0, 0.22), (0.10, rd, 0.44), m_trim)

    # Center-left structural column (visible in real_people.mp4)
    _box("StructuralColumn", (-1.8, rd * 0.5 - 0.35, rh * 0.5), (1.35, 0.85, rh), m_wall)

    # Foreground right doorway pillar + left corner pilaster
    _box("ForegroundRightPillar", (rw * 0.5 - 1.2, -5.8, rh * 0.5), (2.2, 2.0, rh), m_wall)
    _box("LeftDoorFrame", (-rw * 0.5 + 1.5, rd * 0.5 - 0.15, 3.8), (2.8, 0.25, 7.6), m_door)

    # Detected Frosted Windows with Dark Charcoal Frames & Cool Glow
    for winfo in cfg["detected_windows"]:
        wx = winfo["x"]
        wy = winfo["y_up"]
        ww = winfo["w"]
        wh = winfo["h"]
        _box(f"{winfo['name']}_Frame", (wx, rd * 0.5 - 0.08, wy), (ww + 0.35, 0.16, wh + 0.35), m_frame)
        _box(f"{winfo['name']}_Glass", (wx, rd * 0.5 - 0.12, wy), (ww, 0.08, wh), m_glass)

    # Top-right dark red pendant light fixture
    bpy.ops.mesh.primitive_cone_add(vertices=20, radius1=0.65, radius2=0.15, depth=0.55, location=(rw * 0.5 - 2.4, -2.5, rh - 1.2))
    lamp = bpy.context.active_object
    lamp.name = "PendantLamp"
    lamp.data.materials.append(m_lamp)

    # Export GLB & FBX
    bpy.ops.export_scene.gltf(filepath=cfg["glb_path"], export_format="GLB")
    bpy.ops.export_scene.fbx(filepath=cfg["fbx_path"], use_selection=False)

    # EEVEE Lighting matching indoor room + cool window fill
    scene = bpy.context.scene
    scene.render.engine = "BLENDER_EEVEE"
    for loc, eng, col in (
        ((0.0, 0.0, rh - 1.0), 650.0, (1.0, 0.94, 0.88)),
        ((-6.5, rd * 0.5 - 1.2, 6.2), 260.0, (0.84, 0.92, 1.0)),
        ((6.5, rd * 0.5 - 1.2, 6.2), 260.0, (0.84, 0.92, 1.0)),
    ):
        ld = bpy.data.lights.new("EnvLight", type="POINT")
        ld.energy = eng
        ld.color = col
        ld.shadow_soft_size = 1.2
        lo = bpy.data.objects.new("EnvLight", ld)
        lo.location = loc
        bpy.context.collection.objects.link(lo)

    scene.render.resolution_x = 768
    scene.render.resolution_y = 432
    if scene.world is None:
        scene.world = bpy.data.worlds.new("World")
    scene.world.use_nodes = False
    scene.world.color = (0.10, 0.09, 0.09)

    cam_data = bpy.data.cameras.new("MatchedCam")
    cam_data.lens = float(cfg["camera_estimate"]["lens_mm"])
    cam_obj = bpy.data.objects.new("MatchedCam", cam_data)
    bpy.context.collection.objects.link(cam_obj)
    scene.camera = cam_obj

    loc = Vector(cfg["camera_estimate"]["location_blender"])
    tgt = Vector(cfg["camera_estimate"]["target_blender"])
    cam_obj.location = loc
    cam_obj.rotation_euler = (tgt - loc).to_track_quat("-Z", "Y").to_euler()
    scene.render.filepath = cfg["render_matched"]
    bpy.ops.render.render(write_still=True)

    # Top overview render
    cam_obj.location = Vector((0.0, -0.01, rh - 0.5))
    cam_obj.rotation_euler = (Vector((0.0, 0.0, 0.0)) - cam_obj.location).to_track_quat("-Z", "Y").to_euler()
    scene.render.filepath = cfg["render_overview"]
    bpy.ops.render.render(write_still=True)


if __name__ == "__main__":
    main()
