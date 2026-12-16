"""Blender 5.3.0 environment prototype v2: dual windows, image-measured layout & lighting."""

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


def _box(name: str, loc: tuple[float, float, float], size: tuple[float, float, float], mat):
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=loc)
    obj = bpy.context.active_object
    obj.name = name
    obj.scale = size
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    obj.data.materials.append(mat)
    return obj


def main() -> None:
    argv = sys.argv
    cfg = json.loads(Path(argv[argv.index("--") + 1]).read_text(encoding="utf-8"))
    bpy.ops.wm.read_factory_settings(use_empty=True)

    rw, rh, rd = cfg["room_dimensions_studs"]
    b_scale = float(cfg.get("brightness_scale", 1.1))

    m_floor = _mat("FloorPlanks", cfg["floor_rgb"], roughness=0.30, tex_path=cfg["floor_tex_path"], uv_scale=3.2)
    m_wall = _mat("WallPlaster", cfg["wall_rgb"], roughness=0.80, tex_path=cfg["wall_tex_path"], uv_scale=2.0)
    m_trim = _mat("WoodBaseboard", [102, 58, 34], roughness=0.52)
    m_frame = _mat("WindowFrame", [44, 46, 52], roughness=0.58)
    m_glass = _mat("FrostedGlass", [198, 212, 228], roughness=0.22, emission=1.35)
    m_door = _mat("WoodDoor", cfg["door_rgb"], roughness=0.50)
    m_lamp = _mat("RedPendantLamp", [135, 32, 36], roughness=0.45)

    # Room shell
    _plane("Floor", (0, 0, 0.0), (rw, rd), (0, 0, 0), m_floor)
    _plane("BackWall", (0, rd * 0.5, rh * 0.5), (rw, rh), (90, 0, 0), m_wall)
    _plane("LeftWall", (-rw * 0.5, 0, rh * 0.5), (rd, rh), (90, 0, 90), m_wall)
    _plane("RightWall", (rw * 0.5, 0, rh * 0.5), (rd, rh), (90, 0, -90), m_wall)
    _box("Ceiling", (0, 0, rh), (rw, rd, 0.3), m_wall)

    # Baseboards
    _box("BaseboardBack", (0, rd * 0.5 - 0.05, 0.22), (rw, 0.10, 0.44), m_trim)
    _box("BaseboardLeft", (-rw * 0.5 + 0.05, 0, 0.22), (0.10, rd, 0.44), m_trim)
    _box("BaseboardRight", (rw * 0.5 - 0.05, 0, 0.22), (0.10, rd, 0.44), m_trim)

    # Image-measured structural column
    col_x = float(cfg["column_x_studs"])
    _box("StructuralColumn", (col_x, rd * 0.5 - 0.35, rh * 0.5), (1.30, 0.80, rh), m_wall)

    # Left wooden door positioned on far-left back/left corner + foreground doorway pillars
    _box("LeftWoodenDoor", (-rw * 0.5 + 1.3, rd * 0.5 - 0.12, 3.8), (2.4, 0.22, 7.6), m_door)
    _box("ForegroundRightPillar", (rw * 0.5 - 1.1, -rd * 0.36, rh * 0.5), (2.0, 1.8, rh), m_wall)
    _box("ForegroundLeftTrim", (-rw * 0.5 + 0.6, -rd * 0.38, rh * 0.5), (1.2, 1.4, rh), m_wall)

    # Render ALL detected windows (both left & right!)
    for winfo in cfg["detected_windows"]:
        wx, wy, ww, wh = winfo["x"], winfo["y_up"], winfo["w"], winfo["h"]
        _box(f"{winfo['name']}_Frame", (wx, rd * 0.5 - 0.08, wy), (ww + 0.38, 0.16, wh + 0.38), m_frame)
        _box(f"{winfo['name']}_Glass", (wx, rd * 0.5 - 0.12, wy), (ww, 0.08, wh), m_glass)

    # Top-right red pendant ceiling fixture
    bpy.ops.mesh.primitive_cone_add(vertices=20, radius1=0.70, radius2=0.16, depth=0.60, location=(rw * 0.5 - 2.6, -rd * 0.22, rh - 1.3))
    lamp = bpy.context.active_object
    lamp.name = "PendantLamp"
    lamp.data.materials.append(m_lamp)

    bpy.ops.export_scene.gltf(filepath=cfg["glb_path"], export_format="GLB")
    bpy.ops.export_scene.fbx(filepath=cfg["fbx_path"], use_selection=False)

    # Brightness-calibrated EEVEE lighting matching original indoor exposure
    scene = bpy.context.scene
    scene.render.engine = "BLENDER_EEVEE"
    for loc, eng, col in (
        ((0.0, -1.0, rh - 0.8), 1150.0 * b_scale, (1.0, 0.95, 0.90)),
        ((-6.5, rd * 0.5 - 1.4, 6.2), 380.0 * b_scale, (0.85, 0.93, 1.0)),
        ((6.5, rd * 0.5 - 1.4, 6.2), 380.0 * b_scale, (0.85, 0.93, 1.0)),
        ((0.0, -rd * 0.45, 5.5), 450.0 * b_scale, (1.0, 0.96, 0.92)),
    ):
        ld = bpy.data.lights.new("EnvLight", type="POINT")
        ld.energy = eng
        ld.color = col
        ld.shadow_soft_size = 1.5
        lo = bpy.data.objects.new("EnvLight", ld)
        lo.location = loc
        bpy.context.collection.objects.link(lo)

    scene.render.resolution_x = 768
    scene.render.resolution_y = 432
    if scene.world is None:
        scene.world = bpy.data.worlds.new("World")
    scene.world.use_nodes = False
    scene.world.color = (0.18, 0.17, 0.17)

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


if __name__ == "__main__":
    main()
