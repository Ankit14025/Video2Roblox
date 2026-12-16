"""Blender 5.3.0 character prototype v2: organic R15 geometry, layered hair, matching rear/side renders."""

import json
import math
import sys
from pathlib import Path

import bpy
from mathutils import Vector


def _srgb(c: float) -> float:
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def _mat(name: str, rgb: list[int], roughness: float = 0.70, tex_path: str | None = None):
    m = bpy.data.materials.new(name=name)
    m.use_nodes = True
    nt = m.node_tree
    bsdf = nt.nodes.get("Principled BSDF")
    r, g, b = [_srgb(max(0, min(255, v)) / 255.0) for v in rgb]
    if bsdf:
        bsdf.inputs["Base Color"].default_value = (r, g, b, 1.0)
        bsdf.inputs["Roughness"].default_value = roughness
        if tex_path and Path(tex_path).exists():
            tex = nt.nodes.new("ShaderNodeTexImage")
            tex.image = bpy.data.images.load(tex_path)
            nt.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
    m.diffuse_color = (r, g, b, 1.0)
    return m


def _smooth_and_subsurf(obj, levels: int = 1):
    for p in obj.data.polygons:
        p.use_smooth = True
    if levels > 0:
        mod = obj.modifiers.new("Subsurf", "SUBSURF")
        mod.levels = levels
        mod.render_levels = levels


def _skin(obj, arm_obj, bone: str):
    vg = obj.vertex_groups.new(name=bone)
    vg.add([v.index for v in obj.data.vertices], 1.0, "REPLACE")
    obj.parent = arm_obj
    mod = obj.modifiers.new("Armature", "ARMATURE")
    mod.object = arm_obj


def _uv_cyl(obj):
    mesh = obj.data
    if not mesh.uv_layers:
        mesh.uv_layers.new(name="UVMap")
    uv = mesh.uv_layers.active.data
    zs = [v.co.z for v in mesh.vertices]
    z0, z1 = min(zs), max(zs)
    span = max(1e-5, z1 - z0)
    for poly in mesh.polygons:
        for li in poly.loop_indices:
            v = mesh.vertices[mesh.loops[li].vertex_index]
            u = (math.atan2(v.co.y, v.co.x) + math.pi) / (2.0 * math.pi)
            uv[li].uv = (u, (v.co.z - z0) / span)


def _organic_limb(name: str, loc: tuple[float, float, float], r_top: float, r_bot: float, depth: float, rot_y_deg: float, mat, arm_obj, bone: str):
    bpy.ops.mesh.primitive_cone_add(vertices=20, radius1=r_bot, radius2=r_top, depth=depth, location=loc)
    obj = bpy.context.active_object
    obj.name = name
    obj.rotation_euler = (0.0, math.radians(rot_y_deg), 0.0)
    _smooth_and_subsurf(obj, 1)
    obj.data.materials.append(mat)
    _uv_cyl(obj)
    _skin(obj, arm_obj, bone)
    return obj


def main() -> None:
    argv = sys.argv
    cfg = json.loads(Path(argv[argv.index("--") + 1]).read_text(encoding="utf-8"))
    bpy.ops.wm.read_factory_settings(use_empty=True)

    props = cfg["proportions"]
    ws = float(props["BodyWidthScale"])
    ds = float(props["BodyDepthScale"])
    hs = float(props["BodyHeightScale"])
    hds = float(props["HeadScale"])

    mat_skin = _mat("Skin", cfg["skin_rgb"], 0.55)
    mat_hair = _mat("Hair", cfg["hair_rgb"], 0.58)
    mat_upper = _mat("UpperClothing", cfg["upper_rgb"], 0.78, cfg["upper_texture_path"])
    mat_lower = _mat("LowerClothing", cfg["lower_rgb"], 0.80, cfg["lower_texture_path"])
    mat_belt = _mat("Waistband", [228, 224, 218], 0.70)
    mat_shoe = _mat("Shoes", cfg["shoe_rgb"], 0.55)
    mat_sole = _mat("ShoeSole", [230, 230, 232], 0.65)

    # 16-bone R15 Armature
    arm_data = bpy.data.armatures.new("R15_Armature")
    arm_obj = bpy.data.objects.new("R15_Rig", arm_data)
    bpy.context.collection.objects.link(arm_obj)
    bpy.context.view_layer.objects.active = arm_obj
    bpy.ops.object.mode_set(mode="EDIT")
    bone_specs = {
        "HumanoidRootPart": ((0, 0, 1.0 * hs), (0, 0, 1.3 * hs), None),
        "LowerTorso": ((0, 0, 1.0 * hs), (0, 0, 1.25 * hs), "HumanoidRootPart"),
        "UpperTorso": ((0, 0, 1.25 * hs), (0, 0, 1.95 * hs), "LowerTorso"),
        "Head": ((0, 0, 1.95 * hs), (0, 0, 2.50 * hs), "UpperTorso"),
        "LeftUpperArm": ((-0.46 * ws, 0, 1.85 * hs), (-0.52 * ws, 0, 1.45 * hs), "UpperTorso"),
        "LeftLowerArm": ((-0.52 * ws, 0, 1.45 * hs), (-0.56 * ws, 0, 1.12 * hs), "LeftUpperArm"),
        "LeftHand": ((-0.56 * ws, 0, 1.12 * hs), (-0.56 * ws, 0, 0.96 * hs), "LeftLowerArm"),
        "RightUpperArm": ((0.46 * ws, 0, 1.85 * hs), (0.52 * ws, 0, 1.45 * hs), "UpperTorso"),
        "RightLowerArm": ((0.52 * ws, 0, 1.45 * hs), (0.56 * ws, 0, 1.12 * hs), "RightUpperArm"),
        "RightHand": ((0.56 * ws, 0, 1.12 * hs), (0.56 * ws, 0, 0.96 * hs), "RightLowerArm"),
        "LeftUpperLeg": ((-0.18 * ws, 0, 1.0 * hs), (-0.18 * ws, 0, 0.55 * hs), "LowerTorso"),
        "LeftLowerLeg": ((-0.18 * ws, 0, 0.55 * hs), (-0.18 * ws, 0, 0.14 * hs), "LeftUpperLeg"),
        "LeftFoot": ((-0.18 * ws, 0, 0.14 * hs), (-0.18 * ws, -0.08 * ds, 0.0), "LeftLowerLeg"),
        "RightUpperLeg": ((0.18 * ws, 0, 1.0 * hs), (0.18 * ws, 0, 0.55 * hs), "LowerTorso"),
        "RightLowerLeg": ((0.18 * ws, 0, 0.55 * hs), (0.18 * ws, 0, 0.14 * hs), "RightUpperLeg"),
        "RightFoot": ((0.18 * ws, 0, 0.14 * hs), (0.18 * ws, -0.08 * ds, 0.0), "RightLowerLeg"),
    }
    ebones = {}
    for bn, (h_pt, t_pt, par) in bone_specs.items():
        b = arm_data.edit_bones.new(bn)
        b.head = Vector(h_pt)
        b.tail = Vector(t_pt)
        if par:
            b.parent = ebones[par]
        ebones[bn] = b
    bpy.ops.object.mode_set(mode="OBJECT")

    # Sculpted Head + Neck (NO fabricated facial features)
    bpy.ops.mesh.primitive_uv_sphere_add(segments=28, ring_count=18, radius=0.23 * hds, location=(0, 0, 2.24 * hs))
    head = bpy.context.active_object
    head.scale = (0.90, 0.96, 1.12)
    bpy.ops.object.transform_apply(scale=True)
    _smooth_and_subsurf(head, 1)
    head.data.materials.append(mat_skin)
    _skin(head, arm_obj, "Head")

    _organic_limb("Neck", (0, 0, 1.98 * hs), 0.10 * ws, 0.115 * ws, 0.18 * hs, 0.0, mat_skin, arm_obj, "Head")

    # Layered Natural-Volume Bob Hair (Crown + Left/Right Side Locks + Tapered Back Shell)
    bpy.ops.mesh.primitive_uv_sphere_add(segments=28, ring_count=16, radius=0.25 * hds, location=(0, 0.03 * ds, 2.29 * hs))
    hc = bpy.context.active_object
    hc.name = "HairCrown"
    hc.scale = (1.04, 1.05, 0.98)
    bpy.ops.object.transform_apply(scale=True)
    for v in hc.data.vertices:
        if v.co.y < -0.04 * hds and v.co.z < 0.10 * hds:
            v.co.y = -0.02 * hds
    _smooth_and_subsurf(hc, 1)
    hc.data.materials.append(mat_hair)
    _skin(hc, arm_obj, "Head")

    for side, sx in (("Left", -1.0), ("Right", 1.0)):
        bpy.ops.mesh.primitive_uv_sphere_add(segments=18, ring_count=12, radius=0.14 * hds, location=(sx * 0.19 * hds, 0.04 * ds, 2.13 * hs))
        lock = bpy.context.active_object
        lock.name = f"Hair{side}Lock"
        lock.scale = (0.65, 1.10, 1.65)
        lock.rotation_euler = (math.radians(8), math.radians(sx * -10), 0)
        _smooth_and_subsurf(lock, 1)
        lock.data.materials.append(mat_hair)
        _skin(lock, arm_obj, "Head")

    bpy.ops.mesh.primitive_uv_sphere_add(segments=24, ring_count=14, radius=0.22 * hds, location=(0, 0.11 * ds, 2.09 * hs))
    hb = bpy.context.active_object
    hb.name = "HairBackBob"
    hb.scale = (1.05, 0.72, 1.35)
    _smooth_and_subsurf(hb, 1)
    hb.data.materials.append(mat_hair)
    _skin(hb, arm_obj, "Head")

    # Organic Tapered Torso with Sloped Shoulders & Contoured Waist
    bpy.ops.mesh.primitive_uv_sphere_add(segments=28, ring_count=18, radius=0.38 * ws, location=(0, 0, 1.60 * hs))
    ut = bpy.context.active_object
    ut.name = "UpperTorso"
    ut.scale = (1.05, 0.62 * ds / max(0.5, ws), 0.96 * hs / max(0.5, ws))
    bpy.ops.object.transform_apply(scale=True)
    for v in ut.data.vertices:
        if v.co.z < -0.05:
            v.co.x *= 0.85
            v.co.y *= 0.88
    _smooth_and_subsurf(ut, 1)
    ut.data.materials.append(mat_upper)
    _uv_cyl(ut)
    _skin(ut, arm_obj, "UpperTorso")

    # White Waistband
    bpy.ops.mesh.primitive_torus_add(major_radius=0.28 * ws, minor_radius=0.032 * hs, location=(0, 0, 1.24 * hs))
    belt = bpy.context.active_object
    belt.scale = (1.05, 0.72, 1.0)
    _smooth_and_subsurf(belt, 1)
    belt.data.materials.append(mat_belt)
    _skin(belt, arm_obj, "LowerTorso")

    # Flared Pleated Skirt with Vertical Cylindrical UVs
    bpy.ops.mesh.primitive_cone_add(vertices=36, radius1=0.47 * ws, radius2=0.30 * ws, depth=0.58 * hs, location=(0, 0, 0.95 * hs))
    skirt = bpy.context.active_object
    skirt.name = "LowerTorso_Skirt"
    skirt.scale = (1.0, 0.74, 1.0)
    bpy.ops.object.transform_apply(scale=True)
    for v in skirt.data.vertices:
        if v.co.z < 0:
            ang = math.atan2(v.co.y, v.co.x)
            rip = 1.0 + 0.055 * math.sin(ang * 16.0)
            v.co.x *= rip
            v.co.y *= rip
    _smooth_and_subsurf(skirt, 1)
    skirt.data.materials.append(mat_lower)
    _uv_cyl(skirt)
    _skin(skirt, arm_obj, "LowerTorso")

    # Organic Tapered Sleeves + Rounded Shoulders + Hands
    for side, sx in (("Left", -1.0), ("Right", 1.0)):
        bpy.ops.mesh.primitive_uv_sphere_add(segments=16, ring_count=12, radius=0.13 * ws, location=(sx * 0.42 * ws, 0, 1.82 * hs))
        sh = bpy.context.active_object
        _smooth_and_subsurf(sh, 1)
        sh.data.materials.append(mat_upper)
        _uv_cyl(sh)
        _skin(sh, arm_obj, f"{side}UpperArm")

        _organic_limb(f"{side}UpperArm", (sx * 0.47 * ws, 0, 1.64 * hs), 0.125 * ws, 0.105 * ws, 0.36 * hs, sx * -10.0, mat_upper, arm_obj, f"{side}UpperArm")
        _organic_limb(f"{side}LowerArm", (sx * 0.52 * ws, 0, 1.31 * hs), 0.102 * ws, 0.085 * ws, 0.34 * hs, sx * -4.0, mat_upper, arm_obj, f"{side}LowerArm")

        bpy.ops.mesh.primitive_uv_sphere_add(segments=14, ring_count=10, radius=0.085 * ws, location=(sx * 0.54 * ws, 0, 1.10 * hs))
        hd = bpy.context.active_object
        hd.scale = (0.85, 0.72, 1.25)
        _smooth_and_subsurf(hd, 1)
        hd.data.materials.append(mat_skin)
        _skin(hd, arm_obj, f"{side}Hand")

    # Contoured Bare Calves + Rounded Sneakers with White Soles
    for side, sx in (("Left", -1.0), ("Right", 1.0)):
        _organic_limb(f"{side}LowerLeg", (sx * 0.17 * ws, 0, 0.44 * hs), 0.115 * ws, 0.088 * ws, 0.56 * hs, 0.0, mat_skin, arm_obj, f"{side}LowerLeg")

        bpy.ops.mesh.primitive_uv_sphere_add(segments=16, ring_count=12, radius=0.14 * ws, location=(sx * 0.17 * ws, -0.05 * ds, 0.10 * hs))
        ft = bpy.context.active_object
        ft.scale = (0.82, 1.45, 0.52)
        _smooth_and_subsurf(ft, 1)
        ft.data.materials.append(mat_shoe)
        _skin(ft, arm_obj, f"{side}Foot")

        bpy.ops.mesh.primitive_cylinder_add(vertices=20, radius=0.125 * ws, depth=0.045 * hs, location=(sx * 0.17 * ws, -0.05 * ds, 0.025 * hs))
        sl = bpy.context.active_object
        sl.scale = (0.95, 1.55, 1.0)
        _smooth_and_subsurf(sl, 0)
        sl.data.materials.append(mat_sole)
        _skin(sl, arm_obj, f"{side}Foot")

    bpy.ops.export_scene.gltf(filepath=cfg["glb_path"], export_format="GLB")
    bpy.ops.export_scene.fbx(filepath=cfg["fbx_path"], use_selection=False, add_leaf_bones=False)

    # EEVEE Lighting + Matching Rear-3/4, Side, and Front Renders
    scene = bpy.context.scene
    scene.render.engine = "BLENDER_EEVEE"
    for loc, eng, col in (
        ((2.5, 3.5, 3.5), 220.0, (1.0, 0.94, 0.86)),   # Rear key light matching overhead indoor room
        ((-2.8, -3.0, 2.8), 160.0, (1.0, 0.96, 0.90)), # Front fill
        ((3.5, 0.0, 2.5), 110.0, (0.88, 0.94, 1.0)),   # Cool side rim
    ):
        ld = bpy.data.lights.new("CharLight", type="POINT")
        ld.energy = eng
        ld.color = col
        ld.shadow_soft_size = 0.7
        lo = bpy.data.objects.new("CharLight", ld)
        lo.location = loc
        bpy.context.collection.objects.link(lo)

    scene.render.resolution_x = 512
    scene.render.resolution_y = 640
    if scene.world is None:
        scene.world = bpy.data.worlds.new("World")
    scene.world.use_nodes = False
    scene.world.color = (0.04, 0.06, 0.11)

    cam_data = bpy.data.cameras.new("CharCam")
    cam_data.lens = 45.0
    cam_obj = bpy.data.objects.new("CharCam", cam_data)
    bpy.context.collection.objects.link(cam_obj)
    scene.camera = cam_obj

    target = Vector((0.0, 0.0, 1.25 * hs))
    views = [
        ("render_rear_3q", Vector((2.1, 3.4, 2.85 * hs))),  # Elevated rear-3/4 matching video camera!
        ("render_side", Vector((4.2, 0.3, 2.35 * hs))),     # Elevated side matching frame_216!
        ("render_front", Vector((0.0, -4.3, 1.45 * hs))),
    ]
    for key, loc in views:
        cam_obj.location = loc
        cam_obj.rotation_euler = (target - loc).to_track_quat("-Z", "Y").to_euler()
        scene.render.filepath = cfg[key]
        bpy.ops.render.render(write_still=True)


if __name__ == "__main__":
    main()
