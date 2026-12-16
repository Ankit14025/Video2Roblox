"""Blender 5.3.0 prototype: sculpted R15 character with UV garment textures & EEVEE renders."""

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


def _smooth_obj(obj):
    for p in obj.data.polygons:
        p.use_smooth = True


def _skin_to_bone(obj, arm_obj, bone_name: str):
    vg = obj.vertex_groups.new(name=bone_name)
    vg.add([v.index for v in obj.data.vertices], 1.0, "REPLACE")
    obj.parent = arm_obj
    mod = obj.modifiers.new("Armature", "ARMATURE")
    mod.object = arm_obj


def _uv_cylinder_project(obj, vertical: bool = True):
    """Assign clean cylindrical UVs so vertical garment stripes stay strictly vertical."""
    mesh = obj.data
    if not mesh.uv_layers:
        mesh.uv_layers.new(name="UVMap")
    uv_layer = mesh.uv_layers.active.data
    zs = [v.co.z for v in mesh.vertices]
    z_min, z_max = min(zs), max(zs)
    z_span = max(1e-5, z_max - z_min)
    for poly in mesh.polygons:
        for loop_idx in poly.loop_indices:
            v = mesh.vertices[mesh.loops[loop_idx].vertex_index]
            u = (math.atan2(v.co.y, v.co.x) + math.pi) / (2.0 * math.pi)
            v_coord = (v.co.z - z_min) / z_span
            uv_layer[loop_idx].uv = (u, v_coord) if vertical else (v_coord, u)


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
    mat_hair = _mat("Hair", cfg["hair_rgb"], 0.60)
    mat_upper = _mat("UpperClothing", cfg["upper_rgb"], 0.78, cfg["upper_texture_path"])
    mat_lower = _mat("LowerClothing", cfg["lower_rgb"], 0.80, cfg["lower_texture_path"])
    mat_belt = _mat("Waistband", [225, 222, 215], 0.70)
    mat_shoe = _mat("Shoes", cfg["shoe_rgb"], 0.55)
    mat_sole = _mat("ShoeSole", [225, 225, 225], 0.65)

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
        "LeftUpperArm": ((-0.54 * ws, 0, 1.85 * hs), (-0.58 * ws, 0, 1.45 * hs), "UpperTorso"),
        "LeftLowerArm": ((-0.58 * ws, 0, 1.45 * hs), (-0.60 * ws, 0, 1.10 * hs), "LeftUpperArm"),
        "LeftHand": ((-0.60 * ws, 0, 1.10 * hs), (-0.60 * ws, 0, 0.95 * hs), "LeftLowerArm"),
        "RightUpperArm": ((0.54 * ws, 0, 1.85 * hs), (0.58 * ws, 0, 1.45 * hs), "UpperTorso"),
        "RightLowerArm": ((0.58 * ws, 0, 1.45 * hs), (0.60 * ws, 0, 1.10 * hs), "RightUpperArm"),
        "RightHand": ((0.60 * ws, 0, 1.10 * hs), (0.60 * ws, 0, 0.95 * hs), "RightLowerArm"),
        "LeftUpperLeg": ((-0.19 * ws, 0, 1.0 * hs), (-0.19 * ws, 0, 0.55 * hs), "LowerTorso"),
        "LeftLowerLeg": ((-0.19 * ws, 0, 0.55 * hs), (-0.19 * ws, 0, 0.14 * hs), "LeftUpperLeg"),
        "LeftFoot": ((-0.19 * ws, 0, 0.14 * hs), (-0.19 * ws, -0.08 * ds, 0.0), "LeftLowerLeg"),
        "RightUpperLeg": ((0.19 * ws, 0, 1.0 * hs), (0.19 * ws, 0, 0.55 * hs), "LowerTorso"),
        "RightLowerLeg": ((0.19 * ws, 0, 0.55 * hs), (0.19 * ws, 0, 0.14 * hs), "RightUpperLeg"),
        "RightFoot": ((0.19 * ws, 0, 0.14 * hs), (0.19 * ws, -0.08 * ds, 0.0), "RightLowerLeg"),
    }
    ebones = {}
    for bname, (head, tail, parent) in bone_specs.items():
        b = arm_data.edit_bones.new(bname)
        b.head = Vector(head)
        b.tail = Vector(tail)
        if parent:
            b.parent = ebones[parent]
        ebones[bname] = b
    bpy.ops.object.mode_set(mode="OBJECT")

    # Sculpted Head + Neck + Nose hint (no cube!)
    bpy.ops.mesh.primitive_uv_sphere_add(segments=24, ring_count=16, radius=0.25 * hds, location=(0, 0, 2.24 * hs))
    head = bpy.context.active_object
    head.name = "Head"
    head.scale = (0.92, 0.98, 1.12)
    bpy.ops.object.transform_apply(scale=True)
    _smooth_obj(head)
    head.data.materials.append(mat_skin)
    _skin_to_bone(head, arm_obj, "Head")

    bpy.ops.mesh.primitive_cylinder_add(vertices=16, radius=0.11 * ws, depth=0.18 * hs, location=(0, 0, 1.98 * hs))
    neck = bpy.context.active_object
    neck.name = "Neck"
    _smooth_obj(neck)
    neck.data.materials.append(mat_skin)
    _skin_to_bone(neck, arm_obj, "Head")

    # Volumetric Shoulder-Length Bob Hair (framing face without covering front)
    bpy.ops.mesh.primitive_uv_sphere_add(segments=24, ring_count=16, radius=0.265 * hds, location=(0, 0.05 * ds, 2.29 * hs))
    hair_top = bpy.context.active_object
    hair_top.name = "HairCrown"
    hair_top.scale = (1.02, 1.02, 1.04)
    bpy.ops.object.transform_apply(scale=True)
    for v in hair_top.data.vertices:
        if v.co.y < -0.02 * hds and v.co.z < 0.14 * hds:
            v.co.y = -0.01 * hds
    _smooth_obj(hair_top)
    hair_top.data.materials.append(mat_hair)
    _skin_to_bone(hair_top, arm_obj, "Head")

    bpy.ops.mesh.primitive_cylinder_add(vertices=24, radius=0.26 * hds, depth=0.38 * hs, location=(0, 0.06 * ds, 2.08 * hs))
    hair_bob = bpy.context.active_object
    hair_bob.name = "HairBob"
    for v in hair_bob.data.vertices:
        if v.co.y < -0.06 * hds:
            v.co.y = -0.02 * hds
        if v.co.z < 0:
            v.co.x *= 1.12
            v.co.y *= 1.08
    _smooth_obj(hair_bob)
    hair_bob.data.materials.append(mat_hair)
    _skin_to_bone(hair_bob, arm_obj, "Head")

    # Sculpted Upper Torso (beveled & tapered) + Waistband
    bpy.ops.mesh.primitive_cylinder_add(vertices=20, radius=0.38 * ws, depth=0.66 * hs, location=(0, 0, 1.60 * hs))
    ut = bpy.context.active_object
    ut.name = "UpperTorso"
    ut.scale = (1.05, 0.62 * ds / max(0.5, ws), 1.0)
    bpy.ops.object.transform_apply(scale=True)
    for v in ut.data.vertices:
        if v.co.z < 0:
            v.co.x *= 0.84
            v.co.y *= 0.88
    _smooth_obj(ut)
    ut.data.materials.append(mat_upper)
    _uv_cylinder_project(ut)
    _skin_to_bone(ut, arm_obj, "UpperTorso")

    bpy.ops.mesh.primitive_cylinder_add(vertices=20, radius=0.33 * ws, depth=0.07 * hs, location=(0, 0, 1.25 * hs))
    belt = bpy.context.active_object
    belt.name = "Waistband"
    belt.scale = (1.02, 0.60, 1.0)
    bpy.ops.object.transform_apply(scale=True)
    _smooth_obj(belt)
    belt.data.materials.append(mat_belt)
    _skin_to_bone(belt, arm_obj, "LowerTorso")

    # Flared Pleated Skirt (LowerTorso + upper legs silhouette)
    bpy.ops.mesh.primitive_cone_add(vertices=32, radius1=0.49 * ws, radius2=0.33 * ws, depth=0.58 * hs, location=(0, 0, 0.96 * hs))
    skirt = bpy.context.active_object
    skirt.name = "LowerTorso_Skirt"
    skirt.scale = (1.0, 0.72, 1.0)
    bpy.ops.object.transform_apply(scale=True)
    # Subtle vertical pleat ripples on bottom rim
    for v in skirt.data.vertices:
        if v.co.z < 0:
            ang = math.atan2(v.co.y, v.co.x)
            ripple = 1.0 + 0.05 * math.sin(ang * 14.0)
            v.co.x *= ripple
            v.co.y *= ripple
    _smooth_obj(skirt)
    skirt.data.materials.append(mat_lower)
    _uv_cylinder_project(skirt)
    _skin_to_bone(skirt, arm_obj, "LowerTorso")

    # Long-Sleeve Tapered Arms + Hands
    for side, sx in (("Left", -1.0), ("Right", 1.0)):
        bpy.ops.mesh.primitive_cylinder_add(vertices=16, radius=0.125 * ws, depth=0.38 * hs, location=(sx * 0.50 * ws, 0, 1.66 * hs))
        ua = bpy.context.active_object
        ua.name = f"{side}UpperArm"
        ua.rotation_euler = (0, math.radians(sx * -8.0), 0)
        _smooth_obj(ua)
        ua.data.materials.append(mat_upper)
        _uv_cylinder_project(ua)
        _skin_to_bone(ua, arm_obj, f"{side}UpperArm")

        bpy.ops.mesh.primitive_cylinder_add(vertices=16, radius=0.105 * ws, depth=0.34 * hs, location=(sx * 0.55 * ws, 0, 1.32 * hs))
        la = bpy.context.active_object
        la.name = f"{side}LowerArm"
        la.rotation_euler = (0, math.radians(sx * -4.0), 0)
        _smooth_obj(la)
        la.data.materials.append(mat_upper)
        _uv_cylinder_project(la)
        _skin_to_bone(la, arm_obj, f"{side}LowerArm")

        bpy.ops.mesh.primitive_uv_sphere_add(segments=12, ring_count=8, radius=0.095 * ws, location=(sx * 0.56 * ws, 0, 1.10 * hs))
        hd = bpy.context.active_object
        hd.name = f"{side}Hand"
        hd.scale = (0.85, 0.75, 1.2)
        _smooth_obj(hd)
        hd.data.materials.append(mat_skin)
        _skin_to_bone(hd, arm_obj, f"{side}Hand")

    # Bare Lower Legs + Sneakers with White Soles
    for side, sx in (("Left", -1.0), ("Right", 1.0)):
        bpy.ops.mesh.primitive_cylinder_add(vertices=16, radius=0.115 * ws, depth=0.56 * hs, location=(sx * 0.18 * ws, 0, 0.44 * hs))
        ll = bpy.context.active_object
        ll.name = f"{side}LowerLeg"
        _smooth_obj(ll)
        ll.data.materials.append(mat_skin)
        _skin_to_bone(ll, arm_obj, f"{side}LowerLeg")

        bpy.ops.mesh.primitive_cube_add(size=1.0, location=(sx * 0.18 * ws, -0.05 * ds, 0.10 * hs))
        ft = bpy.context.active_object
        ft.name = f"{side}Foot"
        ft.scale = (0.24 * ws, 0.38 * ds, 0.12 * hs)
        bpy.ops.object.transform_apply(scale=True)
        mod = ft.modifiers.new("Bevel", "BEVEL")
        mod.width = 0.03
        mod.segments = 2
        bpy.ops.object.modifier_apply(modifier="Bevel")
        _smooth_obj(ft)
        ft.data.materials.append(mat_shoe)
        _skin_to_bone(ft, arm_obj, f"{side}Foot")

        bpy.ops.mesh.primitive_cube_add(size=1.0, location=(sx * 0.18 * ws, -0.05 * ds, 0.025 * hs))
        sl = bpy.context.active_object
        sl.name = f"{side}Sole"
        sl.scale = (0.25 * ws, 0.39 * ds, 0.045 * hs)
        bpy.ops.object.transform_apply(scale=True)
        sl.data.materials.append(mat_sole)
        _skin_to_bone(sl, arm_obj, f"{side}Foot")

    # Export GLB & FBX
    bpy.ops.export_scene.gltf(filepath=cfg["glb_path"], export_format="GLB")
    bpy.ops.export_scene.fbx(filepath=cfg["fbx_path"], use_selection=False, add_leaf_bones=False)

    # EEVEE Studio 3-Point Lighting + Front, Side, Three-Quarter Renders
    scene = bpy.context.scene
    scene.render.engine = "BLENDER_EEVEE"
    for loc, eng, col in (
        ((2.8, -3.5, 3.2), 180.0, (1.0, 0.95, 0.88)),
        ((-3.0, -2.5, 2.2), 90.0, (0.85, 0.92, 1.0)),
        ((0.0, 3.5, 3.0), 110.0, (1.0, 1.0, 1.0)),
    ):
        ld = bpy.data.lights.new("CharLight", type="POINT")
        ld.energy = eng
        ld.color = col
        ld.shadow_soft_size = 0.6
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
    cam_data.lens = 50.0
    cam_obj = bpy.data.objects.new("CharCam", cam_data)
    bpy.context.collection.objects.link(cam_obj)
    scene.camera = cam_obj

    target = Vector((0.0, 0.0, 1.32 * hs))
    views = [
        ("render_front", Vector((0.0, -4.3, 1.40 * hs))),
        ("render_side", Vector((4.3, 0.0, 1.40 * hs))),
        ("render_3q", Vector((2.9, -3.2, 1.65 * hs))),
    ]
    for key, loc in views:
        cam_obj.location = loc
        cam_obj.rotation_euler = (target - loc).to_track_quat("-Z", "Y").to_euler()
        scene.render.filepath = cfg[key]
        bpy.ops.render.render(write_still=True)


if __name__ == "__main__":
    main()
