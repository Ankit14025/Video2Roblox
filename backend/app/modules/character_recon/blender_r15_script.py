"""Blender 5.3 headless script: builds rigged R15 3D mesh, exports GLB/FBX, renders Front/Side/Back."""

import json
import math
import sys
from pathlib import Path

import bpy
from mathutils import Vector


def _srgb_to_linear(c: float) -> float:
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def _make_material(name: str, rgb_255: list[int], roughness: float = 0.75):
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    r, g, b = [_srgb_to_linear(max(0, min(255, v)) / 255.0) for v in rgb_255]
    if bsdf:
        bsdf.inputs["Base Color"].default_value = (r, g, b, 1.0)
        bsdf.inputs["Roughness"].default_value = roughness
    mat.diffuse_color = (r, g, b, 1.0)
    return mat


def _add_box_part(name: str, center: tuple[float, float, float], size: tuple[float, float, float], mat, bevel: float = 0.03):
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=center)
    obj = bpy.context.active_object
    obj.name = name
    obj.scale = size
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    if bevel > 0:
        mod = obj.modifiers.new(name="Bevel", type="BEVEL")
        mod.width = bevel
        mod.segments = 2
        bpy.ops.object.modifier_apply(modifier="Bevel")
    obj.data.materials.append(mat)
    return obj


def main() -> None:
    argv = sys.argv
    cfg_path = Path(argv[argv.index("--") + 1])
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))

    bpy.ops.wm.read_factory_settings(use_empty=True)

    ws = float(cfg["r15_scales"].get("BodyWidthScale", 1.0))
    ds = float(cfg["r15_scales"].get("BodyDepthScale", 1.0))
    hs = float(cfg["r15_scales"].get("BodyHeightScale", 1.0))
    is_skirt = "skirt" in cfg.get("lower_garment_type", "")

    mat_skin = _make_material("Skin", cfg["skin_rgb"], 0.55)
    mat_upper = _make_material("UpperClothing", cfg["upper_rgb"], 0.80)
    mat_lower = _make_material("LowerClothing", cfg["lower_rgb"], 0.80)
    mat_hair = _make_material("Hair", cfg["hair_rgb"], 0.65)
    mat_shoe = _make_material("Shoes", [35, 35, 40], 0.70)

    # Create R15 Armature (Blender Z-up)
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
        "LeftUpperArm": ((-0.65 * ws, 0, 1.85 * hs), (-0.65 * ws, 0, 1.45 * hs), "UpperTorso"),
        "LeftLowerArm": ((-0.65 * ws, 0, 1.45 * hs), (-0.65 * ws, 0, 1.10 * hs), "LeftUpperArm"),
        "LeftHand": ((-0.65 * ws, 0, 1.10 * hs), (-0.65 * ws, 0, 0.95 * hs), "LeftLowerArm"),
        "RightUpperArm": ((0.65 * ws, 0, 1.85 * hs), (0.65 * ws, 0, 1.45 * hs), "UpperTorso"),
        "RightLowerArm": ((0.65 * ws, 0, 1.45 * hs), (0.65 * ws, 0, 1.10 * hs), "RightUpperArm"),
        "RightHand": ((0.65 * ws, 0, 1.10 * hs), (0.65 * ws, 0, 0.95 * hs), "RightLowerArm"),
        "LeftUpperLeg": ((-0.22 * ws, 0, 1.0 * hs), (-0.22 * ws, 0, 0.55 * hs), "LowerTorso"),
        "LeftLowerLeg": ((-0.22 * ws, 0, 0.55 * hs), (-0.22 * ws, 0, 0.14 * hs), "LeftUpperLeg"),
        "LeftFoot": ((-0.22 * ws, 0, 0.14 * hs), (-0.22 * ws, -0.08 * ds, 0.0), "LeftLowerLeg"),
        "RightUpperLeg": ((0.22 * ws, 0, 1.0 * hs), (0.22 * ws, 0, 0.55 * hs), "LowerTorso"),
        "RightLowerLeg": ((0.22 * ws, 0, 0.55 * hs), (0.22 * ws, 0, 0.14 * hs), "RightUpperLeg"),
        "RightFoot": ((0.22 * ws, 0, 0.14 * hs), (0.22 * ws, -0.08 * ds, 0.0), "RightLowerLeg"),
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

    # Build R15 Part Meshes & skin each to its bone
    part_defs = [
        ("UpperTorso", (0, 0, 1.60 * hs), (0.85 * ws, 0.45 * ds, 0.70 * hs), mat_upper, "UpperTorso"),
        ("LowerTorso", (0, 0, 1.12 * hs), ((1.02 if is_skirt else 0.82) * ws, (0.58 if is_skirt else 0.44) * ds, 0.28 * hs), mat_lower, "LowerTorso"),
        ("Head", (0, 0, 2.24 * hs), (0.52 * ws, 0.52 * ds, 0.54 * hs), mat_skin, "Head"),
        ("LeftUpperArm", (-0.65 * ws, 0, 1.66 * hs), (0.34 * ws, 0.34 * ds, 0.42 * hs), mat_upper, "LeftUpperArm"),
        ("LeftLowerArm", (-0.65 * ws, 0, 1.26 * hs), (0.32 * ws, 0.32 * ds, 0.36 * hs), mat_skin, "LeftLowerArm"),
        ("LeftHand", (-0.65 * ws, 0, 1.02 * hs), (0.28 * ws, 0.28 * ds, 0.14 * hs), mat_skin, "LeftHand"),
        ("RightUpperArm", (0.65 * ws, 0, 1.66 * hs), (0.34 * ws, 0.34 * ds, 0.42 * hs), mat_upper, "RightUpperArm"),
        ("RightLowerArm", (0.65 * ws, 0, 1.26 * hs), (0.32 * ws, 0.32 * ds, 0.36 * hs), mat_skin, "RightLowerArm"),
        ("RightHand", (0.65 * ws, 0, 1.02 * hs), (0.28 * ws, 0.28 * ds, 0.14 * hs), mat_skin, "RightHand"),
        ("LeftUpperLeg", (-0.22 * ws, 0, 0.78 * hs), ((0.48 if is_skirt else 0.38) * ws, (0.48 if is_skirt else 0.38) * ds, 0.46 * hs), mat_lower, "LeftUpperLeg"),
        ("LeftLowerLeg", (-0.22 * ws, 0, 0.34 * hs), (0.35 * ws, 0.35 * ds, 0.42 * hs), mat_skin if is_skirt else mat_lower, "LeftLowerLeg"),
        ("LeftFoot", (-0.22 * ws, -0.04 * ds, 0.07 * hs), (0.36 * ws, 0.46 * ds, 0.14 * hs), mat_shoe, "LeftFoot"),
        ("RightUpperLeg", (0.22 * ws, 0, 0.78 * hs), ((0.48 if is_skirt else 0.38) * ws, (0.48 if is_skirt else 0.38) * ds, 0.46 * hs), mat_lower, "RightUpperLeg"),
        ("RightLowerLeg", (0.22 * ws, 0, 0.34 * hs), (0.35 * ws, 0.35 * ds, 0.42 * hs), mat_skin if is_skirt else mat_lower, "RightLowerLeg"),
        ("RightFoot", (0.22 * ws, -0.04 * ds, 0.07 * hs), (0.36 * ws, 0.46 * ds, 0.14 * hs), mat_shoe, "RightFoot"),
        # Hair crown + back hair
        ("HairCrown", (0, 0.03 * ds, 2.46 * hs), (0.58 * ws, 0.58 * ds, 0.22 * hs), mat_hair, "Head"),
        ("HairBack", (0, 0.23 * ds, 2.18 * hs), (0.56 * ws, 0.16 * ds, 0.52 * hs), mat_hair, "Head"),
    ]

    if cfg.get("headwear_rgb"):
        mat_hat = _make_material("Headwear", cfg["headwear_rgb"], 0.75)
        part_defs.append(("HatBrim", (0, 0, 2.54 * hs), (0.80 * ws, 0.80 * ds, 0.06 * hs), mat_hat, "Head"))
        part_defs.append(("HatCrown", (0, 0, 2.66 * hs), (0.54 * ws, 0.54 * ds, 0.22 * hs), mat_hat, "Head"))

    for pname, center, size, mat, bone_name in part_defs:
        obj = _add_box_part(pname, center, size, mat, bevel=0.025)
        vg = obj.vertex_groups.new(name=bone_name)
        vg.add([v.index for v in obj.data.vertices], 1.0, "REPLACE")
        obj.parent = arm_obj
        mod = obj.modifiers.new(name="Armature", type="ARMATURE")
        mod.object = arm_obj

    # Export GLB & FBX
    glb_path = cfg["glb_path"]
    fbx_path = cfg["fbx_path"]
    bpy.ops.export_scene.gltf(filepath=glb_path, export_format="GLB")
    bpy.ops.export_scene.fbx(filepath=fbx_path, use_selection=False, add_leaf_bones=False)

    # Render Front, Side, Back previews via fast CPU Workbench
    scene = bpy.context.scene
    scene.render.engine = "BLENDER_WORKBENCH"
    scene.display.shading.light = "STUDIO"
    scene.display.shading.color_type = "MATERIAL"
    scene.render.resolution_x = 384
    scene.render.resolution_y = 512
    scene.render.film_transparent = False
    if scene.world is None:
        scene.world = bpy.data.worlds.new("World")
    scene.world.use_nodes = False
    scene.world.color = (0.03, 0.05, 0.10)

    cam_data = bpy.data.cameras.new("PreviewCam")
    cam_obj = bpy.data.objects.new("PreviewCam", cam_data)
    bpy.context.collection.objects.link(cam_obj)
    scene.camera = cam_obj

    target = Vector((0.0, 0.0, 1.32 * hs))
    views = [
        ("preview_front_path", Vector((0.0, -4.4, 1.45 * hs))),
        ("preview_side_path", Vector((4.4, 0.0, 1.45 * hs))),
        ("preview_back_path", Vector((0.0, 4.4, 1.45 * hs))),
    ]
    for key, loc in views:
        cam_obj.location = loc
        direction = target - loc
        cam_obj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
        scene.render.filepath = cfg[key]
        bpy.ops.render.render(write_still=True)


if __name__ == "__main__":
    main()
