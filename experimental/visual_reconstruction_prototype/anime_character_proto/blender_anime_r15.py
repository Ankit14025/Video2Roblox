"""Blender 5.3.0 + Roblox R15 builder for the uploaded anime character (spiky white hair, round sunglasses, oversized white long-sleeve, black pants, grey sneakers)."""

import json
import math
import sys
from pathlib import Path

import bpy
from mathutils import Euler, Vector


def _srgb(c: float) -> float:
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def _mat(name: str, rgb: list[int], roughness: float = 0.70, tex_path: str | None = None, metallic: float = 0.0):
    m = bpy.data.materials.new(name=name)
    m.use_nodes = True
    nt = m.node_tree
    bsdf = nt.nodes.get("Principled BSDF")
    r, g, b = [_srgb(max(0, min(255, v)) / 255.0) for v in rgb]
    if bsdf:
        bsdf.inputs["Base Color"].default_value = (r, g, b, 1.0)
        bsdf.inputs["Roughness"].default_value = roughness
        bsdf.inputs["Metallic"].default_value = metallic
        if tex_path and Path(tex_path).exists():
            tex = nt.nodes.new("ShaderNodeTexImage")
            tex.image = bpy.data.images.load(tex_path)
            nt.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
    m.diffuse_color = (r, g, b, 1.0)
    return m


def _smooth(obj):
    for p in obj.data.polygons:
        p.use_smooth = True


def _skin(obj, arm_obj, bone: str):
    vg = obj.vertex_groups.new(name=bone)
    vg.add([v.index for v in obj.data.vertices], 1.0, "REPLACE")
    obj.parent = arm_obj
    mod = obj.modifiers.new("Armature", "ARMATURE")
    mod.object = arm_obj


def _make_face_texture(out_path: Path, skin_rgb: list[int]) -> None:
    """Draw a clean anime-style face texture (bright blue eyes, brows, confident smile) on UV."""
    img = Image.new("RGB", (512, 512), tuple(skin_rgb))
    d = ImageDraw.Draw(img)
    # Eyes centered on front UV (x ~ 256, y ~ 260)
    for ex in (205, 307):
        # Eyebrow
        d.line([(ex - 26, 215), (ex + 26, 222)], fill=(210, 215, 225), width=5)
        # Eye white + bright cyan/blue iris + pupil
        d.ellipse([ex - 22, 232, ex + 22, 258], fill=(248, 250, 255), outline=(40, 42, 50), width=3)
        d.ellipse([ex - 11, 234, ex + 11, 256], fill=(55, 165, 235))
        d.ellipse([ex - 5, 240, ex + 5, 250], fill=(18, 30, 55))
        d.ellipse([ex - 7, 237, ex - 2, 242], fill=(255, 255, 255))
    # Subtle nose shadow & confident smirk
    d.line([(256, 272), (253, 286)], fill=(185, 145, 125), width=3)
    d.arc([232, 294, 280, 316], start=15, end=165, fill=(95, 65, 60), width=4)
    img.save(out_path)


def _planar_front_uv(obj):
    mesh = obj.data
    if not mesh.uv_layers:
        mesh.uv_layers.new(name="UVMap")
    uv = mesh.uv_layers.active.data
    xs = [v.co.x for v in mesh.vertices]
    zs = [v.co.z for v in mesh.vertices]
    x0, x1 = min(xs), max(xs)
    z0, z1 = min(zs), max(zs)
    for poly in mesh.polygons:
        for li in poly.loop_indices:
            v = mesh.vertices[mesh.loops[li].vertex_index]
            if v.co.y < 0:
                u = 0.25 + 0.50 * ((v.co.x - x0) / max(1e-5, x1 - x0))
                vv = 0.22 + 0.56 * ((v.co.z - z0) / max(1e-5, z1 - z0))
            else:
                u, vv = 0.05, 0.05
            uv[li].uv = (u, vv)


def main() -> None:
    argv = sys.argv
    cfg = json.loads(Path(argv[argv.index("--") + 1]).read_text(encoding="utf-8"))
    bpy.ops.wm.read_factory_settings(use_empty=True)

    skin_rgb = [235, 200, 178]
    face_tex = Path(cfg["face_tex_path"])

    m_face = _mat("FaceMat", skin_rgb, 0.55, str(face_tex))
    m_skin = _mat("SkinMat", skin_rgb, 0.55)
    m_hair = _mat("WhiteHair", [235, 238, 245], 0.55)
    m_shirt = _mat("OversizedWhiteShirt", [240, 242, 247], 0.80)
    m_pants = _mat("SlimBlackPants", [22, 23, 28], 0.78)
    m_shoe = _mat("GreySneaker", [130, 132, 138], 0.65)
    m_sole = _mat("WhiteSole", [238, 238, 240], 0.60)
    m_lens = _mat("SunglassLens", [18, 22, 32], 0.15, metallic=0.2)
    m_frame = _mat("SunglassFrame", [175, 180, 190], 0.25, metallic=0.85)

    hs, ws, ds = 1.05, 0.88, 0.84  # Tall slender anime proportions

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
        "LeftUpperArm": ((-0.58 * ws, 0, 1.85 * hs), (-0.64 * ws, 0, 1.45 * hs), "UpperTorso"),
        "LeftLowerArm": ((-0.64 * ws, 0, 1.45 * hs), (-0.68 * ws, 0, 1.10 * hs), "LeftUpperArm"),
        "LeftHand": ((-0.68 * ws, 0, 1.10 * hs), (-0.68 * ws, 0, 0.95 * hs), "LeftLowerArm"),
        "RightUpperArm": ((0.58 * ws, 0, 1.85 * hs), (0.64 * ws, 0, 1.45 * hs), "UpperTorso"),
        "RightLowerArm": ((0.64 * ws, 0, 1.45 * hs), (0.68 * ws, 0, 1.10 * hs), "RightUpperArm"),
        "RightHand": ((0.68 * ws, 0, 1.10 * hs), (0.68 * ws, 0, 0.95 * hs), "RightLowerArm"),
        "LeftUpperLeg": ((-0.19 * ws, 0, 1.0 * hs), (-0.19 * ws, 0, 0.55 * hs), "LowerTorso"),
        "LeftLowerLeg": ((-0.19 * ws, 0, 0.55 * hs), (-0.19 * ws, 0, 0.14 * hs), "LeftUpperLeg"),
        "LeftFoot": ((-0.19 * ws, 0, 0.14 * hs), (-0.19 * ws, -0.08 * ds, 0.0), "LeftLowerLeg"),
        "RightUpperLeg": ((0.19 * ws, 0, 1.0 * hs), (0.19 * ws, 0, 0.55 * hs), "LowerTorso"),
        "RightLowerLeg": ((0.19 * ws, 0, 0.55 * hs), (0.19 * ws, 0, 0.14 * hs), "RightUpperLeg"),
        "RightFoot": ((0.19 * ws, 0, 0.14 * hs), (0.19 * ws, -0.08 * ds, 0.0), "RightLowerLeg"),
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

    # Sculpted Head + Neck + Anime Face
    bpy.ops.mesh.primitive_uv_sphere_add(segments=28, ring_count=18, radius=0.25, location=(0, 0, 2.26 * hs))
    head = bpy.context.active_object
    head.name = "Head"
    head.scale = (0.90, 0.94, 1.12)
    bpy.ops.object.transform_apply(scale=True)
    _smooth(head)
    _planar_front_uv(head)
    head.data.materials.append(m_face)
    _skin(head, arm_obj, "Head")

    bpy.ops.mesh.primitive_cylinder_add(vertices=16, radius=0.11 * ws, depth=0.22 * hs, location=(0, 0, 1.98 * hs))
    neck = bpy.context.active_object
    _smooth(neck)
    neck.data.materials.append(m_skin)
    _skin(neck, arm_obj, "Head")

    # Spiky White/Silver Anime Hair (Crown + 14 angled spiky tufts + bangs)
    bpy.ops.mesh.primitive_uv_sphere_add(segments=20, ring_count=12, radius=0.26, location=(0, 0.03, 2.34 * hs))
    hc = bpy.context.active_object
    hc.scale = (1.02, 1.02, 0.85)
    _smooth(hc)
    hc.data.materials.append(m_hair)
    _skin(hc, arm_obj, "Head")

    for i in range(14):
        ang = i * (2.0 * math.pi / 14.0)
        sx = math.cos(ang) * 0.19
        sy = math.sin(ang) * 0.19 + 0.03
        sz = 2.46 * hs + (0.04 if i % 2 == 0 else -0.02)
        bpy.ops.mesh.primitive_cone_add(vertices=8, radius1=0.095, radius2=0.01, depth=0.28, location=(sx, sy, sz))
        sp = bpy.context.active_object
        sp.rotation_euler = (math.sin(ang) * 0.65, -math.cos(ang) * 0.65, ang)
        _smooth(sp)
        sp.data.materials.append(m_hair)
        _skin(sp, arm_obj, "Head")

    # Front bangs framing above sunglasses
    for bx, bz_off, rot in ((-0.12, 0.02, 0.25), (-0.04, 0.0, 0.08), (0.05, 0.01, -0.10), (0.13, 0.02, -0.28)):
        bpy.ops.mesh.primitive_cone_add(vertices=6, radius1=0.065, radius2=0.008, depth=0.22, location=(bx, -0.21, 2.34 * hs + bz_off))
        bg = bpy.context.active_object
        bg.rotation_euler = (math.radians(155), 0.0, rot)
        _smooth(bg)
        bg.data.materials.append(m_hair)
        _skin(bg, arm_obj, "Head")

    # Round Dark-Tinted Sunglasses + Metallic Bridge & Temples
    for ex in (-0.085, 0.085):
        bpy.ops.mesh.primitive_cylinder_add(vertices=20, radius=0.056, depth=0.016, location=(ex, -0.245, 2.26 * hs))
        ln = bpy.context.active_object
        ln.rotation_euler = (math.radians(90), 0, 0)
        _smooth(ln)
        ln.data.materials.append(m_lens)
        _skin(ln, arm_obj, "Head")

        bpy.ops.mesh.primitive_torus_add(major_radius=0.058, minor_radius=0.007, location=(ex, -0.245, 2.26 * hs))
        rim = bpy.context.active_object
        rim.rotation_euler = (math.radians(90), 0, 0)
        _smooth(rim)
        rim.data.materials.append(m_frame)
        _skin(rim, arm_obj, "Head")

    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0, -0.248, 2.265 * hs))
    br = bpy.context.active_object
    br.scale = (0.07, 0.01, 0.01)
    br.data.materials.append(m_frame)
    _skin(br, arm_obj, "Head")

    # Oversized Loose White Long-Sleeve Sweater (draped past waist!)
    bpy.ops.mesh.primitive_cylinder_add(vertices=24, radius=0.42 * ws, depth=0.82 * hs, location=(0, 0, 1.50 * hs))
    shirt = bpy.context.active_object
    shirt.scale = (1.12, 0.72, 1.0)
    bpy.ops.object.transform_apply(scale=True)
    for v in shirt.data.vertices:
        if v.co.z < -0.1:
            v.co.x *= 1.08  # Loose oversized hem drape
            v.co.y *= 1.08
    _smooth(shirt)
    shirt.data.materials.append(m_shirt)
    _skin(shirt, arm_obj, "UpperTorso")

    # Loose Wide Sleeves + Hands
    for side, sx in (("Left", -1.0), ("Right", 1.0)):
        bpy.ops.mesh.primitive_cylinder_add(vertices=18, radius=0.16 * ws, depth=0.44 * hs, location=(sx * 0.56 * ws, 0, 1.66 * hs))
        ua = bpy.context.active_object
        ua.rotation_euler = (0, math.radians(sx * -12.0), 0)
        _smooth(ua)
        ua.data.materials.append(m_shirt)
        _skin(ua, arm_obj, f"{side}UpperArm")

        bpy.ops.mesh.primitive_cylinder_add(vertices=18, radius=0.145 * ws, depth=0.40 * hs, location=(sx * 0.63 * ws, 0, 1.32 * hs))
        la = bpy.context.active_object
        la.rotation_euler = (0, math.radians(sx * -6.0), 0)
        _smooth(la)
        la.data.materials.append(m_shirt)
        _skin(la, arm_obj, f"{side}LowerArm")

        bpy.ops.mesh.primitive_uv_sphere_add(segments=12, ring_count=8, radius=0.095 * ws, location=(sx * 0.64 * ws, 0, 1.08 * hs))
        hd = bpy.context.active_object
        hd.scale = (0.85, 0.75, 1.2)
        _smooth(hd)
        hd.data.materials.append(m_skin)
        _skin(hd, arm_obj, f"{side}Hand")

    # Slim Black Pants + Grey Canvas Sneakers with White Soles
    for side, sx in (("Left", -1.0), ("Right", 1.0)):
        bpy.ops.mesh.primitive_cylinder_add(vertices=18, radius=0.145 * ws, depth=0.52 * hs, location=(sx * 0.19 * ws, 0, 0.88 * hs))
        ul = bpy.context.active_object
        _smooth(ul)
        ul.data.materials.append(m_pants)
        _skin(ul, arm_obj, f"{side}UpperLeg")

        bpy.ops.mesh.primitive_cylinder_add(vertices=18, radius=0.125 * ws, depth=0.52 * hs, location=(sx * 0.19 * ws, 0, 0.39 * hs))
        ll = bpy.context.active_object
        _smooth(ll)
        ll.data.materials.append(m_pants)
        _skin(ll, arm_obj, f"{side}LowerLeg")

        bpy.ops.mesh.primitive_cube_add(size=1.0, location=(sx * 0.19 * ws, -0.06 * ds, 0.10 * hs))
        ft = bpy.context.active_object
        ft.scale = (0.24 * ws, 0.42 * ds, 0.13 * hs)
        bpy.ops.object.transform_apply(scale=True)
        mod = ft.modifiers.new("Bevel", "BEVEL")
        mod.width = 0.03
        mod.segments = 2
        bpy.ops.object.modifier_apply(modifier="Bevel")
        _smooth(ft)
        ft.data.materials.append(m_shoe)
        _skin(ft, arm_obj, f"{side}Foot")

        bpy.ops.mesh.primitive_cube_add(size=1.0, location=(sx * 0.19 * ws, -0.06 * ds, 0.025 * hs))
        sl = bpy.context.active_object
        sl.scale = (0.255 * ws, 0.435 * ds, 0.045 * hs)
        bpy.ops.object.transform_apply(scale=True)
        sl.data.materials.append(m_sole)
        _skin(sl, arm_obj, f"{side}Foot")

    bpy.ops.export_scene.gltf(filepath=cfg["glb_path"], export_format="GLB")
    bpy.ops.export_scene.fbx(filepath=cfg["fbx_path"], use_selection=False, add_leaf_bones=False)

    scene = bpy.context.scene
    scene.render.engine = "BLENDER_EEVEE"
    for loc, eng, col in (
        ((2.8, -3.6, 3.2), 210.0, (1.0, 0.97, 0.94)),
        ((-3.0, -2.5, 2.2), 110.0, (0.88, 0.94, 1.0)),
        ((0.0, 3.5, 3.0), 120.0, (1.0, 1.0, 1.0)),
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

    target = Vector((0.0, 0.0, 1.35 * hs))
    for key, loc in (
        ("render_front", Vector((0.0, -4.5, 1.45 * hs))),
        ("render_side", Vector((4.5, 0.0, 1.45 * hs))),
        ("render_3q", Vector((3.0, -3.3, 1.70 * hs))),
    ):
        cam_obj.location = loc
        cam_obj.rotation_euler = (target - loc).to_track_quat("-Z", "Y").to_euler()
        scene.render.filepath = cfg[key]
        bpy.ops.render.render(write_still=True)


if __name__ == "__main__":
    main()
