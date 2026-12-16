"""Blender 5.3.0 script: Authentic Roblox R15 Blocky Character Prototype V2 (Face, Balanced Proportions, Short Bob Hair)."""

import json
import math
import sys
from pathlib import Path

import bmesh
import bpy
from mathutils import Vector

# Shared balanced R15 dimensions (in studs) for both Blender & RBXMX parity
BALANCED_R15_DIMS = {
    "torso_w": 1.55,
    "ltorso_w": 1.50,
    "torso_d": 0.78,
    "ltorso_h": 0.40,
    "utorso_h": 1.50,
    "arm_w": 0.62,
    "arm_d": 0.64,
    "uarm_h": 1.16,
    "larm_h": 0.96,
    "hand_h": 0.28,
    "leg_w": 0.74,
    "leg_d": 0.76,
    "uleg_h": 1.24,
    "lleg_h": 1.12,
    "foot_h": 0.28,
    "head_s": 0.96,  # Head base 1.2 * 0.96 = 1.152
}

# 12-piece layered short-bob hair spec relative to Head center (Blender coords: +X right, -Y front, +Z up)
# (name, size_xyz, offset_xyz, rot_deg_xyz)
BOB_HAIR_PIECES = [
    ("HairCrownL", (0.64, 1.06, 0.26), (-0.30, 0.04, 0.48), (4, -10, 0)),
    ("HairCrownR", (0.64, 1.06, 0.26), (0.30, 0.04, 0.48), (4, 10, 0)),
    ("HairTopBack", (1.18, 0.44, 0.34), (0.0, 0.42, 0.40), (18, 0, 0)),
    ("HairBackUpper", (1.22, 0.32, 0.72), (0.0, 0.50, 0.04), (10, 0, 0)),
    ("HairBackLower", (1.10, 0.28, 0.52), (0.0, 0.46, -0.40), (-12, 0, 0)),
    ("HairSideUpperL", (0.24, 0.72, 0.70), (-0.56, 0.06, 0.12), (0, -8, -4)),
    ("HairSideUpperR", (0.24, 0.72, 0.70), (0.56, 0.06, 0.12), (0, 8, 4)),
    ("HairSideLowerL", (0.22, 0.58, 0.52), (-0.54, 0.12, -0.34), (8, 10, 4)),
    ("HairSideLowerR", (0.22, 0.58, 0.52), (0.54, 0.12, -0.34), (8, -10, -4)),
    ("HairBangL", (0.46, 0.22, 0.28), (-0.34, -0.46, 0.38), (-14, -18, 12)),
    ("HairBangR", (0.46, 0.22, 0.28), (0.34, -0.46, 0.38), (-14, 18, -12)),
    ("HairTempleL", (0.18, 0.26, 0.54), (-0.50, -0.32, -0.02), (-6, -6, 8)),
    ("HairTempleR", (0.18, 0.26, 0.54), (0.50, -0.32, -0.02), (-6, 6, -8)),
]


def clear_scene() -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)


def srgb_to_linear(rgb: list[int]) -> tuple[float, float, float, float]:
    out = []
    for c in rgb[:3]:
        v = max(0.0, min(1.0, float(c) / 255.0))
        out.append(v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4)
    return (out[0], out[1], out[2], 1.0)


def make_mat(name: str, rgb: list[int], roughness: float = 0.55) -> bpy.types.Material:
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = srgb_to_linear(rgb)
    bsdf.inputs["Roughness"].default_value = roughness
    return mat


def make_tex_mat(name: str, tex_path: str, roughness: float = 0.65) -> bpy.types.Material:
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nodes = mat.node_tree.nodes
    links = mat.node_tree.links
    bsdf = nodes.get("Principled BSDF")
    bsdf.inputs["Roughness"].default_value = roughness
    tex = nodes.new("ShaderNodeTexImage")
    img = bpy.data.images.load(tex_path, check_existing=True)
    tex.image = img
    tex.extension = "EXTEND"
    links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
    return mat


def add_roblox_block(
    name: str,
    size_xyz: tuple[float, float, float],
    center_xyz: tuple[float, float, float],
    mat: bpy.types.Material,
    bevel: float = 0.03,
    parent: bpy.types.Object | None = None,
) -> bpy.types.Object:
    sx, sy, sz = size_xyz
    mesh = bpy.data.meshes.new(name + "_mesh")
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    bmesh.ops.scale(bm, vec=(sx, sy, sz), verts=bm.verts)
    if bevel > 0:
        bmesh.ops.bevel(
            bm,
            geom=list(bm.edges),
            offset=min(bevel, min(sx, sy, sz) * 0.12),
            segments=2,
            affect="EDGES",
            clamp_overlap=True,
        )
    bm.to_mesh(mesh)
    bm.free()

    mesh.uv_layers.new(name="UVMap")
    uv_layer = mesh.uv_layers.active.data
    for poly in mesh.polygons:
        n = poly.normal
        ax, ay, az = abs(n.x), abs(n.y), abs(n.z)
        for li in poly.loop_indices:
            v = mesh.vertices[mesh.loops[li].vertex_index].co
            if az >= ax and az >= ay:
                u, w = (v.x / max(sx, 1e-4)) + 0.5, (v.y / max(sy, 1e-4)) + 0.5
            elif ax >= ay:
                u, w = (v.y / max(sy, 1e-4)) + 0.5, (v.z / max(sz, 1e-4)) + 0.5
            else:
                u, w = (v.x / max(sx, 1e-4)) + 0.5, (v.z / max(sz, 1e-4)) + 0.5
            uv_layer[li].uv = (u, w)

    obj = bpy.data.objects.new(name, mesh)
    obj.location = center_xyz
    obj.data.materials.append(mat)
    for p in obj.data.polygons:
        p.use_smooth = False
    bpy.context.collection.objects.link(obj)
    if parent is not None:
        obj.parent = parent
    return obj


def add_roblox_head(
    name: str,
    scale_xyz: tuple[float, float, float],
    center_xyz: tuple[float, float, float],
    skin_mat: bpy.types.Material,
    face_mat: bpy.types.Material | None = None,
    parent: bpy.types.Object | None = None,
) -> bpy.types.Object:
    """Create Roblox R15 Head (vertical cylinder with softly beveled caps) + front (-Y) face decal mapping."""
    sx, sy, sz = scale_xyz
    mesh = bpy.data.meshes.new(name + "_mesh")
    bm = bmesh.new()
    bmesh.ops.create_cone(bm, cap_ends=True, cap_tris=False, segments=28, radius1=0.56, radius2=0.56, depth=1.14)
    cap_edges = [e for e in bm.edges if len(e.link_faces) == 2 and abs(e.verts[0].co.z - e.verts[1].co.z) < 1e-4]
    bmesh.ops.bevel(bm, geom=cap_edges, offset=0.18, segments=4, affect="EDGES", clamp_overlap=True)
    bmesh.ops.scale(bm, vec=(sx, sy, sz), verts=bm.verts)
    bm.normal_update()
    bm.to_mesh(mesh)
    bm.free()

    obj = bpy.data.objects.new(name, mesh)
    obj.location = center_xyz
    obj.data.materials.append(skin_mat)
    if face_mat is not None:
        obj.data.materials.append(face_mat)

    mesh.uv_layers.new(name="UVMap")
    uv_layer = mesh.uv_layers.active.data
    hx_span = 0.92 * sx
    hz_span = 0.92 * sz
    for poly in mesh.polygons:
        poly.use_smooth = True
        # Front-facing polygons (-Y) get the Roblox face texture
        if face_mat is not None and poly.normal.y < -0.55:
            poly.material_index = 1
            for li in poly.loop_indices:
                v = mesh.vertices[mesh.loops[li].vertex_index].co
                u = (v.x / hx_span) + 0.5
                w = (v.z / hz_span) + 0.5
                uv_layer[li].uv = (max(0.0, min(1.0, u)), max(0.0, min(1.0, w)))
        else:
            poly.material_index = 0
            for li in poly.loop_indices:
                uv_layer[li].uv = (0.02, 0.02)

    bpy.context.collection.objects.link(obj)
    if parent is not None:
        obj.parent = parent
    return obj


def add_roblox_bob_hair(
    prefix: str,
    head_center: tuple[float, float, float],
    head_scale: float,
    hair_mat: bpy.types.Material,
    parent: bpy.types.Object,
) -> None:
    hx, hy, hz = head_center
    s = head_scale
    for hname, (sx, sy, sz), (ox, oy, oz), (rx, ry, rz) in BOB_HAIR_PIECES:
        part = add_roblox_block(
            f"{prefix}_{hname}",
            (sx * s, sy * s, sz * s),
            (hx + ox * s, hy + oy * s, hz + oz * s),
            hair_mat,
            bevel=0.03 * s,
            parent=parent,
        )
        part.rotation_euler = (math.radians(rx), math.radians(ry), math.radians(rz))


def add_roblox_skirt(
    name: str,
    waist_z: float,
    skirt_len: float,
    ltorso_w: float,
    torso_d: float,
    skirt_mat: bpy.types.Material,
    parent: bpy.types.Object,
) -> bpy.types.Object:
    mesh = bpy.data.meshes.new(name + "_mesh")
    bm = bmesh.new()

    segs = 16
    top_rx = ltorso_w * 0.58
    top_ry = torso_d * 0.62
    bot_rx = ltorso_w * 0.74
    bot_ry = torso_d * 0.82
    z_top = 0.0
    z_bot = -skirt_len

    top_verts, bot_verts = [], []
    for i in range(segs):
        ang = (2.0 * math.pi * i) / segs
        pleat = 1.0 + (0.035 if i % 2 == 0 else -0.015)
        top_verts.append(bm.verts.new((top_rx * math.cos(ang), top_ry * math.sin(ang), z_top)))
        bot_verts.append(bm.verts.new((bot_rx * pleat * math.cos(ang), bot_ry * pleat * math.sin(ang), z_bot)))

    for i in range(segs):
        ni = (i + 1) % segs
        bm.faces.new((top_verts[i], top_verts[ni], bot_verts[ni], bot_verts[i]))
    bm.faces.new(top_verts)
    bm.faces.new(list(reversed(bot_verts)))
    bm.normal_update()
    bm.to_mesh(mesh)
    bm.free()

    mesh.uv_layers.new(name="UVMap")
    uv_layer = mesh.uv_layers.active.data
    for poly in mesh.polygons:
        for li in poly.loop_indices:
            v = mesh.vertices[mesh.loops[li].vertex_index].co
            ang = math.atan2(v.y, v.x)
            u = (ang + math.pi) / (2.0 * math.pi)
            w = (v.z - z_bot) / max(skirt_len, 1e-4)
            uv_layer[li].uv = (u, max(0.0, min(1.0, w)))

    obj = bpy.data.objects.new(name, mesh)
    obj.location = (0.0, 0.0, waist_z)
    obj.data.materials.append(skirt_mat)
    for p in obj.data.polygons:
        p.use_smooth = False
    bpy.context.collection.objects.link(obj)
    obj.parent = parent
    return obj


def build_balanced_r15(
    prefix: str,
    origin_x: float,
    dims: dict,
    mats: dict[str, bpy.types.Material],
    face_mat: bpy.types.Material | None = None,
    with_bob_hair: bool = False,
    with_skirt: bool = False,
    with_sneaker_soles: bool = False,
) -> bpy.types.Object:
    root = bpy.data.objects.new(f"{prefix}_Root", None)
    root.location = (origin_x, 0.0, 0.0)
    bpy.context.collection.objects.link(root)

    tw, ltw, td = dims["torso_w"], dims["ltorso_w"], dims["torso_d"]
    lth, uth = dims["ltorso_h"], dims["utorso_h"]
    aw, ad, uah, lah, hh = dims["arm_w"], dims["arm_d"], dims["uarm_h"], dims["larm_h"], dims["hand_h"]
    lw, ld, ulh, llh, fh = dims["leg_w"], dims["leg_d"], dims["uleg_h"], dims["lleg_h"], dims["foot_h"]
    hs = dims["head_s"]
    head_h = 1.20 * hs

    z_lleg = fh + llh * 0.5
    z_uleg = fh + llh + ulh * 0.5
    leg_top = fh + llh + ulh
    z_ltorso = leg_top + lth * 0.5
    z_utorso = leg_top + lth + uth * 0.5
    torso_top = leg_top + lth + uth
    z_head = torso_top + head_h * 0.5

    add_roblox_block(f"{prefix}_LowerTorso", (ltw, td, lth), (0.0, 0.0, z_ltorso), mats["lower_torso"], parent=root)
    add_roblox_block(f"{prefix}_UpperTorso", (tw, td, uth), (0.0, 0.0, z_utorso), mats["upper_torso"], parent=root)
    add_roblox_head(f"{prefix}_Head", (hs, hs, hs), (0.0, 0.0, z_head), mats["head"], face_mat=face_mat, parent=root)

    if with_bob_hair:
        add_roblox_bob_hair(prefix, (0.0, 0.0, z_head), hs, mats["hair"], root)

    arm_x = tw * 0.5 + aw * 0.5 + 0.01
    z_uarm = torso_top - uah * 0.5
    z_larm = torso_top - uah - lah * 0.5
    z_hand = torso_top - uah - lah - hh * 0.5
    for side, sign in (("Left", -1.0), ("Right", 1.0)):
        add_roblox_block(f"{prefix}_{side}UpperArm", (aw, ad, uah), (sign * arm_x, 0.0, z_uarm), mats["arm"], parent=root)
        add_roblox_block(f"{prefix}_{side}LowerArm", (aw, ad, lah), (sign * arm_x, 0.0, z_larm), mats["arm"], parent=root)
        add_roblox_block(f"{prefix}_{side}Hand", (aw, ad, hh), (sign * arm_x, 0.0, z_hand), mats["hand"], parent=root)

    leg_x = lw * 0.5 + 0.01
    for side, sign in (("Left", -1.0), ("Right", 1.0)):
        add_roblox_block(f"{prefix}_{side}UpperLeg", (lw, ld, ulh), (sign * leg_x, 0.0, z_uleg), mats["upper_leg"], parent=root)
        add_roblox_block(f"{prefix}_{side}LowerLeg", (lw, ld, llh), (sign * leg_x, 0.0, z_lleg), mats["lower_leg"], parent=root)
        if with_sneaker_soles:
            sole_h = fh * 0.35
            up_h = fh - sole_h
            add_roblox_block(f"{prefix}_{side}FootUpper", (lw, ld * 1.08, up_h), (sign * leg_x, -0.04 * ld, sole_h + up_h * 0.5), mats["foot"], bevel=0.02, parent=root)
            add_roblox_block(f"{prefix}_{side}FootSole", (lw * 1.02, ld * 1.12, sole_h), (sign * leg_x, -0.05 * ld, sole_h * 0.5), mats["sole"], bevel=0.02, parent=root)
        else:
            add_roblox_block(f"{prefix}_{side}Foot", (lw, ld, fh), (sign * leg_x, 0.0, fh * 0.5), mats["foot"], parent=root)

    if with_skirt:
        skirt_top_z = leg_top + lth * 0.92
        skirt_len = lth * 0.92 + ulh + llh * 0.36
        add_roblox_skirt(f"{prefix}_Skirt", skirt_top_z, skirt_len, ltw, td, mats["skirt"], root)

    return root


def setup_studio_lighting_and_cam() -> bpy.types.Object:
    scene = bpy.context.scene
    scene.render.engine = "BLENDER_EEVEE"
    scene.render.resolution_x = 720
    scene.render.resolution_y = 900

    world = bpy.data.worlds.new("StudioWorld")
    scene.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    bg.inputs["Color"].default_value = (0.20, 0.22, 0.26, 1.0)
    bg.inputs["Strength"].default_value = 0.95

    sun = bpy.data.lights.new("SunKey", type="SUN")
    sun.energy = 2.2
    sun_obj = bpy.data.objects.new("SunKey", sun)
    sun_obj.rotation_euler = (math.radians(48), math.radians(12), math.radians(-30))
    bpy.context.collection.objects.link(sun_obj)

    # Front soft fill light so face, eyes, and front shirt/skirt are crystal clear
    front_fill = bpy.data.lights.new("FrontFill", type="AREA")
    front_fill.energy = 140.0
    front_fill.size = 6.0
    ff_obj = bpy.data.objects.new("FrontFill", front_fill)
    ff_obj.location = (0.0, -7.5, 3.6)
    ff_obj.rotation_euler = (math.radians(78), 0.0, 0.0)
    bpy.context.collection.objects.link(ff_obj)

    back_rim = bpy.data.lights.new("BackRim", type="AREA")
    back_rim.energy = 110.0
    back_rim.size = 6.0
    br_obj = bpy.data.objects.new("BackRim", back_rim)
    br_obj.location = (0.0, 7.5, 4.2)
    br_obj.rotation_euler = (math.radians(-70), 0.0, 0.0)
    bpy.context.collection.objects.link(br_obj)

    cam_data = bpy.data.cameras.new("Cam")
    cam_data.lens = 50.0
    cam_obj = bpy.data.objects.new("Cam", cam_data)
    bpy.context.collection.objects.link(cam_obj)
    scene.camera = cam_obj
    return cam_obj


def render_view(cam_obj: bpy.types.Object, target_x: float, yaw_deg: float, out_path: str, dist: float = 9.0, elev: float = 3.0) -> None:
    rad = math.radians(yaw_deg)
    cam_obj.location = (target_x + dist * math.sin(rad), -dist * math.cos(rad), elev)
    direction = Vector((target_x, 0.0, 2.75)) - cam_obj.location
    cam_obj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
    bpy.context.scene.render.filepath = out_path
    bpy.ops.render.render(write_still=True)


def main() -> None:
    cfg_path = Path(sys.argv[sys.argv.index("--") + 1])
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))

    clear_scene()
    cam_obj = setup_studio_lighting_and_cam()

    recon_mats = {
        "upper_torso": make_tex_mat("ShirtMat", cfg["upper_tex_path"], roughness=0.65),
        "lower_torso": make_tex_mat("LowerTorsoShirtMat", cfg["upper_tex_path"], roughness=0.65),
        "arm": make_tex_mat("SleeveMat", cfg["upper_tex_path"], roughness=0.65),
        "hand": make_mat("SkinHand", cfg["skin_rgb"], roughness=0.55),
        "head": make_mat("SkinHead", cfg["skin_rgb"], roughness=0.55),
        "hair": make_mat("HairMat", cfg["hair_rgb"], roughness=0.55),
        "upper_leg": make_mat("SkinUpperLeg", cfg["skin_rgb"], roughness=0.55),
        "lower_leg": make_mat("SkinLowerLeg", cfg["skin_rgb"], roughness=0.55),
        "foot": make_mat("SneakerUpper", cfg["shoe_rgb"], roughness=0.55),
        "sole": make_mat("SneakerSole", [235, 235, 235], roughness=0.50),
        "skirt": make_tex_mat("SkirtMat", cfg["skirt_tex_path"], roughness=0.65),
    }
    face_mat = make_tex_mat("HeadFaceMat", cfg["head_face_path"], roughness=0.50)

    build_balanced_r15(
        prefix="Unresolved001_Roblox",
        origin_x=0.0,
        dims=BALANCED_R15_DIMS,
        mats=recon_mats,
        face_mat=face_mat,
        with_bob_hair=True,
        with_skirt=True,
        with_sneaker_soles=True,
    )

    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.export_scene.gltf(filepath=cfg["glb_path"], export_format="GLB", use_selection=True)

    render_view(cam_obj, 0.0, 0.0, cfg["render_front"])
    render_view(cam_obj, 0.0, -90.0, cfg["render_side"])
    render_view(cam_obj, 0.0, 180.0, cfg["render_back"])
    render_view(cam_obj, 0.0, 142.0, cfg["render_rear_3q"])

    # Classic R15 Reference Dummy at x=15
    ref_dims = {
        "torso_w": 2.0, "ltorso_w": 2.0, "torso_d": 1.0, "ltorso_h": 0.4, "utorso_h": 1.6,
        "arm_w": 1.0, "arm_d": 1.0, "uarm_h": 1.2, "larm_h": 1.0, "hand_h": 0.3,
        "leg_w": 1.0, "leg_d": 1.0, "uleg_h": 1.2, "lleg_h": 1.1, "foot_h": 0.3, "head_s": 1.0,
    }
    dummy_mats = {
        "upper_torso": make_mat("DummyBlue", [13, 105, 172], roughness=0.45),
        "lower_torso": make_mat("DummyBlueLow", [13, 105, 172], roughness=0.45),
        "arm": make_mat("DummyYellowArm", [245, 205, 48], roughness=0.45),
        "hand": make_mat("DummyYellowHand", [245, 205, 48], roughness=0.45),
        "head": make_mat("DummyYellowHead", [245, 205, 48], roughness=0.45),
        "upper_leg": make_mat("DummyGreenLegU", [164, 189, 71], roughness=0.45),
        "lower_leg": make_mat("DummyGreenLegL", [164, 189, 71], roughness=0.45),
        "foot": make_mat("DummyGreenFoot", [164, 189, 71], roughness=0.45),
    }
    build_balanced_r15("RobloxR15_Reference", 15.0, ref_dims, dummy_mats)
    render_view(cam_obj, 15.0, 0.0, cfg["ref_roblox_front"])
    render_view(cam_obj, 15.0, -90.0, cfg["ref_roblox_side"])

    print("ROBLOX_CHAR_V2_DONE")


if __name__ == "__main__":
    main()
