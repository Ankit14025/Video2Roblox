"""Blender 5.3.0 script: Authentic Roblox R15 Blocky Character Prototype + Reference R15 Dummy."""

import json
import math
import sys
from pathlib import Path

import bmesh
import bpy
from mathutils import Vector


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
    links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
    return mat


def add_roblox_block(
    name: str,
    size_xyz: tuple[float, float, float],
    center_xyz: tuple[float, float, float],
    mat: bpy.types.Material,
    bevel: float = 0.035,
    parent: bpy.types.Object | None = None,
) -> bpy.types.Object:
    """Create a crisp Roblox R15 blocky part with subtle edge bevel (no capsule/sphere rounding)."""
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

    # Box-project UVs so textures map cleanly onto all 6 faces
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
    mat: bpy.types.Material,
    parent: bpy.types.Object | None = None,
) -> bpy.types.Object:
    """Create the iconic Roblox R15 Head (vertical cylinder with softly beveled top/bottom caps)."""
    sx, sy, sz = scale_xyz
    mesh = bpy.data.meshes.new(name + "_mesh")
    bm = bmesh.new()
    # Classic Roblox head: cylinder radius ~0.58, height ~1.16, beveled top & bottom rims
    bmesh.ops.create_cone(
        bm,
        cap_ends=True,
        cap_tris=False,
        segments=24,
        radius1=0.56,
        radius2=0.56,
        depth=1.14,
    )
    cap_edges = [e for e in bm.edges if len(e.link_faces) == 2 and abs(e.verts[0].co.z - e.verts[1].co.z) < 1e-4]
    bmesh.ops.bevel(bm, geom=cap_edges, offset=0.18, segments=4, affect="EDGES", clamp_overlap=True)
    bmesh.ops.scale(bm, vec=(sx, sy, sz), verts=bm.verts)
    bm.to_mesh(mesh)
    bm.free()

    obj = bpy.data.objects.new(name, mesh)
    obj.location = center_xyz
    obj.data.materials.append(mat)
    for p in obj.data.polygons:
        p.use_smooth = True
    bpy.context.collection.objects.link(obj)
    if parent is not None:
        obj.parent = parent
    return obj


def add_roblox_hair(
    prefix: str,
    head_center: tuple[float, float, float],
    head_scale: float,
    hair_mat: bpy.types.Material,
    parent: bpy.types.Object,
) -> None:
    """Create stylized Roblox UGC-style shoulder-length layered hair (crisp faceted blocks, not spheres)."""
    hx, hy, hz = head_center
    s = head_scale

    # 1. Crown cap (covers top and upper back of Roblox head)
    add_roblox_block(
        f"{prefix}_HairCrown",
        (1.24 * s, 1.24 * s, 0.44 * s),
        (hx, hy + 0.04 * s, hz + 0.44 * s),
        hair_mat,
        bevel=0.07 * s,
        parent=parent,
    )
    # 2. Front-top side bangs (-Y is front, facing camera at yaw=0)
    for side, sign in (("L", -1.0), ("R", 1.0)):
        bang = add_roblox_block(
            f"{prefix}_HairBang_{side}",
            (0.58 * s, 0.26 * s, 0.30 * s),
            (hx + sign * 0.32 * s, hy - 0.50 * s, hz + 0.34 * s),
            hair_mat,
            bevel=0.04 * s,
            parent=parent,
        )
        bang.rotation_euler = (-0.12, sign * 0.14, 0.0)

    # 3. Back layered hair curtain extending down to upper shoulders (+Y is back)
    back_main = add_roblox_block(
        f"{prefix}_HairBack",
        (1.30 * s, 0.42 * s, 1.38 * s),
        (hx, hy + 0.48 * s, hz - 0.14 * s),
        hair_mat,
        bevel=0.06 * s,
        parent=parent,
    )
    back_main.rotation_euler = (0.08, 0.0, 0.0)

    # 4. Left & right side locks framing the head down to shoulder top
    for side, sign in (("L", -1.0), ("R", 1.0)):
        lock = add_roblox_block(
            f"{prefix}_HairSide_{side}",
            (0.28 * s, 0.78 * s, 1.26 * s),
            (hx + sign * 0.58 * s, hy + 0.08 * s, hz - 0.10 * s),
            hair_mat,
            bevel=0.05 * s,
            parent=parent,
        )
        lock.rotation_euler = (0.0, -sign * 0.06, 0.0)


def add_roblox_skirt(
    name: str,
    waist_z: float,
    skirt_len: float,
    w_scale: float,
    d_scale: float,
    skirt_mat: bpy.types.Material,
    parent: bpy.types.Object,
) -> bpy.types.Object:
    """Create a crisp Roblox-style flared A-line / pleated skirt mesh with clean wrap UVs."""
    mesh = bpy.data.meshes.new(name + "_mesh")
    bm = bmesh.new()

    segs = 16
    top_rx = 1.08 * w_scale
    top_ry = 0.56 * d_scale
    bot_rx = 1.38 * w_scale
    bot_ry = 0.82 * d_scale
    z_top = 0.0
    z_bot = -skirt_len

    top_verts = []
    bot_verts = []
    for i in range(segs):
        ang = (2.0 * math.pi * i) / segs
        # Subtle faceted pleat ripple for authentic Roblox skirt geometry
        pleat = 1.0 + (0.04 if i % 2 == 0 else -0.02)
        tx = top_rx * math.cos(ang)
        ty = top_ry * math.sin(ang)
        bx = bot_rx * pleat * math.cos(ang)
        by = bot_ry * pleat * math.sin(ang)
        top_verts.append(bm.verts.new((tx, ty, z_top)))
        bot_verts.append(bm.verts.new((bx, by, z_bot)))

    for i in range(segs):
        ni = (i + 1) % segs
        bm.faces.new((top_verts[i], top_verts[ni], bot_verts[ni], bot_verts[i]))

    # Cap top & bottom thickness rim
    bm.faces.new(top_verts)
    bm.faces.new(list(reversed(bot_verts)))
    bm.normal_update()
    bm.to_mesh(mesh)
    bm.free()

    # Cylindrical wrap UVs: V=1 at top (waistband), V=0 at bottom hem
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


def build_r15_avatar(
    prefix: str,
    origin_x: float,
    w_scale: float,
    d_scale: float,
    h_scale: float,
    head_scale: float,
    mats: dict[str, bpy.types.Material],
    with_hair: bool = False,
    with_skirt: bool = False,
    with_sneaker_soles: bool = False,
) -> bpy.types.Object:
    """Assemble an authentic Roblox R15 Blocky avatar at origin_x, feet at Z=0."""
    root = bpy.data.objects.new(f"{prefix}_Root", None)
    root.location = (origin_x, 0.0, 0.0)
    bpy.context.collection.objects.link(root)

    # Vertical stack from Z=0 upward (in studs)
    foot_h = 0.30 * h_scale
    lleg_h = 1.10 * h_scale
    uleg_h = 1.20 * h_scale
    ltorso_h = 0.40 * h_scale
    utorso_h = 1.60 * h_scale
    head_h = 1.20 * head_scale

    z_foot = foot_h * 0.5
    z_lleg = foot_h + lleg_h * 0.5
    z_uleg = foot_h + lleg_h + uleg_h * 0.5
    leg_top = foot_h + lleg_h + uleg_h
    z_ltorso = leg_top + ltorso_h * 0.5
    z_utorso = leg_top + ltorso_h + utorso_h * 0.5
    torso_top = leg_top + ltorso_h + utorso_h
    z_head = torso_top + head_h * 0.5

    # Torso
    add_roblox_block(
        f"{prefix}_LowerTorso",
        (2.0 * w_scale, 1.0 * d_scale, ltorso_h),
        (0.0, 0.0, z_ltorso),
        mats["lower_torso"],
        parent=root,
    )
    add_roblox_block(
        f"{prefix}_UpperTorso",
        (2.0 * w_scale, 1.0 * d_scale, utorso_h),
        (0.0, 0.0, z_utorso),
        mats["upper_torso"],
        parent=root,
    )

    # Head
    add_roblox_head(
        f"{prefix}_Head",
        (head_scale, head_scale, head_scale),
        (0.0, 0.0, z_head),
        mats["head"],
        parent=root,
    )
    if with_hair:
        add_roblox_hair(prefix, (0.0, 0.0, z_head), head_scale, mats["hair"], root)

    # Arms (flush against UpperTorso sides, blocky R15 columns)
    arm_w = 1.0 * w_scale
    arm_d = 1.0 * d_scale
    uarm_h = 1.20 * h_scale
    larm_h = 1.00 * h_scale
    hand_h = 0.30 * h_scale

    z_uarm = torso_top - uarm_h * 0.5
    z_larm = torso_top - uarm_h - larm_h * 0.5
    z_hand = torso_top - uarm_h - larm_h - hand_h * 0.5
    arm_x = 1.0 * w_scale + arm_w * 0.5

    for side, sign in (("Left", -1.0), ("Right", 1.0)):
        add_roblox_block(f"{prefix}_{side}UpperArm", (arm_w, arm_d, uarm_h), (sign * arm_x, 0.0, z_uarm), mats["arm"], parent=root)
        add_roblox_block(f"{prefix}_{side}LowerArm", (arm_w, arm_d, larm_h), (sign * arm_x, 0.0, z_larm), mats["arm"], parent=root)
        add_roblox_block(f"{prefix}_{side}Hand", (arm_w, arm_d, hand_h), (sign * arm_x, 0.0, z_hand), mats["hand"], parent=root)

    # Legs (blocky R15 columns)
    leg_w = 1.0 * w_scale
    leg_d = 1.0 * d_scale
    leg_x = 0.5 * w_scale

    for side, sign in (("Left", -1.0), ("Right", 1.0)):
        add_roblox_block(f"{prefix}_{side}UpperLeg", (leg_w, leg_d, uleg_h), (sign * leg_x, 0.0, z_uleg), mats["upper_leg"], parent=root)
        add_roblox_block(f"{prefix}_{side}LowerLeg", (leg_w, leg_d, lleg_h), (sign * leg_x, 0.0, z_lleg), mats["lower_leg"], parent=root)
        if with_sneaker_soles:
            # Upper sneaker + crisp white Roblox sole
            sole_h = foot_h * 0.35
            upper_foot_h = foot_h - sole_h
            add_roblox_block(
                f"{prefix}_{side}FootUpper",
                (leg_w, leg_d * 1.08, upper_foot_h),
                (sign * leg_x, -0.04 * leg_d, sole_h + upper_foot_h * 0.5),
                mats["foot"],
                bevel=0.025,
                parent=root,
            )
            add_roblox_block(
                f"{prefix}_{side}FootSole",
                (leg_w * 1.02, leg_d * 1.12, sole_h),
                (sign * leg_x, -0.05 * leg_d, sole_h * 0.5),
                mats["sole"],
                bevel=0.02,
                parent=root,
            )
        else:
            add_roblox_block(f"{prefix}_{side}Foot", (leg_w, leg_d, foot_h), (sign * leg_x, 0.0, z_foot), mats["foot"], parent=root)

    if with_skirt:
        # Skirt starts at waist (top of LowerTorso) and covers down to upper knee (~1.85 studs)
        skirt_top_z = leg_top + ltorso_h * 0.92
        skirt_len = ltorso_h * 0.92 + uleg_h + lleg_h * 0.38
        add_roblox_skirt(
            f"{prefix}_Skirt",
            waist_z=skirt_top_z,
            skirt_len=skirt_len,
            w_scale=w_scale,
            d_scale=d_scale,
            skirt_mat=mats["skirt"],
            parent=root,
        )

    return root


def setup_studio_lighting_and_cam() -> bpy.types.Object:
    scene = bpy.context.scene
    scene.render.engine = "BLENDER_EEVEE"
    scene.render.resolution_x = 720
    scene.render.resolution_y = 900
    scene.render.film_transparent = False

    world = bpy.data.worlds.new("StudioWorld")
    scene.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    bg.inputs["Color"].default_value = (0.14, 0.16, 0.20, 1.0)
    bg.inputs["Strength"].default_value = 0.85

    # Key sun + fill area light (Roblox Studio daylight feel)
    sun_data = bpy.data.lights.new("SunKey", type="SUN")
    sun_data.energy = 2.6
    sun_obj = bpy.data.objects.new("SunKey", sun_data)
    sun_obj.rotation_euler = (math.radians(52), math.radians(15), math.radians(-35))
    bpy.context.collection.objects.link(sun_obj)

    fill_data = bpy.data.lights.new("FillLight", type="AREA")
    fill_data.energy = 90.0
    fill_data.size = 6.0
    fill_obj = bpy.data.objects.new("FillLight", fill_data)
    fill_obj.location = (-4.0, -5.0, 5.5)
    fill_obj.rotation_euler = (math.radians(55), 0.0, math.radians(-38))
    bpy.context.collection.objects.link(fill_obj)

    rim_data = bpy.data.lights.new("RimLight", type="AREA")
    rim_data.energy = 70.0
    rim_data.size = 5.0
    rim_obj = bpy.data.objects.new("RimLight", rim_data)
    rim_obj.location = (0.0, 5.5, 5.0)
    rim_obj.rotation_euler = (math.radians(-60), 0.0, 0.0)
    bpy.context.collection.objects.link(rim_obj)

    cam_data = bpy.data.cameras.new("Cam")
    cam_data.lens = 50.0
    cam_obj = bpy.data.objects.new("Cam", cam_data)
    bpy.context.collection.objects.link(cam_obj)
    scene.camera = cam_obj
    return cam_obj


def render_view(cam_obj: bpy.types.Object, target_x: float, yaw_deg: float, out_path: str, dist: float = 9.2, elev: float = 3.1) -> None:
    rad = math.radians(yaw_deg)
    # yaw=0 -> looking from -Y toward +Y (front view)
    cx = target_x + dist * math.sin(rad)
    cy = -dist * math.cos(rad)
    cam_obj.location = (cx, cy, elev)
    direction = Vector((target_x, 0.0, 2.75)) - cam_obj.location
    cam_obj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
    bpy.context.scene.render.filepath = out_path
    bpy.ops.render.render(write_still=True)


def main() -> None:
    cfg_path = Path(sys.argv[sys.argv.index("--") + 1])
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))

    clear_scene()
    cam_obj = setup_studio_lighting_and_cam()

    # 1. Reconstructed Authentic Roblox R15 Character (at x = 0)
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
        "sole": make_mat("SneakerSole", [232, 232, 232], roughness=0.50),
        "skirt": make_tex_mat("SkirtMat", cfg["skirt_tex_path"], roughness=0.65),
    }

    build_r15_avatar(
        prefix="Unresolved001_Roblox",
        origin_x=0.0,
        w_scale=0.86,
        d_scale=0.82,
        h_scale=0.99,
        head_scale=0.96,
        mats=recon_mats,
        with_hair=True,
        with_skirt=True,
        with_sneaker_soles=True,
    )

    # Export GLB of reconstructed character only
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.export_scene.gltf(filepath=cfg["glb_path"], export_format="GLB", use_selection=True)

    # Render Reconstructed Character: Front (0), Side (-90), Back (180), Rear-3/4 (142)
    render_view(cam_obj, 0.0, 0.0, cfg["render_front"])
    render_view(cam_obj, 0.0, -90.0, cfg["render_side"])
    render_view(cam_obj, 0.0, 180.0, cfg["render_back"])
    render_view(cam_obj, 0.0, 142.0, cfg["render_rear_3q"])

    # 2. Classic Roblox R15 Reference Avatar (at x = 15 so isolated from main char)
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
    build_r15_avatar(
        prefix="RobloxR15_Reference",
        origin_x=15.0,
        w_scale=1.0,
        d_scale=1.0,
        h_scale=1.0,
        head_scale=1.0,
        mats=dummy_mats,
        with_hair=False,
        with_skirt=False,
        with_sneaker_soles=False,
    )
    render_view(cam_obj, 15.0, 0.0, cfg["ref_roblox_front"])
    render_view(cam_obj, 15.0, -90.0, cfg["ref_roblox_side"])

    print("ROBLOX_CHAR_PROTO_DONE")


if __name__ == "__main__":
    main()
