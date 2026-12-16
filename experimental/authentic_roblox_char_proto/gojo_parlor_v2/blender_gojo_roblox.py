"""Blender 5.3.0 script: Authentic Roblox R15 Blocky Gojo + placement in Victorian Parlor."""

import json
import math
import sys
from pathlib import Path

import bpy
from mathutils import Vector

# Reuse authentic Roblox R15 primitives from blender_roblox_char.py
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from blender_roblox_char import (
    add_roblox_block,
    add_roblox_head,
    build_r15_avatar,
    clear_scene,
    make_mat,
    render_view,
    setup_studio_lighting_and_cam,
)


def add_gojo_roblox_hair_and_glasses(
    head_center: tuple[float, float, float],
    head_scale: float,
    hair_mat: bpy.types.Material,
    frame_mat: bpy.types.Material,
    lens_mat: bpy.types.Material,
    mouth_mat: bpy.types.Material,
    parent: bpy.types.Object,
) -> None:
    """Create stylized Roblox UGC spiky white hair + round dark sunglasses on Roblox Head."""
    hx, hy, hz = head_center
    s = head_scale

    # Crown base
    add_roblox_block("Gojo_HairCrown", (1.26 * s, 1.26 * s, 0.42 * s), (hx, hy + 0.04 * s, hz + 0.44 * s), hair_mat, bevel=0.04 * s, parent=parent)
    # Back hair block
    add_roblox_block("Gojo_HairBack", (1.26 * s, 0.36 * s, 0.92 * s), (hx, hy + 0.48 * s, hz + 0.08 * s), hair_mat, bevel=0.04 * s, parent=parent)

    # Roblox-style spiky top & front tufts (crisp angled rectangular spikes, not blobs)
    spike_specs = [
        # (name, size, pos_offset, rot_deg)
        ("SpikeTopC", (0.34, 0.34, 0.56), (0.0, 0.02, 0.72), (10, 0, 12)),
        ("SpikeTopL", (0.32, 0.32, 0.52), (-0.36, 0.06, 0.68), (8, -24, 5)),
        ("SpikeTopR", (0.32, 0.32, 0.52), (0.36, 0.06, 0.68), (8, 24, -5)),
        ("SpikeBackL", (0.30, 0.34, 0.48), (-0.42, 0.42, 0.56), (28, -20, 0)),
        ("SpikeBackR", (0.30, 0.34, 0.48), (0.42, 0.42, 0.56), (28, 20, 0)),
        # Front bangs (-Y is front)
        ("BangC", (0.24, 0.20, 0.44), (0.0, -0.54, 0.34), (-22, 4, 0)),
        ("BangL1", (0.24, 0.22, 0.46), (-0.28, -0.52, 0.34), (-20, -14, 0)),
        ("BangR1", (0.24, 0.22, 0.46), (0.28, -0.52, 0.34), (-20, 14, 0)),
        ("BangL2", (0.22, 0.28, 0.48), (-0.54, -0.26, 0.28), (-10, -22, 0)),
        ("BangR2", (0.22, 0.28, 0.48), (0.54, -0.26, 0.28), (-10, 22, 0)),
    ]
    for sname, (sx, sy, sz), (ox, oy, oz), (rx, ry, rz) in spike_specs:
        sp = add_roblox_block(
            f"Gojo_{sname}",
            (sx * s, sy * s, sz * s),
            (hx + ox * s, hy + oy * s, hz + oz * s),
            hair_mat,
            bevel=0.02 * s,
            parent=parent,
        )
        sp.rotation_euler = (math.radians(rx), math.radians(ry), math.radians(rz))

    # Round dark sunglasses (-Y front of Roblox Head)
    for side, sign in (("L", -1.0), ("R", 1.0)):
        # Frame rim (slightly larger oct/block)
        add_roblox_block(
            f"Gojo_GlassRim_{side}",
            (0.32 * s, 0.08 * s, 0.24 * s),
            (hx + sign * 0.22 * s, hy - 0.56 * s, hz + 0.04 * s),
            frame_mat,
            bevel=0.04 * s,
            parent=parent,
        )
        # Dark lens
        add_roblox_block(
            f"Gojo_GlassLens_{side}",
            (0.26 * s, 0.09 * s, 0.18 * s),
            (hx + sign * 0.22 * s, hy - 0.57 * s, hz + 0.04 * s),
            lens_mat,
            bevel=0.03 * s,
            parent=parent,
        )
    # Nose bridge & temple arms
    add_roblox_block("Gojo_GlassBridge", (0.14 * s, 0.06 * s, 0.05 * s), (hx, hy - 0.57 * s, hz + 0.06 * s), frame_mat, bevel=0.01, parent=parent)
    for side, sign in (("L", -1.0), ("R", 1.0)):
        add_roblox_block(
            f"Gojo_GlassTemple_{side}",
            (0.04 * s, 0.46 * s, 0.04 * s),
            (hx + sign * 0.42 * s, hy - 0.34 * s, hz + 0.05 * s),
            frame_mat,
            bevel=0.005,
            parent=parent,
        )

    # Clean Roblox-style subtle smirk
    smirk = add_roblox_block("Gojo_Mouth", (0.20 * s, 0.04 * s, 0.04 * s), (hx, hy - 0.56 * s, hz - 0.20 * s), mouth_mat, bevel=0.005, parent=parent)
    smirk.rotation_euler = (0.0, math.radians(-6), 0.0)


def build_gojo_roblox(origin_x: float = 0.0, scale: float = 1.0) -> bpy.types.Object:
    mats = {
        "upper_torso": make_mat("GojoShirt", [240, 242, 247], roughness=0.60),
        "lower_torso": make_mat("GojoShirtLow", [240, 242, 247], roughness=0.60),
        "arm": make_mat("GojoSleeve", [240, 242, 247], roughness=0.60),
        "hand": make_mat("GojoSkinH", [236, 200, 178], roughness=0.50),
        "head": make_mat("GojoSkinHead", [236, 200, 178], roughness=0.50),
        "upper_leg": make_mat("GojoPantsU", [24, 24, 28], roughness=0.65),
        "lower_leg": make_mat("GojoPantsL", [24, 24, 28], roughness=0.65),
        "foot": make_mat("GojoShoeUpper", [118, 118, 124], roughness=0.55),
        "sole": make_mat("GojoShoeSole", [238, 238, 240], roughness=0.45),
    }
    hair_mat = make_mat("GojoHair", [244, 246, 252], roughness=0.45)
    frame_mat = make_mat("GojoGlassFrame", [190, 195, 205], roughness=0.25)
    lens_mat = make_mat("GojoGlassLens", [18, 22, 34], roughness=0.15)
    mouth_mat = make_mat("GojoMouthMat", [45, 35, 35], roughness=0.5)

    root = build_r15_avatar(
        prefix="GojoRoblox",
        origin_x=origin_x,
        w_scale=0.92,
        d_scale=0.88,
        h_scale=1.02,
        head_scale=0.98,
        mats=mats,
        with_hair=False,
        with_skirt=False,
        with_sneaker_soles=True,
    )
    # Head center Z at h_scale=1.02, head_scale=0.98
    leg_top = (0.30 + 1.10 + 1.20) * 1.02
    torso_top = leg_top + (0.40 + 1.60) * 1.02
    z_head = torso_top + 0.60 * 0.98
    add_gojo_roblox_hair_and_glasses((0.0, 0.0, z_head), 0.98, hair_mat, frame_mat, lens_mat, mouth_mat, root)

    if scale != 1.0:
        root.scale = (scale, scale, scale)
    return root


def main() -> None:
    cfg_path = Path(sys.argv[sys.argv.index("--") + 1])
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))

    # --- PART 1: Isolated studio renders + GLB export ---
    clear_scene()
    cam_obj = setup_studio_lighting_and_cam()
    build_gojo_roblox(origin_x=0.0, scale=1.0)

    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.export_scene.gltf(filepath=cfg["glb_path"], export_format="GLB", use_selection=True)

    render_view(cam_obj, 0.0, 0.0, cfg["render_front"], dist=9.6, elev=3.1)
    render_view(cam_obj, 0.0, -90.0, cfg["render_side"], dist=9.6, elev=3.1)
    render_view(cam_obj, 0.0, 180.0, cfg["render_back"], dist=9.6, elev=3.1)

    # --- PART 2: Combined Victorian Parlor scene ---
    clear_scene()
    bpy.ops.import_scene.gltf(filepath=cfg["parlor_glb"])
    # Place Gojo scaled to ~1.72m tall (1 stud = ~0.30m -> scale 0.30) on the Persian rug
    gojo = build_gojo_roblox(origin_x=0.0, scale=0.31)
    gojo.location = (-1.6, -2.0, 0.05)
    gojo.rotation_euler = (0.0, 0.0, math.radians(-18.0))

    scene = bpy.context.scene
    scene.render.engine = "BLENDER_EEVEE"
    scene.render.resolution_x = 1280
    scene.render.resolution_y = 720

    # Warm parlor lighting
    world = bpy.data.worlds.new("ParlorWorld")
    scene.world = world
    world.use_nodes = True
    world.node_tree.nodes.get("Background").inputs["Color"].default_value = (0.11, 0.085, 0.065, 1.0)
    world.node_tree.nodes.get("Background").inputs["Strength"].default_value = 1.05

    key_data = bpy.data.lights.new("ParlorWarmKey", type="POINT")
    key_data.energy = 420.0
    key_data.color = (1.0, 0.88, 0.72)
    key_obj = bpy.data.objects.new("ParlorWarmKey", key_data)
    key_obj.location = (-1.8, -3.5, 2.8)
    bpy.context.collection.objects.link(key_obj)

    fill_data = bpy.data.lights.new("ParlorFill", type="AREA")
    fill_data.energy = 240.0
    fill_data.size = 6.0
    fill_data.color = (0.98, 0.92, 0.86)
    fill_obj = bpy.data.objects.new("ParlorFill", fill_data)
    fill_obj.location = (1.5, -5.2, 2.8)
    fill_obj.rotation_euler = (math.radians(55), 0.0, math.radians(20))
    bpy.context.collection.objects.link(fill_obj)

    cam_data = bpy.data.cameras.new("ParlorCam")
    cam_data.lens = 26.0
    cam_obj = bpy.data.objects.new("ParlorCam", cam_data)
    bpy.context.collection.objects.link(cam_obj)
    scene.camera = cam_obj

    # Perspective view
    cam_obj.location = (-3.8, -6.2, 1.95)
    cam_obj.rotation_euler = (Vector((-0.4, -0.5, 1.1)) - cam_obj.location).to_track_quat("-Z", "Y").to_euler()
    scene.render.filepath = cfg["parlor_perspective"]
    bpy.ops.render.render(write_still=True)

    # Full-body framed close-up inside parlor
    cam_data.lens = 26.0
    cam_obj.location = (-2.6, -5.2, 1.45)
    cam_obj.rotation_euler = (Vector((-1.45, -1.9, 0.95)) - cam_obj.location).to_track_quat("-Z", "Y").to_euler()
    scene.render.filepath = cfg["parlor_closeup"]
    bpy.ops.render.render(write_still=True)

    print("GOJO_ROBLOX_PARLOR_DONE")


if __name__ == "__main__":
    main()
