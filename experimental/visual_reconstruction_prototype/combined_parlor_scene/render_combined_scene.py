"""Blender 5.3.0 script: combines victorian_parlor.glb and gojo_casual_r15.glb and renders."""

import json
import math
import sys
from pathlib import Path

import bpy
from mathutils import Vector

argv = sys.argv
cfg = json.loads(Path(argv[argv.index("--") + 1]).read_text(encoding="utf-8"))

bpy.ops.wm.read_factory_settings(use_empty=True)

# 1. Import Victorian Parlor environment
bpy.ops.import_scene.gltf(filepath=cfg["env_glb"])
existing_objs = set(bpy.data.objects)

# 2. Import Anime R15 character & place him standing on the Persian rug
bpy.ops.import_scene.gltf(filepath=cfg["char_glb"])
char_roots = [o for o in bpy.data.objects if o not in existing_objs and o.parent is None]
for root in char_roots:
    root.location = Vector((-1.8, -2.2, 0.05))
    root.scale = Vector((1.85, 1.85, 1.85))
    root.rotation_euler = (0.0, 0.0, math.radians(-28.0))

# Warm Parlor EEVEE Lighting
scene = bpy.context.scene
scene.render.engine = "BLENDER_EEVEE"
lights = [
    (0, 0, 10.5, 900.0, (1.0, 0.86, 0.68)),
    (-2.6, 12.2, 8.1, 280.0, (1.0, 0.78, 0.45)),
    (2.6, 12.2, 8.1, 280.0, (1.0, 0.78, 0.45)),
    (0, 11.5, 1.8, 320.0, (1.0, 0.48, 0.18)),
    (12.2, -2.4, 7.4, 260.0, (1.0, 0.78, 0.45)),
    (12.2, 6.4, 7.4, 260.0, (1.0, 0.78, 0.45)),
    (-10.5, 1.0, 6.5, 380.0, (0.82, 0.90, 1.0)),
    (-3.5, -7.5, 6.5, 480.0, (1.0, 0.92, 0.82)),
]
for lx, ly, lz, eng, col in lights:
    ld = bpy.data.lights.new("ParlorLight", type="POINT")
    ld.energy = eng
    ld.color = col
    ld.shadow_soft_size = 0.8
    lo = bpy.data.objects.new("ParlorLight", ld)
    lo.location = (lx, ly, lz)
    bpy.context.collection.objects.link(lo)

scene.render.resolution_x = 1024
scene.render.resolution_y = 576
if scene.world is None:
    scene.world = bpy.data.worlds.new("World")
scene.world.use_nodes = False
scene.world.color = (0.08, 0.06, 0.05)

cam_data = bpy.data.cameras.new("SceneCam")
cam_data.lens = 22.0
cam_obj = bpy.data.objects.new("SceneCam", cam_data)
bpy.context.collection.objects.link(cam_obj)
scene.camera = cam_obj

# Main perspective render (character standing inside Victorian parlor)
loc = Vector((-8.4, -12.4, 5.2))
tgt = Vector((1.0, 4.0, 3.4))
cam_obj.location = loc
cam_obj.rotation_euler = (tgt - loc).to_track_quat("-Z", "Y").to_euler()
scene.render.filepath = cfg["render_main"]
bpy.ops.render.render(write_still=True)

# Closer shot of character in parlor
cam_data.lens = 35.0
loc2 = Vector((-5.2, -8.2, 4.2))
tgt2 = Vector((-1.4, -1.5, 2.8))
cam_obj.location = loc2
cam_obj.rotation_euler = (tgt2 - loc2).to_track_quat("-Z", "Y").to_euler()
scene.render.filepath = cfg["render_closeup"]
bpy.ops.render.render(write_still=True)
