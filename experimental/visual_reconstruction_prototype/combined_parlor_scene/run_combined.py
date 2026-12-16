"""Combine gojo_casual_r15 + victorian_parlor into .rbxmx and render in Blender."""

import json
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path

out = Path(r"c:\Users\Ankit\Desktop\Video2Roblox\experimental\visual_reconstruction_prototype\combined_parlor_scene")
out.mkdir(parents=True, exist_ok=True)
env_rbxmx = Path(r"c:\Users\Ankit\Desktop\Video2Roblox\projects\victorian_parlor_env\victorian_parlor.rbxmx")
char_rbxmx = Path(r"c:\Users\Ankit\Desktop\Video2Roblox\experimental\visual_reconstruction_prototype\anime_character_proto\gojo_casual_r15.rbxmx")

et = ET.parse(env_rbxmx)
ct = ET.parse(char_rbxmx)
cm = ct.getroot().find("Item[@class='Model']")
if cm is not None:
    et.getroot().append(cm)
ET.indent(et, space="  ")
et.write(out / "gojo_in_victorian_parlor.rbxmx", encoding="utf-8", xml_declaration=True)

cfg = {
    "env_glb": r"c:\Users\Ankit\Desktop\Video2Roblox\projects\victorian_parlor_env\victorian_parlor.glb",
    "char_glb": r"c:\Users\Ankit\Desktop\Video2Roblox\experimental\visual_reconstruction_prototype\anime_character_proto\gojo_casual_r15.glb",
    "render_main": str(out / "combined_scene_perspective.png"),
    "render_closeup": str(out / "combined_scene_closeup.png"),
}
cfg_p = out / "_cfg.json"
cfg_p.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
subprocess.run(
    [r"C:\Program Files\Blender Foundation\Blender 5.3\blender.exe", "--background", "--python", str(out / "render_combined_scene.py"), "--", str(cfg_p)],
    check=True,
)
print("COMBINED_DONE")
