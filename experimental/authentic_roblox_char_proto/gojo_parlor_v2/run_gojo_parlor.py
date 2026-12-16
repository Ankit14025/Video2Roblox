"""Runner for Authentic Roblox R15 Gojo + Victorian Parlor combined scene."""

import json
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from build_rbxmx import _add_part, _add_weld, _cframe, _prop, _vec3, R15_JOINTS


def build_gojo_rbxmx(out_path: Path) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ws, ds, hs, head_s = 0.92, 0.88, 1.02, 0.98
    shirt = [240, 242, 247]
    skin = [236, 200, 178]
    pants = [24, 24, 28]
    shoe = [118, 118, 124]
    hair = [244, 246, 252]
    lens = [18, 22, 34]

    root = ET.Element("roblox", {"version": "4"})
    ET.SubElement(root, "External").text = "null"
    ET.SubElement(root, "External").text = "nil"
    model = ET.SubElement(root, "Item", {"class": "Model", "referent": "RBX_GOJO_MODEL"})
    mprops = ET.SubElement(model, "Properties")
    _prop(mprops, "string", "Name", "GojoRobloxR15")
    ET.SubElement(mprops, "Ref", {"name": "PrimaryPart"}).text = "RBX_HumanoidRootPart"

    foot_h, lleg_h, uleg_h = 0.30 * hs, 1.10 * hs, 1.20 * hs
    ltorso_h, utorso_h, head_h = 0.40 * hs, 1.60 * hs, 1.20 * head_s
    y_foot = foot_h * 0.5
    y_lleg = foot_h + lleg_h * 0.5
    y_uleg = foot_h + lleg_h + uleg_h * 0.5
    leg_top = foot_h + lleg_h + uleg_h
    y_ltorso = leg_top + ltorso_h * 0.5
    y_utorso = leg_top + ltorso_h + utorso_h * 0.5
    torso_top = leg_top + ltorso_h + utorso_h
    y_head = torso_top + head_h * 0.5
    arm_x = 1.5 * ws

    specs = {
        "HumanoidRootPart": ((2.0 * ws, 2.0 * hs, 1.0 * ds), (0.0, y_ltorso + 0.8 * hs, 0.0), [163, 162, 165], 1.0),
        "LowerTorso": ((2.0 * ws, ltorso_h, 1.0 * ds), (0.0, y_ltorso, 0.0), shirt, 0.0),
        "UpperTorso": ((2.0 * ws, utorso_h, 1.0 * ds), (0.0, y_utorso, 0.0), shirt, 0.0),
        "Head": ((1.2 * head_s, head_h, 1.2 * head_s), (0.0, y_head, 0.0), skin, 0.0),
        "LeftUpperArm": ((1.0 * ws, 1.2 * hs, 1.0 * ds), (-arm_x, torso_top - 0.6 * hs, 0.0), shirt, 0.0),
        "LeftLowerArm": ((1.0 * ws, 1.0 * hs, 1.0 * ds), (-arm_x, torso_top - 1.7 * hs, 0.0), shirt, 0.0),
        "LeftHand": ((1.0 * ws, 0.3 * hs, 1.0 * ds), (-arm_x, torso_top - 2.35 * hs, 0.0), skin, 0.0),
        "RightUpperArm": ((1.0 * ws, 1.2 * hs, 1.0 * ds), (arm_x, torso_top - 0.6 * hs, 0.0), shirt, 0.0),
        "RightLowerArm": ((1.0 * ws, 1.0 * hs, 1.0 * ds), (arm_x, torso_top - 1.7 * hs, 0.0), shirt, 0.0),
        "RightHand": ((1.0 * ws, 0.3 * hs, 1.0 * ds), (arm_x, torso_top - 2.35 * hs, 0.0), skin, 0.0),
        "LeftUpperLeg": ((1.0 * ws, uleg_h, 1.0 * ds), (-0.5 * ws, y_uleg, 0.0), pants, 0.0),
        "LeftLowerLeg": ((1.0 * ws, lleg_h, 1.0 * ds), (-0.5 * ws, y_lleg, 0.0), pants, 0.0),
        "LeftFoot": ((1.0 * ws, foot_h, 1.0 * ds), (-0.5 * ws, y_foot, 0.0), shoe, 0.0),
        "RightUpperLeg": ((1.0 * ws, uleg_h, 1.0 * ds), (0.5 * ws, y_uleg, 0.0), pants, 0.0),
        "RightLowerLeg": ((1.0 * ws, lleg_h, 1.0 * ds), (0.5 * ws, y_lleg, 0.0), pants, 0.0),
        "RightFoot": ((1.0 * ws, foot_h, 1.0 * ds), (0.5 * ws, y_foot, 0.0), shoe, 0.0),
    }
    pe = {
        k: _add_part(model, f"RBX_{k}", k, sz, pos, col, transparency=tr, can_collide=(k != "HumanoidRootPart"))
        for k, (sz, pos, col, tr) in specs.items()
    }

    hmesh = ET.SubElement(pe["Head"], "Item", {"class": "SpecialMesh", "referent": "RBX_GojoHeadMesh"})
    hm_p = ET.SubElement(hmesh, "Properties")
    _prop(hm_p, "string", "Name", "Mesh")
    _prop(hm_p, "token", "MeshType", "0")
    _vec3(hm_p, "Scale", 1.25, 1.25, 1.25)

    hum = ET.SubElement(model, "Item", {"class": "Humanoid", "referent": "RBX_GojoHum"})
    hp = ET.SubElement(hum, "Properties")
    _prop(hp, "string", "Name", "Humanoid")
    _prop(hp, "token", "RigType", "1")

    for idx, (jn, p0, p1, c0, c1) in enumerate(R15_JOINTS):
        j = ET.SubElement(pe[p1], "Item", {"class": "Motor6D", "referent": f"RBX_GJ_{idx}"})
        jp = ET.SubElement(j, "Properties")
        _prop(jp, "string", "Name", jn)
        ET.SubElement(jp, "Ref", {"name": "Part0"}).text = f"RBX_{p0}"
        ET.SubElement(jp, "Ref", {"name": "Part1"}).text = f"RBX_{p1}"
        _cframe(jp, "C0", c0[0] * ws, c0[1] * hs, c0[2] * ds)
        _cframe(jp, "C1", c1[0] * ws, c1[1] * hs, c1[2] * ds)

    hair_acc = ET.SubElement(model, "Item", {"class": "Accessory", "referent": "RBX_GojoHairAcc"})
    _prop(ET.SubElement(hair_acc, "Properties"), "string", "Name", "GojoSpikyHair")
    for hi, (hn, hsz, hpos) in enumerate([
        ("Handle", (1.26 * head_s, 0.42 * head_s, 1.26 * head_s), (0.0, y_head + 0.44 * head_s, 0.04 * head_s)),
        ("HairBack", (1.26 * head_s, 0.92 * head_s, 0.36 * head_s), (0.0, y_head + 0.08 * head_s, 0.48 * head_s)),
        ("SpikeTop", (0.50 * head_s, 0.56 * head_s, 0.44 * head_s), (0.0, y_head + 0.72 * head_s, 0.02 * head_s)),
    ]):
        hp_el = _add_part(hair_acc, f"RBX_GH_{hi}", hn, hsz, hpos, hair, can_collide=False)
        _add_weld(hp_el, f"RBX_GHW_{hi}", f"HairWeld_{hi}", f"RBX_GH_{hi}", "RBX_Head")

    glass_acc = ET.SubElement(model, "Item", {"class": "Accessory", "referent": "RBX_GojoGlassAcc"})
    _prop(ET.SubElement(glass_acc, "Properties"), "string", "Name", "RoundSunglasses")
    for gi, (gn, gsz, gpos) in enumerate([
        ("Handle", (0.28 * head_s, 0.20 * head_s, 0.08 * head_s), (-0.22 * head_s, y_head + 0.04 * head_s, -0.57 * head_s)),
        ("LensR", (0.28 * head_s, 0.20 * head_s, 0.08 * head_s), (0.22 * head_s, y_head + 0.04 * head_s, -0.57 * head_s)),
    ]):
        gp_el = _add_part(glass_acc, f"RBX_GG_{gi}", gn, gsz, gpos, lens, can_collide=False)
        _add_weld(gp_el, f"RBX_GGW_{gi}", f"GlassWeld_{gi}", f"RBX_GG_{gi}", "RBX_Head")

    tree = ET.ElementTree(root)
    ET.indent(tree, space="  ")
    tree.write(out_path, encoding="utf-8", xml_declaration=True)
    return out_path


def combine_rbxmx(parlor_rbxmx: Path, char_rbxmx: Path, out_rbxmx: Path) -> None:
    p_tree = ET.parse(parlor_rbxmx)
    c_tree = ET.parse(char_rbxmx)
    p_root = p_tree.getroot()
    for child in c_tree.getroot():
        if child.tag == "Item":
            p_root.append(child)
    ET.indent(p_tree, space="  ")
    p_tree.write(out_rbxmx, encoding="utf-8", xml_declaration=True)


def main() -> None:
    base_dir = Path(r"c:\Users\Ankit\Desktop\Video2Roblox\experimental\authentic_roblox_char_proto\gojo_parlor_v2")
    base_dir.mkdir(parents=True, exist_ok=True)

    parlor_glb = Path(r"c:\Users\Ankit\Desktop\Video2Roblox\projects\victorian_parlor_env\victorian_parlor.glb")
    parlor_rbxmx = Path(r"c:\Users\Ankit\Desktop\Video2Roblox\projects\victorian_parlor_env\victorian_parlor.rbxmx")
    ref_gojo_img = Path(r"C:\Users\Ankit\.gemini\antigravity\brain\7259afbb-1e4b-43f5-86fc-213c615b59dd\.user_uploaded\media_1797454170400_a5e1f899.jpg")
    ref_r15_img = Path(r"c:\Users\Ankit\Desktop\Video2Roblox\experimental\authentic_roblox_char_proto\output\ref_roblox_front.png")

    cfg = {
        "parlor_glb": str(parlor_glb),
        "glb_path": str(base_dir / "gojo_roblox_r15.glb"),
        "render_front": str(base_dir / "gojo_front.png"),
        "render_side": str(base_dir / "gojo_side.png"),
        "render_back": str(base_dir / "gojo_back.png"),
        "parlor_perspective": str(base_dir / "gojo_roblox_parlor_perspective.png"),
        "parlor_closeup": str(base_dir / "gojo_roblox_parlor_closeup.png"),
    }
    cfg_path = base_dir / "_cfg.json"
    cfg_path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    blender_exe = r"C:\Program Files\Blender Foundation\Blender 5.3\blender.exe"
    subprocess.run(
        [blender_exe, "--background", "--python", str(base_dir / "blender_gojo_roblox.py"), "--", str(cfg_path)],
        check=True,
    )

    gojo_rbxmx = base_dir / "gojo_roblox_r15.rbxmx"
    build_gojo_rbxmx(gojo_rbxmx)
    combined_rbxmx = base_dir / "gojo_roblox_in_parlor.rbxmx"
    combine_rbxmx(parlor_rbxmx, gojo_rbxmx, combined_rbxmx)

    # 5-panel comparison sheet
    comp_path = base_dir / "gojo_roblox_comparison.png"
    cw, ch, pad = 280, 360, 12
    canvas = Image.new("RGB", (cw * 5 + pad * 6, ch + 60), color=(15, 23, 42))
    draw = ImageDraw.Draw(canvas)
    draw.text(
        (pad, 12),
        "Authentic Roblox R15 Gojo — Original Reference vs Roblox R15 Dummy vs Reconstructed Roblox Gojo (Front / Side / Back)",
        fill=(248, 250, 252),
    )
    panels = [
        ("ORIG ANIME REF", str(ref_gojo_img), (110, 231, 183)),
        ("ROBLOX R15 REF", str(ref_r15_img), (253, 224, 71)),
        ("GOJO ROBLOX (FRONT)", cfg["render_front"], (56, 189, 248)),
        ("GOJO ROBLOX (SIDE)", cfg["render_side"], (56, 189, 248)),
        ("GOJO ROBLOX (BACK)", cfg["render_back"], (56, 189, 248)),
    ]
    for idx, (lbl, img_p, col) in enumerate(panels):
        x = pad + idx * (cw + pad)
        im = Image.open(img_p).convert("RGB")
        im.thumbnail((cw, ch - 24), Image.Resampling.LANCZOS)
        bg = Image.new("RGB", (cw, ch), (22, 26, 36))
        bg.paste(im, ((cw - im.width) // 2, 26 + (ch - 26 - im.height) // 2))
        canvas.paste(bg, (x, 44))
        draw.text((x + 8, 49), lbl, fill=col)
        im.close()
    canvas.save(comp_path)

    print(json.dumps({"comparison": str(comp_path), "combined_rbxmx": str(combined_rbxmx)}, indent=2))


if __name__ == "__main__":
    main()
