"""Build an authentic Roblox R15 .rbxmx model matching the Blender R15 V2 prototype."""

import math
import xml.etree.ElementTree as ET
from pathlib import Path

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
    "head_s": 0.96,
}

# Same 13-piece layered short-bob hair spec as blender_roblox_char.py (Blender coords: +X right, -Y front, +Z up)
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

REQUIRED_R15_PARTS = [
    "HumanoidRootPart", "LowerTorso", "UpperTorso", "Head",
    "LeftUpperArm", "LeftLowerArm", "LeftHand",
    "RightUpperArm", "RightLowerArm", "RightHand",
    "LeftUpperLeg", "LeftLowerLeg", "LeftFoot",
    "RightUpperLeg", "RightLowerLeg", "RightFoot",
]


def _prop(parent: ET.Element, tag: str, name: str, text: str) -> None:
    el = ET.SubElement(parent, tag, {"name": name})
    el.text = text


def _vec3(parent: ET.Element, name: str, x: float, y: float, z: float) -> None:
    el = ET.SubElement(parent, "Vector3", {"name": name})
    for axis, val in (("X", x), ("Y", y), ("Z", z)):
        ET.SubElement(el, axis).text = f"{val:.4f}"


def _euler_matrix_xyz(rx_deg: float, ry_deg: float, rz_deg: float) -> tuple[float, ...]:
    rx, ry, rz = math.radians(rx_deg), math.radians(ry_deg), math.radians(rz_deg)
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    # R = Rz * Ry * Rx
    r00 = cy * cz
    r01 = cz * sx * sy - cx * sz
    r02 = cx * cz * sy + sx * sz
    r10 = cy * sz
    r11 = cx * cz + sx * sy * sz
    r12 = cx * sy * sz - cz * sx
    r20 = -sy
    r21 = cy * sx
    r22 = cx * cy
    return (r00, r01, r02, r10, r11, r12, r20, r21, r22)


def _cframe(
    parent: ET.Element,
    name: str,
    x: float,
    y: float,
    z: float,
    rot_deg: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> None:
    el = ET.SubElement(parent, "CoordinateFrame", {"name": name})
    m = _euler_matrix_xyz(*rot_deg)
    keys = ("X", "Y", "Z", "R00", "R01", "R02", "R10", "R11", "R12", "R20", "R21", "R22")
    vals = (x, y, z, *m)
    for k, v in zip(keys, vals):
        ET.SubElement(el, k).text = f"{v:.4f}"


def _color3(parent: ET.Element, name: str, rgb: list[int]) -> None:
    el = ET.SubElement(parent, "Color3", {"name": name})
    for axis, val in zip(("R", "G", "B"), rgb):
        ET.SubElement(el, axis).text = f"{max(0, min(255, int(val))) / 255.0:.4f}"


def _add_part(
    parent: ET.Element,
    referent: str,
    name: str,
    size: tuple[float, float, float],
    pos: tuple[float, float, float],
    rgb: list[int],
    transparency: float = 0.0,
    can_collide: bool = True,
    rot_deg: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> ET.Element:
    item = ET.SubElement(parent, "Item", {"class": "Part", "referent": referent})
    props = ET.SubElement(item, "Properties")
    _prop(props, "string", "Name", name)
    _prop(props, "bool", "Anchored", "false")
    _prop(props, "bool", "CanCollide", "true" if can_collide else "false")
    _prop(props, "float", "Transparency", f"{transparency:.2f}")
    _prop(props, "token", "Material", "256")  # SmoothPlastic
    _prop(props, "token", "TopSurface", "0")
    _prop(props, "token", "BottomSurface", "0")
    _color3(props, "Color3uint8", rgb)
    _vec3(props, "size", *size)
    _cframe(props, "CFrame", *pos, rot_deg=rot_deg)
    return item


def _add_weld(parent: ET.Element, ref: str, name: str, p0_ref: str, p1_ref: str) -> None:
    w = ET.SubElement(parent, "Item", {"class": "WeldConstraint", "referent": ref})
    wp = ET.SubElement(w, "Properties")
    _prop(wp, "string", "Name", name)
    ET.SubElement(wp, "Ref", {"name": "Part0"}).text = p0_ref
    ET.SubElement(wp, "Ref", {"name": "Part1"}).text = p1_ref


def build_authentic_rbxmx(
    out_path: Path,
    upper_rgb: list[int],
    skin_rgb: list[int],
    hair_rgb: list[int],
    shoe_rgb: list[int],
    waist_rgb: list[int],
    skirt_stripe_rgbs: list[list[int]] | None = None,
) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    d = BALANCED_R15_DIMS
    tw, ltw, td = d["torso_w"], d["ltorso_w"], d["torso_d"]
    lth, uth = d["ltorso_h"], d["utorso_h"]
    aw, ad, uah, lah, hh = d["arm_w"], d["arm_d"], d["uarm_h"], d["larm_h"], d["hand_h"]
    lw, ld, ulh, llh, fh = d["leg_w"], d["leg_d"], d["uleg_h"], d["lleg_h"], d["foot_h"]
    hs = d["head_s"]
    head_h = 1.20 * hs

    y_foot = fh * 0.5
    y_lleg = fh + llh * 0.5
    y_uleg = fh + llh + ulh * 0.5
    leg_top = fh + llh + ulh
    y_ltorso = leg_top + lth * 0.5
    y_utorso = leg_top + lth + uth * 0.5
    torso_top = leg_top + lth + uth
    y_head = torso_top + head_h * 0.5

    arm_x = tw * 0.5 + aw * 0.5 + 0.01
    y_uarm = torso_top - uah * 0.5
    y_larm = torso_top - uah - lah * 0.5
    y_hand = torso_top - uah - lah - hh * 0.5
    leg_x = lw * 0.5 + 0.01

    root = ET.Element("roblox", {"version": "4"})
    ET.SubElement(root, "External").text = "null"
    ET.SubElement(root, "External").text = "nil"

    model = ET.SubElement(root, "Item", {"class": "Model", "referent": "RBX_MODEL"})
    mprops = ET.SubElement(model, "Properties")
    _prop(mprops, "string", "Name", "Unresolved001_Roblox")
    ET.SubElement(mprops, "Ref", {"name": "PrimaryPart"}).text = "RBX_HumanoidRootPart"

    part_specs = {
        "HumanoidRootPart": ((ltw, uth + lth, td), (0.0, leg_top + (lth + uth) * 0.5, 0.0), [163, 162, 165], 1.0),
        "LowerTorso": ((ltw, lth, td), (0.0, y_ltorso, 0.0), upper_rgb, 0.0),
        "UpperTorso": ((tw, uth, td), (0.0, y_utorso, 0.0), upper_rgb, 0.0),
        "Head": ((1.2 * hs, head_h, 1.2 * hs), (0.0, y_head, 0.0), skin_rgb, 0.0),
        "LeftUpperArm": ((aw, uah, ad), (-arm_x, y_uarm, 0.0), upper_rgb, 0.0),
        "LeftLowerArm": ((aw, lah, ad), (-arm_x, y_larm, 0.0), upper_rgb, 0.0),
        "LeftHand": ((aw, hh, ad), (-arm_x, y_hand, 0.0), skin_rgb, 0.0),
        "RightUpperArm": ((aw, uah, ad), (arm_x, y_uarm, 0.0), upper_rgb, 0.0),
        "RightLowerArm": ((aw, lah, ad), (arm_x, y_larm, 0.0), upper_rgb, 0.0),
        "RightHand": ((aw, hh, ad), (arm_x, y_hand, 0.0), skin_rgb, 0.0),
        "LeftUpperLeg": ((lw, ulh, ld), (-leg_x, y_uleg, 0.0), skin_rgb, 0.0),
        "LeftLowerLeg": ((lw, llh, ld), (-leg_x, y_lleg, 0.0), skin_rgb, 0.0),
        "LeftFoot": ((lw, fh, ld), (-leg_x, y_foot, 0.0), shoe_rgb, 0.0),
        "RightUpperLeg": ((lw, ulh, ld), (leg_x, y_uleg, 0.0), skin_rgb, 0.0),
        "RightLowerLeg": ((lw, llh, ld), (leg_x, y_lleg, 0.0), skin_rgb, 0.0),
        "RightFoot": ((lw, fh, ld), (leg_x, y_foot, 0.0), shoe_rgb, 0.0),
    }

    part_elems: dict[str, ET.Element] = {}
    for pname, (sz, pos, col, transp) in part_specs.items():
        pe = _add_part(model, f"RBX_{pname}", pname, sz, pos, col, transparency=transp, can_collide=(pname != "HumanoidRootPart"))
        part_elems[pname] = pe

    # Iconic Roblox Head SpecialMesh + built-in Roblox Face Decal on Front (-Z)
    hmesh = ET.SubElement(part_elems["Head"], "Item", {"class": "SpecialMesh", "referent": "RBX_HeadMesh"})
    hm_props = ET.SubElement(hmesh, "Properties")
    _prop(hm_props, "string", "Name", "Mesh")
    _prop(hm_props, "token", "MeshType", "0")  # Head
    _vec3(hm_props, "Scale", 1.25, 1.25, 1.25)

    face_dec = ET.SubElement(part_elems["Head"], "Item", {"class": "Decal", "referent": "RBX_FaceDecal"})
    fd_props = ET.SubElement(face_dec, "Properties")
    _prop(fd_props, "string", "Name", "face")
    _prop(fd_props, "token", "Face", "5")  # Front (-Z)
    _prop(fd_props, "Content", "Texture", "rbxasset://textures/face.png")

    # Humanoid
    hum = ET.SubElement(model, "Item", {"class": "Humanoid", "referent": "RBX_Humanoid"})
    hp = ET.SubElement(hum, "Properties")
    _prop(hp, "string", "Name", "Humanoid")
    _prop(hp, "token", "RigType", "1")  # R15

    # Exact Motor6D joints matching balanced dimensions
    joints = [
        ("Root", "HumanoidRootPart", "LowerTorso", (0.0, -(uth * 0.5), 0.0), (0.0, 0.0, 0.0)),
        ("Waist", "LowerTorso", "UpperTorso", (0.0, lth * 0.5, 0.0), (0.0, -uth * 0.5, 0.0)),
        ("Neck", "UpperTorso", "Head", (0.0, uth * 0.5, 0.0), (0.0, -head_h * 0.5, 0.0)),
        ("LeftShoulder", "UpperTorso", "LeftUpperArm", (-arm_x, uth * 0.5 - uah * 0.35, 0.0), (0.0, uah * 0.15, 0.0)),
        ("LeftElbow", "LeftUpperArm", "LeftLowerArm", (0.0, -uah * 0.5, 0.0), (0.0, lah * 0.5, 0.0)),
        ("LeftWrist", "LeftLowerArm", "LeftHand", (0.0, -lah * 0.5, 0.0), (0.0, hh * 0.5, 0.0)),
        ("RightShoulder", "UpperTorso", "RightUpperArm", (arm_x, uth * 0.5 - uah * 0.35, 0.0), (0.0, uah * 0.15, 0.0)),
        ("RightElbow", "RightUpperArm", "RightLowerArm", (0.0, -uah * 0.5, 0.0), (0.0, lah * 0.5, 0.0)),
        ("RightWrist", "RightLowerArm", "RightHand", (0.0, -lah * 0.5, 0.0), (0.0, hh * 0.5, 0.0)),
        ("LeftHip", "LowerTorso", "LeftUpperLeg", (-leg_x, -lth * 0.5, 0.0), (0.0, ulh * 0.5, 0.0)),
        ("LeftKnee", "LeftUpperLeg", "LeftLowerLeg", (0.0, -ulh * 0.5, 0.0), (0.0, llh * 0.5, 0.0)),
        ("LeftAnkle", "LeftLowerLeg", "LeftFoot", (0.0, -llh * 0.5, 0.0), (0.0, fh * 0.5, 0.0)),
        ("RightHip", "LowerTorso", "RightUpperLeg", (leg_x, -lth * 0.5, 0.0), (0.0, ulh * 0.5, 0.0)),
        ("RightKnee", "RightUpperLeg", "RightLowerLeg", (0.0, -ulh * 0.5, 0.0), (0.0, llh * 0.5, 0.0)),
        ("RightAnkle", "RightLowerLeg", "RightFoot", (0.0, -llh * 0.5, 0.0), (0.0, fh * 0.5, 0.0)),
    ]
    for idx, (jname, p0, p1, c0, c1) in enumerate(joints):
        j = ET.SubElement(part_elems[p1], "Item", {"class": "Motor6D", "referent": f"RBX_J_{idx}"})
        jp = ET.SubElement(j, "Properties")
        _prop(jp, "string", "Name", jname)
        ET.SubElement(jp, "Ref", {"name": "Part0"}).text = f"RBX_{p0}"
        ET.SubElement(jp, "Ref", {"name": "Part1"}).text = f"RBX_{p1}"
        _cframe(jp, "C0", *c0)
        _cframe(jp, "C1", *c1)

    # 13-piece Short Bob Hair Accessory (same geometry & orientation as Blender GLB)
    hair_acc = ET.SubElement(model, "Item", {"class": "Accessory", "referent": "RBX_HairAcc"})
    _prop(ET.SubElement(hair_acc, "Properties"), "string", "Name", "ShortBobHair")
    for hi, (hname, (bx, by, bz), (ox, oy, oz), (rx, ry, rz)) in enumerate(BOB_HAIR_PIECES):
        # Map Blender (X, Y_back, Z_up) -> Roblox (X, Y_up, Z_back)
        part_name = "Handle" if hi == 0 else hname
        hp_el = _add_part(
            hair_acc,
            f"RBX_HairP_{hi}",
            part_name,
            (bx * hs, bz * hs, by * hs),
            (ox * hs, y_head + oz * hs, oy * hs),
            hair_rgb,
            can_collide=False,
            rot_deg=(-rx, -rz, -ry),
        )
        _add_weld(hp_el, f"RBX_HairW_{hi}", f"HairWeld_{hi}", f"RBX_HairP_{hi}", "RBX_Head")

    # 16-stripe Vertical Patterned Pleated Skirt Accessory (sampled directly from video skirt texture)
    skirt_acc = ET.SubElement(model, "Item", {"class": "Accessory", "referent": "RBX_SkirtAcc"})
    _prop(ET.SubElement(skirt_acc, "Properties"), "string", "Name", "StripedSkirt")
    waist_y = leg_top + lth * 0.78
    wb_el = _add_part(skirt_acc, "RBX_Waistband", "Handle", (ltw * 1.08, 0.14, td * 1.12), (0.0, waist_y, 0.0), waist_rgb, can_collide=False)
    _add_weld(wb_el, "RBX_WaistW", "WaistWeld", "RBX_Waistband", "RBX_LowerTorso")

    stripe_cols = skirt_stripe_rgbs or [[195, 178, 172], [88, 66, 65]] * 8
    skirt_h = lth * 0.78 + ulh + llh * 0.34
    skirt_cy = waist_y - 0.07 - skirt_h * 0.5
    segs = 16
    mid_rx = ltw * 0.62
    mid_rz = td * 0.66
    for si in range(segs):
        ang = (2.0 * math.pi * si) / segs
        px = mid_rx * math.cos(ang)
        pz = mid_rz * math.sin(ang)
        yaw_deg = -math.degrees(math.atan2(px, pz))
        # Tilt outward slightly (~8 deg) around local X to match flared A-line silhouette
        col = stripe_cols[si % len(stripe_cols)]
        sp = _add_part(
            skirt_acc,
            f"RBX_SkirtS_{si}",
            f"SkirtStripe_{si}",
            (0.30, skirt_h, 0.14),
            (px, skirt_cy, pz),
            col,
            can_collide=False,
            rot_deg=(-8.0, yaw_deg, 0.0),
        )
        _add_weld(sp, f"RBX_SkirtW_{si}", f"SkirtWeld_{si}", f"RBX_SkirtS_{si}", "RBX_LowerTorso")

    # White sneaker soles
    for side, sign in (("L", -1.0), ("R", 1.0)):
        sole = _add_part(
            model,
            f"RBX_Sole_{side}",
            f"{side}FootSole",
            (lw * 1.02, fh * 0.34, ld * 1.10),
            (sign * leg_x, fh * 0.17, -0.04 * ld),
            [235, 235, 235],
            can_collide=False,
        )
        _add_weld(sole, f"RBX_SoleW_{side}", f"SoleWeld_{side}", f"RBX_Sole_{side}", f"RBX_{'Left' if side == 'L' else 'Right'}Foot")

    tree = ET.ElementTree(root)
    ET.indent(tree, space="  ")
    tree.write(out_path, encoding="utf-8", xml_declaration=True)
    return out_path
