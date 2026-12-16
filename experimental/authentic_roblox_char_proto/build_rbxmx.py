"""Build an authentic Roblox R15 .rbxmx model matching the Blender Roblox prototype."""

import xml.etree.ElementTree as ET
from pathlib import Path

BASE_PART_SIZES: dict[str, tuple[float, float, float]] = {
    "HumanoidRootPart": (2.0, 2.0, 1.0),
    "LowerTorso": (2.0, 0.4, 1.0),
    "UpperTorso": (2.0, 1.6, 1.0),
    "Head": (1.2, 1.2, 1.2),
    "LeftUpperArm": (1.0, 1.2, 1.0),
    "LeftLowerArm": (1.0, 1.0, 1.0),
    "LeftHand": (1.0, 0.3, 1.0),
    "RightUpperArm": (1.0, 1.2, 1.0),
    "RightLowerArm": (1.0, 1.0, 1.0),
    "RightHand": (1.0, 0.3, 1.0),
    "LeftUpperLeg": (1.0, 1.2, 1.0),
    "LeftLowerLeg": (1.0, 1.1, 1.0),
    "LeftFoot": (1.0, 0.3, 1.0),
    "RightUpperLeg": (1.0, 1.2, 1.0),
    "RightLowerLeg": (1.0, 1.1, 1.0),
    "RightFoot": (1.0, 0.3, 1.0),
}

R15_JOINTS: list[tuple[str, str, str, tuple[float, float, float], tuple[float, float, float]]] = [
    ("Root", "HumanoidRootPart", "LowerTorso", (0.0, -0.2, 0.0), (0.0, 0.0, 0.0)),
    ("Waist", "LowerTorso", "UpperTorso", (0.0, 0.2, 0.0), (0.0, -0.8, 0.0)),
    ("Neck", "UpperTorso", "Head", (0.0, 0.8, 0.0), (0.0, -0.6, 0.0)),
    ("LeftShoulder", "UpperTorso", "LeftUpperArm", (-1.5, 0.4, 0.0), (0.0, 0.4, 0.0)),
    ("LeftElbow", "LeftUpperArm", "LeftLowerArm", (0.0, -0.6, 0.0), (0.0, 0.5, 0.0)),
    ("LeftWrist", "LeftLowerArm", "LeftHand", (0.0, -0.5, 0.0), (0.0, 0.15, 0.0)),
    ("RightShoulder", "UpperTorso", "RightUpperArm", (1.5, 0.4, 0.0), (0.0, 0.4, 0.0)),
    ("RightElbow", "RightUpperArm", "RightLowerArm", (0.0, -0.6, 0.0), (0.0, 0.5, 0.0)),
    ("RightWrist", "RightLowerArm", "RightHand", (0.0, -0.5, 0.0), (0.0, 0.15, 0.0)),
    ("LeftHip", "LowerTorso", "LeftUpperLeg", (-0.5, -0.2, 0.0), (0.0, 0.6, 0.0)),
    ("LeftKnee", "LeftUpperLeg", "LeftLowerLeg", (0.0, -0.6, 0.0), (0.0, 0.55, 0.0)),
    ("LeftAnkle", "LeftLowerLeg", "LeftFoot", (0.0, -0.55, 0.0), (0.0, 0.15, 0.0)),
    ("RightHip", "LowerTorso", "RightUpperLeg", (0.5, -0.2, 0.0), (0.0, 0.6, 0.0)),
    ("RightKnee", "RightUpperLeg", "RightLowerLeg", (0.0, -0.6, 0.0), (0.0, 0.55, 0.0)),
    ("RightAnkle", "RightLowerLeg", "RightFoot", (0.0, -0.55, 0.0), (0.0, 0.15, 0.0)),
]


def _prop(parent: ET.Element, tag: str, name: str, text: str) -> None:
    el = ET.SubElement(parent, tag, {"name": name})
    el.text = text


def _vec3(parent: ET.Element, name: str, x: float, y: float, z: float) -> None:
    el = ET.SubElement(parent, "Vector3", {"name": name})
    for axis, val in (("X", x), ("Y", y), ("Z", z)):
        ET.SubElement(el, axis).text = f"{val:.4f}"


def _cframe(parent: ET.Element, name: str, x: float, y: float, z: float) -> None:
    el = ET.SubElement(parent, "CoordinateFrame", {"name": name})
    for k, v in (
        ("X", x), ("Y", y), ("Z", z),
        ("R00", 1.0), ("R01", 0.0), ("R02", 0.0),
        ("R10", 0.0), ("R11", 1.0), ("R12", 0.0),
        ("R20", 0.0), ("R21", 0.0), ("R22", 1.0),
    ):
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
    _color3(props, "Color3uint8", rgb)  # fallback Color3
    _vec3(props, "size", *size)
    _cframe(props, "CFrame", *pos)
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
    ws: float = 0.86,
    ds: float = 0.82,
    hs: float = 0.99,
    head_s: float = 0.96,
) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    root = ET.Element("roblox", {"version": "4"})
    ET.SubElement(root, "External").text = "null"
    ET.SubElement(root, "External").text = "nil"

    model = ET.SubElement(root, "Item", {"class": "Model", "referent": "RBX_MODEL"})
    mprops = ET.SubElement(model, "Properties")
    _prop(mprops, "string", "Name", "Unresolved001_Roblox")
    ET.SubElement(mprops, "Ref", {"name": "PrimaryPart"}).text = "RBX_HumanoidRootPart"

    # Compute world Y positions from feet at Y=0 upward
    foot_h = 0.30 * hs
    lleg_h = 1.10 * hs
    uleg_h = 1.20 * hs
    ltorso_h = 0.40 * hs
    utorso_h = 1.60 * hs
    head_h = 1.20 * head_s

    y_foot = foot_h * 0.5
    y_lleg = foot_h + lleg_h * 0.5
    y_uleg = foot_h + lleg_h + uleg_h * 0.5
    leg_top = foot_h + lleg_h + uleg_h
    y_ltorso = leg_top + ltorso_h * 0.5
    y_utorso = leg_top + ltorso_h + utorso_h * 0.5
    torso_top = leg_top + ltorso_h + utorso_h
    y_head = torso_top + head_h * 0.5

    arm_x = 1.0 * ws + 0.5 * ws
    y_uarm = torso_top - 0.60 * hs
    y_larm = torso_top - 1.20 * hs - 0.50 * hs
    y_hand = torso_top - 2.20 * hs - 0.15 * hs

    part_specs = {
        "HumanoidRootPart": ((2.0 * ws, 2.0 * hs, 1.0 * ds), (0.0, y_ltorso + 0.8 * hs, 0.0), [163, 162, 165], 1.0),
        "LowerTorso": ((2.0 * ws, ltorso_h, 1.0 * ds), (0.0, y_ltorso, 0.0), upper_rgb, 0.0),
        "UpperTorso": ((2.0 * ws, utorso_h, 1.0 * ds), (0.0, y_utorso, 0.0), upper_rgb, 0.0),
        "Head": ((1.2 * head_s, head_h, 1.2 * head_s), (0.0, y_head, 0.0), skin_rgb, 0.0),
        "LeftUpperArm": ((1.0 * ws, 1.2 * hs, 1.0 * ds), (-arm_x, y_uarm, 0.0), upper_rgb, 0.0),
        "LeftLowerArm": ((1.0 * ws, 1.0 * hs, 1.0 * ds), (-arm_x, y_larm, 0.0), upper_rgb, 0.0),
        "LeftHand": ((1.0 * ws, 0.3 * hs, 1.0 * ds), (-arm_x, y_hand, 0.0), skin_rgb, 0.0),
        "RightUpperArm": ((1.0 * ws, 1.2 * hs, 1.0 * ds), (arm_x, y_uarm, 0.0), upper_rgb, 0.0),
        "RightLowerArm": ((1.0 * ws, 1.0 * hs, 1.0 * ds), (arm_x, y_larm, 0.0), upper_rgb, 0.0),
        "RightHand": ((1.0 * ws, 0.3 * hs, 1.0 * ds), (arm_x, y_hand, 0.0), skin_rgb, 0.0),
        "LeftUpperLeg": ((1.0 * ws, uleg_h, 1.0 * ds), (-0.5 * ws, y_uleg, 0.0), skin_rgb, 0.0),
        "LeftLowerLeg": ((1.0 * ws, lleg_h, 1.0 * ds), (-0.5 * ws, y_lleg, 0.0), skin_rgb, 0.0),
        "LeftFoot": ((1.0 * ws, foot_h, 1.0 * ds), (-0.5 * ws, y_foot, 0.0), shoe_rgb, 0.0),
        "RightUpperLeg": ((1.0 * ws, uleg_h, 1.0 * ds), (0.5 * ws, y_uleg, 0.0), skin_rgb, 0.0),
        "RightLowerLeg": ((1.0 * ws, lleg_h, 1.0 * ds), (0.5 * ws, y_lleg, 0.0), skin_rgb, 0.0),
        "RightFoot": ((1.0 * ws, foot_h, 1.0 * ds), (0.5 * ws, y_foot, 0.0), shoe_rgb, 0.0),
    }

    part_elems: dict[str, ET.Element] = {}
    for pname, (sz, pos, col, transp) in part_specs.items():
        pe = _add_part(model, f"RBX_{pname}", pname, sz, pos, col, transparency=transp, can_collide=(pname != "HumanoidRootPart"))
        part_elems[pname] = pe

    # Iconic Roblox Head SpecialMesh
    hmesh = ET.SubElement(part_elems["Head"], "Item", {"class": "SpecialMesh", "referent": "RBX_HeadMesh"})
    hm_props = ET.SubElement(hmesh, "Properties")
    _prop(hm_props, "string", "Name", "Mesh")
    _prop(hm_props, "token", "MeshType", "0")  # Head
    _vec3(hm_props, "Scale", 1.25, 1.25, 1.25)

    # Humanoid
    hum = ET.SubElement(model, "Item", {"class": "Humanoid", "referent": "RBX_Humanoid"})
    hp = ET.SubElement(hum, "Properties")
    _prop(hp, "string", "Name", "Humanoid")
    _prop(hp, "token", "RigType", "1")  # R15

    # Motor6D joints
    for idx, (jname, p0, p1, c0, c1) in enumerate(R15_JOINTS):
        sx0, sy0, sz0 = ws, hs, ds
        sx1, sy1, sz1 = ws, hs, ds
        j = ET.SubElement(part_elems[p1], "Item", {"class": "Motor6D", "referent": f"RBX_J_{idx}"})
        jp = ET.SubElement(j, "Properties")
        _prop(jp, "string", "Name", jname)
        ET.SubElement(jp, "Ref", {"name": "Part0"}).text = f"RBX_{p0}"
        ET.SubElement(jp, "Ref", {"name": "Part1"}).text = f"RBX_{p1}"
        _cframe(jp, "C0", c0[0] * sx0, c0[1] * sy0, c0[2] * sz0)
        _cframe(jp, "C1", c1[0] * sx1, c1[1] * sy1, c1[2] * sz1)

    # Hair Accessory (welded to Head)
    hair_acc = ET.SubElement(model, "Item", {"class": "Accessory", "referent": "RBX_HairAcc"})
    _prop(ET.SubElement(hair_acc, "Properties"), "string", "Name", "ShoulderBobHair")
    hair_parts = [
        ("Handle", (1.24 * head_s, 0.44 * head_s, 1.24 * head_s), (0.0, y_head + 0.44 * head_s, 0.04 * head_s)),
        ("HairBack", (1.30 * head_s, 1.38 * head_s, 0.42 * head_s), (0.0, y_head - 0.14 * head_s, 0.48 * head_s)),
        ("HairSideL", (0.28 * head_s, 1.26 * head_s, 0.78 * head_s), (-0.58 * head_s, y_head - 0.10 * head_s, 0.08 * head_s)),
        ("HairSideR", (0.28 * head_s, 1.26 * head_s, 0.78 * head_s), (0.58 * head_s, y_head - 0.10 * head_s, 0.08 * head_s)),
    ]
    for hi, (hname, hsz, hpos) in enumerate(hair_parts):
        hp_el = _add_part(hair_acc, f"RBX_HairP_{hi}", hname, hsz, hpos, hair_rgb, can_collide=False)
        _add_weld(hp_el, f"RBX_HairW_{hi}", f"HairWeld_{hi}", f"RBX_HairP_{hi}", "RBX_Head")

    # Skirt + Waistband Accessory (welded to LowerTorso, vertical striped cream & dark blocks)
    skirt_acc = ET.SubElement(model, "Item", {"class": "Accessory", "referent": "RBX_SkirtAcc"})
    _prop(ET.SubElement(skirt_acc, "Properties"), "string", "Name", "StripedSkirt")
    waist_y = leg_top + ltorso_h * 0.75
    wb_el = _add_part(skirt_acc, "RBX_Waistband", "Handle", (2.15 * ws, 0.16 * hs, 1.15 * ds), (0.0, waist_y, 0.0), waist_rgb, can_collide=False)
    _add_weld(wb_el, "RBX_WaistW", "WaistWeld", "RBX_Waistband", "RBX_LowerTorso")

    skirt_h = uleg_h + lleg_h * 0.35
    skirt_cy = waist_y - 0.08 * hs - skirt_h * 0.5
    cream_col = [195, 178, 172]
    dark_col = [88, 66, 65]
    # 5 front & 5 back vertical stripe panels for unmistakable Roblox striped skirt look
    for si, x_off in enumerate((-0.88, -0.44, 0.0, 0.44, 0.88)):
        col = cream_col if si % 2 == 1 else dark_col
        for side_lbl, z_off in (("F", -0.58 * ds), ("B", 0.58 * ds)):
            sp = _add_part(
                skirt_acc,
                f"RBX_Skirt_{side_lbl}_{si}",
                f"SkirtPanel_{side_lbl}_{si}",
                (0.46 * ws, skirt_h, 0.18 * ds),
                (x_off * ws, skirt_cy, z_off),
                col,
                can_collide=False,
            )
            _add_weld(sp, f"RBX_SkirtW_{side_lbl}_{si}", f"SkirtWeld_{side_lbl}_{si}", f"RBX_Skirt_{side_lbl}_{si}", "RBX_LowerTorso")

    tree = ET.ElementTree(root)
    ET.indent(tree, space="  ")
    tree.write(out_path, encoding="utf-8", xml_declaration=True)
    return out_path
