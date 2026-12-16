"""Roblox R15 .rbxmx XML Model generator, Classic Shirt/Pants template generator, and rig validator."""

import logging
import xml.etree.ElementTree as ET
from pathlib import Path

from PIL import Image, ImageDraw

from app.models.schemas import (
    CharacterAppearanceProfile,
    R15ValidationResult,
    RobloxR15AssetMapping,
)

logger = logging.getLogger(__name__)

# Standard Roblox R15 Part sizes (in studs) at scale 1.0
_BASE_PART_SIZES: dict[str, tuple[float, float, float]] = {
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

# Standard R15 Motor6D hierarchy: (joint_name, parent_part, child_part, c0_offset, c1_offset)
_R15_JOINTS: list[tuple[str, str, str, tuple[float, float, float], tuple[float, float, float]]] = [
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

REQUIRED_R15_PARTS = list(_BASE_PART_SIZES.keys())
REQUIRED_R15_JOINTS = [j[0] for j in _R15_JOINTS]


def _color3_uint8(rgb: list[int]) -> str:
    r, g, b = [max(0, min(255, int(c))) for c in rgb]
    val = (255 << 24) | (r << 16) | (g << 8) | b
    return str(val)


def _add_prop(parent: ET.Element, tag: str, name: str, text: str) -> ET.Element:
    el = ET.SubElement(parent, tag, {"name": name})
    el.text = text
    return el


def _add_vector3(parent: ET.Element, name: str, x: float, y: float, z: float) -> ET.Element:
    el = ET.SubElement(parent, "Vector3", {"name": name})
    for axis, val in (("X", x), ("Y", y), ("Z", z)):
        sub = ET.SubElement(el, axis)
        sub.text = f"{val:.4f}"
    return el


def _add_cframe(parent: ET.Element, name: str, x: float, y: float, z: float) -> ET.Element:
    el = ET.SubElement(parent, "CoordinateFrame", {"name": name})
    vals = {
        "X": x, "Y": y, "Z": z,
        "R00": 1.0, "R01": 0.0, "R02": 0.0,
        "R10": 0.0, "R11": 1.0, "R12": 0.0,
        "R20": 0.0, "R21": 0.0, "R22": 1.0,
    }
    for k, v in vals.items():
        sub = ET.SubElement(el, k)
        sub.text = f"{v:.4f}"
    return el


def _add_color3_float(parent: ET.Element, name: str, rgb: list[int]) -> ET.Element:
    el = ET.SubElement(parent, "Color3", {"name": name})
    for axis, val in zip(("R", "G", "B"), rgb):
        sub = ET.SubElement(el, axis)
        sub.text = f"{max(0, min(255, int(val))) / 255.0:.4f}"
    return el


def generate_clothing_templates(
    mapping: RobloxR15AssetMapping,
    out_dir: Path,
) -> tuple[Path, Path]:
    """Generate 585x559 Roblox Classic Shirt & Pants PNG templates."""
    out_dir.mkdir(parents=True, exist_ok=True)
    shirt_path = out_dir / "shirt_template.png"
    pants_path = out_dir / "pants_template.png"

    u_rgb = tuple(mapping.shirt_template_spec["primary_rgb"])
    u_sec = tuple(mapping.shirt_template_spec.get("secondary_rgb") or u_rgb)
    u_pat = mapping.shirt_template_spec.get("pattern", "solid")

    shirt = Image.new("RGBA", (585, 559), (0, 0, 0, 0))
    sd = ImageDraw.Draw(shirt)
    # Standard Roblox Shirt UV blocks: Torso (x=165..421, y=8..264) & Arms (y=289..485)
    sd.rectangle([231, 74, 359, 202], fill=u_rgb + (255,))  # Torso Front
    sd.rectangle([427, 74, 555, 202], fill=u_rgb + (255,))  # Torso Back
    sd.rectangle([165, 74, 229, 202], fill=u_rgb + (255,))  # Torso Right
    sd.rectangle([361, 74, 425, 202], fill=u_rgb + (255,))  # Torso Left
    sd.rectangle([231, 8, 359, 72], fill=u_rgb + (255,))    # Torso Top
    sd.rectangle([231, 204, 359, 268], fill=u_rgb + (255,)) # Torso Bottom
    # Arms
    sd.rectangle([19, 355, 275, 483], fill=u_rgb + (255,))
    sd.rectangle([308, 355, 564, 483], fill=u_rgb + (255,))
    if u_pat == "striped_or_patterned" or u_sec != u_rgb:
        for y_line in range(86, 198, 20):
            sd.line([(231, y_line), (359, y_line)], fill=u_sec + (255,), width=4)
            sd.line([(427, y_line), (555, y_line)], fill=u_sec + (255,), width=4)
    shirt.save(shirt_path, format="PNG")

    l_rgb = tuple(mapping.pants_template_spec["primary_rgb"])
    l_sec = tuple(mapping.pants_template_spec.get("secondary_rgb") or l_rgb)
    l_pat = mapping.pants_template_spec.get("pattern", "solid")

    pants = Image.new("RGBA", (585, 559), (0, 0, 0, 0))
    pd = ImageDraw.Draw(pants)
    # Waist/Pelvis on Torso region + Legs on bottom UV blocks
    pd.rectangle([231, 150, 359, 202], fill=l_rgb + (255,))
    pd.rectangle([427, 150, 555, 202], fill=l_rgb + (255,))
    pd.rectangle([19, 355, 275, 483], fill=l_rgb + (255,))
    pd.rectangle([308, 355, 564, 483], fill=l_rgb + (255,))
    if l_pat == "striped_or_patterned" or l_sec != l_rgb:
        for x_line in range(25, 270, 22):
            pd.line([(x_line, 355), (x_line, 483)], fill=l_sec + (255,), width=4)
        for x_line in range(314, 560, 22):
            pd.line([(x_line, 355), (x_line, 483)], fill=l_sec + (255,), width=4)
    pants.save(pants_path, format="PNG")

    return shirt_path, pants_path


def build_rbxmx_character(
    profile: CharacterAppearanceProfile,
    mapping: RobloxR15AssetMapping,
    out_path: Path,
) -> Path:
    """
    Build a genuine, editable, animatable Roblox R15 .rbxmx XML Model file
    with Humanoid, 16 R15 Parts, 15 Motor6D joints, Attachments, BodyColors,
    Shirt/Pants, and Hair/Headwear Accessories.
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ws = float(mapping.r15_scales.get("BodyWidthScale", 1.0))
    ds = float(mapping.r15_scales.get("BodyDepthScale", 1.0))
    hs = float(mapping.r15_scales.get("BodyHeightScale", 1.0))

    root = ET.Element("roblox", {"version": "4"})
    ET.SubElement(root, "External").text = "null"
    ET.SubElement(root, "External").text = "nil"

    ref_counter = 0

    def next_ref() -> str:
        nonlocal ref_counter
        ref_counter += 1
        return f"RBX{ref_counter:08X}"

    model_el = ET.SubElement(root, "Item", {"class": "Model", "referent": next_ref()})
    model_props = ET.SubElement(model_el, "Properties")
    _add_prop(model_props, "string", "Name", profile.character_id)

    # Humanoid with R15 RigType = 1 and proportion NumberValues
    hum_el = ET.SubElement(model_el, "Item", {"class": "Humanoid", "referent": next_ref()})
    hum_props = ET.SubElement(hum_el, "Properties")
    _add_prop(hum_props, "string", "Name", "Humanoid")
    _add_prop(hum_props, "token", "RigType", "1")  # 1 = R15
    for scale_name, scale_val in mapping.r15_scales.items():
        nv = ET.SubElement(hum_el, "Item", {"class": "NumberValue", "referent": next_ref()})
        nvp = ET.SubElement(nv, "Properties")
        _add_prop(nvp, "string", "Name", scale_name)
        _add_prop(nvp, "double", "Value", f"{scale_val:.4f}")

    # BodyColors
    bc_el = ET.SubElement(model_el, "Item", {"class": "BodyColors", "referent": next_ref()})
    bc_props = ET.SubElement(bc_el, "Properties")
    _add_prop(bc_props, "string", "Name", "Body Colors")
    _add_color3_float(bc_props, "HeadColor3", mapping.body_colors_rgb["HeadColor3"])
    _add_color3_float(bc_props, "LeftArmColor3", mapping.body_colors_rgb["LeftArmColor3"])
    _add_color3_float(bc_props, "RightArmColor3", mapping.body_colors_rgb["RightArmColor3"])
    _add_color3_float(bc_props, "TorsoColor3", mapping.body_colors_rgb["UpperTorsoColor3"])
    _add_color3_float(bc_props, "LeftLegColor3", mapping.body_colors_rgb["LeftLegColor3"])
    _add_color3_float(bc_props, "RightLegColor3", mapping.body_colors_rgb["RightLegColor3"])

    # Shirt & Pants
    shirt_el = ET.SubElement(model_el, "Item", {"class": "Shirt", "referent": next_ref()})
    sp = ET.SubElement(shirt_el, "Properties")
    _add_prop(sp, "string", "Name", "Shirt")
    _add_prop(sp, "Content", "ShirtTemplate", "shirt_template.png")

    pants_el = ET.SubElement(model_el, "Item", {"class": "Pants", "referent": next_ref()})
    pp = ET.SubElement(pants_el, "Properties")
    _add_prop(pp, "string", "Name", "Pants")
    _add_prop(pp, "Content", "PantsTemplate", "pants_template.png")

    # Compute world positions for parts from Root at (0, 3.0, 0)
    world_pos: dict[str, tuple[float, float, float]] = {"HumanoidRootPart": (0.0, 3.0 * hs, 0.0)}
    for _, parent_name, child_name, c0, c1 in _R15_JOINTS:
        px, py, pz = world_pos[parent_name]
        world_pos[child_name] = (
            px + (c0[0] - c1[0]) * ws,
            py + (c0[1] - c1[1]) * hs,
            pz + (c0[2] - c1[2]) * ds,
        )

    part_refs: dict[str, str] = {}
    part_els: dict[str, ET.Element] = {}

    def _part_color(pname: str) -> list[int]:
        if pname == "Head":
            return mapping.body_colors_rgb["HeadColor3"]
        if "Arm" in pname or "Hand" in pname:
            return mapping.body_colors_rgb["LeftArmColor3"]
        if pname == "UpperTorso":
            return mapping.body_colors_rgb["UpperTorsoColor3"]
        if pname == "LowerTorso" or "Leg" in pname or "Foot" in pname:
            return mapping.body_colors_rgb["LowerTorsoColor3"]
        return [163, 162, 165]

    for pname, base_sz in _BASE_PART_SIZES.items():
        pref = next_ref()
        part_refs[pname] = pref
        pel = ET.SubElement(model_el, "Item", {"class": "Part", "referent": pref})
        part_els[pname] = pel
        pprops = ET.SubElement(pel, "Properties")
        _add_prop(pprops, "string", "Name", pname)
        _add_prop(pprops, "Color3uint8", "Color3uint8", _color3_uint8(_part_color(pname)))
        wx, wy, wz = world_pos[pname]
        _add_cframe(pprops, "CFrame", wx, wy, wz)
        _add_vector3(pprops, "size", base_sz[0] * ws, base_sz[1] * hs, base_sz[2] * ds)
        if pname == "HumanoidRootPart":
            _add_prop(pprops, "float", "Transparency", "1")
            _add_prop(pprops, "bool", "CanCollide", "false")

    # Set Model PrimaryPart to HumanoidRootPart
    _add_prop(model_props, "Ref", "PrimaryPart", part_refs["HumanoidRootPart"])

    # Add standard Attachments on Head & Root
    for pname, att_name, off in (
        ("HumanoidRootPart", "RootRigAttachment", (0.0, -0.2 * hs, 0.0)),
        ("Head", "HairAttachment", (0.0, 0.6 * hs, 0.0)),
        ("Head", "HatAttachment", (0.0, 0.65 * hs, 0.0)),
        ("Head", "FaceFrontAttachment", (0.0, 0.0, -0.6 * ds)),
        ("UpperTorso", "NeckRigAttachment", (0.0, 0.8 * hs, 0.0)),
        ("LowerTorso", "WaistRigAttachment", (0.0, 0.2 * hs, 0.0)),
    ):
        att = ET.SubElement(part_els[pname], "Item", {"class": "Attachment", "referent": next_ref()})
        ap = ET.SubElement(att, "Properties")
        _add_prop(ap, "string", "Name", att_name)
        _add_cframe(ap, "CFrame", off[0], off[1], off[2])

    # Add all 15 Motor6D joints on child parts
    for jname, parent_name, child_name, c0, c1 in _R15_JOINTS:
        m6d = ET.SubElement(part_els[child_name], "Item", {"class": "Motor6D", "referent": next_ref()})
        mp = ET.SubElement(m6d, "Properties")
        _add_prop(mp, "string", "Name", jname)
        _add_prop(mp, "Ref", "Part0", part_refs[parent_name])
        _add_prop(mp, "Ref", "Part1", part_refs[child_name])
        _add_cframe(mp, "C0", c0[0] * ws, c0[1] * hs, c0[2] * ds)
        _add_cframe(mp, "C1", c1[0] * ws, c1[1] * hs, c1[2] * ds)

    # Add Hair Accessory
    hair_rgb = mapping.hair_accessory_spec.get("rgb") or [60, 50, 55]
    _add_accessory(
        model_el=model_el,
        next_ref=next_ref,
        head_ref=part_refs["Head"],
        acc_name="HairAccessory",
        att_name="HairAttachment",
        color_rgb=hair_rgb,
        pos=world_pos["Head"],
        size=(1.35 * ws, 0.75 * hs, 1.35 * ds),
        y_offset=0.35 * hs,
    )

    # Add Headwear Accessory if detected
    if mapping.headwear_accessory_spec and mapping.headwear_accessory_spec.get("rgb"):
        _add_accessory(
            model_el=model_el,
            next_ref=next_ref,
            head_ref=part_refs["Head"],
            acc_name="HeadwearAccessory",
            att_name="HatAttachment",
            color_rgb=mapping.headwear_accessory_spec["rgb"],
            pos=world_pos["Head"],
            size=(1.55 * ws, 0.45 * hs, 1.55 * ds),
            y_offset=0.68 * hs,
        )

    tree = ET.ElementTree(root)
    ET.indent(tree, space="  ")
    tree.write(out_path, encoding="utf-8", xml_declaration=True)
    logger.info("Generated Roblox R15 .rbxmx at %s", out_path)
    return out_path


def _add_accessory(
    model_el: ET.Element,
    next_ref,
    head_ref: str,
    acc_name: str,
    att_name: str,
    color_rgb: list[int],
    pos: tuple[float, float, float],
    size: tuple[float, float, float],
    y_offset: float,
) -> None:
    acc = ET.SubElement(model_el, "Item", {"class": "Accessory", "referent": next_ref()})
    ap = ET.SubElement(acc, "Properties")
    _add_prop(ap, "string", "Name", acc_name)

    handle_ref = next_ref()
    handle = ET.SubElement(acc, "Item", {"class": "Part", "referent": handle_ref})
    hp = ET.SubElement(handle, "Properties")
    _add_prop(hp, "string", "Name", "Handle")
    _add_prop(hp, "Color3uint8", "Color3uint8", _color3_uint8(color_rgb))
    _add_prop(hp, "bool", "CanCollide", "false")
    _add_cframe(hp, "CFrame", pos[0], pos[1] + y_offset, pos[2])
    _add_vector3(hp, "size", size[0], size[1], size[2])

    att = ET.SubElement(handle, "Item", {"class": "Attachment", "referent": next_ref()})
    atp = ET.SubElement(att, "Properties")
    _add_prop(atp, "string", "Name", att_name)
    _add_cframe(atp, "CFrame", 0.0, -y_offset, 0.0)

    weld = ET.SubElement(handle, "Item", {"class": "Weld", "referent": next_ref()})
    wp = ET.SubElement(weld, "Properties")
    _add_prop(wp, "string", "Name", "AccessoryWeld")
    _add_prop(wp, "Ref", "Part0", handle_ref)
    _add_prop(wp, "Ref", "Part1", head_ref)
    _add_cframe(wp, "C0", 0.0, -y_offset, 0.0)
    _add_cframe(wp, "C1", 0.0, 0.0, 0.0)


def validate_rbxmx(rbxmx_path: Path) -> R15ValidationResult:
    """Validate that an .rbxmx file contains a complete, connected, animatable R15 rig."""
    errors: list[str] = []
    if not rbxmx_path.exists():
        return R15ValidationResult(
            valid=False,
            parts_count=0,
            motor6d_count=0,
            attachments_count=0,
            has_humanoid_r15=False,
            missing_parts=REQUIRED_R15_PARTS,
            missing_joints=REQUIRED_R15_JOINTS,
            errors=[f"File not found: {rbxmx_path}"],
        )

    tree = ET.parse(rbxmx_path)
    root = tree.getroot()

    part_refs: dict[str, str] = {}
    has_humanoid_r15 = False
    motor6ds: dict[str, tuple[str, str]] = {}
    attachments_count = 0

    for item in root.iter("Item"):
        cls = item.attrib.get("class")
        ref = item.attrib.get("referent", "")
        props = item.find("Properties")
        name_el = props.find("string[@name='Name']") if props is not None else None
        name = name_el.text if name_el is not None and name_el.text else ""

        if cls == "Part" and name in REQUIRED_R15_PARTS:
            part_refs[ref] = name
        elif cls == "Humanoid":
            rt_el = props.find("token[@name='RigType']") if props is not None else None
            if rt_el is not None and rt_el.text == "1":
                has_humanoid_r15 = True
        elif cls == "Motor6D" and props is not None:
            p0 = props.find("Ref[@name='Part0']")
            p1 = props.find("Ref[@name='Part1']")
            motor6ds[name] = (
                p0.text if p0 is not None and p0.text else "",
                p1.text if p1 is not None and p1.text else "",
            )
        elif cls == "Attachment":
            attachments_count += 1

    found_part_names = set(part_refs.values())
    missing_parts = [p for p in REQUIRED_R15_PARTS if p not in found_part_names]
    missing_joints = [j for j in REQUIRED_R15_JOINTS if j not in motor6ds]

    broken_joints: list[str] = []
    for jname, exp_p0, exp_p1, _, _ in _R15_JOINTS:
        if jname in motor6ds:
            r0, r1 = motor6ds[jname]
            if part_refs.get(r0) != exp_p0 or part_refs.get(r1) != exp_p1:
                broken_joints.append(jname)

    if not has_humanoid_r15:
        errors.append("Missing Humanoid with RigType=1 (R15).")
    if missing_parts:
        errors.append(f"Missing R15 parts: {missing_parts}")
    if missing_joints:
        errors.append(f"Missing Motor6D joints: {missing_joints}")
    if broken_joints:
        errors.append(f"Broken Motor6D Part0/Part1 links: {broken_joints}")

    valid = len(errors) == 0
    return R15ValidationResult(
        valid=valid,
        parts_count=len(found_part_names),
        motor6d_count=len(motor6ds),
        attachments_count=attachments_count,
        has_humanoid_r15=has_humanoid_r15,
        missing_parts=missing_parts,
        missing_joints=missing_joints,
        broken_joints=broken_joints,
        errors=errors,
    )
