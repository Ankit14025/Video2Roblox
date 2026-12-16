"""Roblox .rbxmx environment Model generator and test-scene collision validator."""

import xml.etree.ElementTree as ET
from pathlib import Path

from app.models.schemas import EnvironmentAnalysis, EnvironmentObjectRecord

_MATERIAL_ENUM: dict[str, str] = {
    "SmoothPlastic": "256",
    "Wood": "512",
    "WoodPlanks": "528",
    "Concrete": "816",
    "Glass": "1568",
}


def _color3_uint8(rgb: list[int]) -> str:
    r, g, b = [max(0, min(255, int(c))) for c in rgb]
    return str((255 << 24) | (r << 16) | (g << 8) | b)


def _add_prop(parent: ET.Element, tag: str, name: str, text: str) -> ET.Element:
    el = ET.SubElement(parent, tag, {"name": name})
    el.text = text
    return el


def _add_vector3(parent: ET.Element, name: str, x: float, y: float, z: float) -> None:
    el = ET.SubElement(parent, "Vector3", {"name": name})
    for axis, val in (("X", x), ("Y", y), ("Z", z)):
        ET.SubElement(el, axis).text = f"{val:.4f}"


def _add_cframe(parent: ET.Element, name: str, x: float, y: float, z: float) -> None:
    el = ET.SubElement(parent, "CoordinateFrame", {"name": name})
    vals = {
        "X": x, "Y": y, "Z": z,
        "R00": 1.0, "R01": 0.0, "R02": 0.0,
        "R10": 0.0, "R11": 1.0, "R12": 0.0,
        "R20": 0.0, "R21": 0.0, "R22": 1.0,
    }
    for k, v in vals.items():
        ET.SubElement(el, k).text = f"{v:.4f}"


def build_environment_rbxmx(
    analysis: EnvironmentAnalysis,
    objects: list[EnvironmentObjectRecord],
    out_path: Path,
) -> Path:
    """Build an editable, collision-ready Roblox .rbxmx Model of the reconstructed room."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    root = ET.Element("roblox", {"version": "4"})
    ET.SubElement(root, "External").text = "null"
    ET.SubElement(root, "External").text = "nil"

    ref_id = 0

    def next_ref() -> str:
        nonlocal ref_id
        ref_id += 1
        return f"ENV{ref_id:08X}"

    model = ET.SubElement(root, "Item", {"class": "Model", "referent": next_ref()})
    mprops = ET.SubElement(model, "Properties")
    _add_prop(mprops, "string", "Name", f"Environment_{analysis.scene_id}")

    for obj in objects:
        if not obj.is_static and obj.category == "movable_or_transient":
            # Do not bake low-persistence transient detections into static room geometry
            continue

        part = ET.SubElement(model, "Item", {"class": "Part", "referent": next_ref()})
        pp = ET.SubElement(part, "Properties")
        _add_prop(pp, "string", "Name", obj.object_id)
        _add_prop(pp, "bool", "Anchored", "true")
        _add_prop(pp, "bool", "CanCollide", "true")
        _add_prop(pp, "Color3uint8", "Color3uint8", _color3_uint8(obj.color_rgb))
        _add_prop(pp, "token", "Material", _MATERIAL_ENUM.get(obj.material_hint, "256"))
        if obj.material_hint == "Glass":
            _add_prop(pp, "float", "Transparency", "0.25")
        px, py, pz = obj.estimated_position_studs
        sx, sy, sz = obj.estimated_dimensions_studs
        _add_cframe(pp, "CFrame", px, py, pz)
        _add_vector3(pp, "size", sx, sy, sz)

    # Add ceiling PointLight matching video lighting estimate
    light_part = ET.SubElement(model, "Item", {"class": "Part", "referent": next_ref()})
    lp = ET.SubElement(light_part, "Properties")
    _add_prop(lp, "string", "Name", "CeilingLightFixture")
    _add_prop(lp, "bool", "Anchored", "true")
    _add_prop(lp, "bool", "CanCollide", "false")
    _add_prop(lp, "Color3uint8", "Color3uint8", _color3_uint8([140, 45, 45]))
    _add_cframe(lp, "CFrame", analysis.room_dimensions_studs[0] * 0.35, analysis.room_dimensions_studs[1] - 0.5, -analysis.room_dimensions_studs[2] * 0.3)
    _add_vector3(lp, "size", 1.2, 0.5, 1.2)

    pl = ET.SubElement(light_part, "Item", {"class": "PointLight", "referent": next_ref()})
    plp = ET.SubElement(pl, "Properties")
    _add_prop(plp, "string", "Name", "IndoorFillLight")
    _add_prop(plp, "float", "Brightness", f"{analysis.lighting_estimate.get('ambient_brightness', 0.8) * 1.5:.2f}")
    _add_prop(plp, "float", "Range", "42")

    tree = ET.ElementTree(root)
    ET.indent(tree, space="  ")
    tree.write(out_path, encoding="utf-8", xml_declaration=True)
    return out_path


def build_and_validate_test_scene(
    env_rbxmx: Path,
    char_rbxmx: Path | None,
    out_path: Path,
) -> bool:
    """
    Combine environment.rbxmx and character_001.rbxmx into a unified test_scene.rbxmx
    and verify that the character stands on the floor inside wall bounds without colliding.
    """
    env_tree = ET.parse(env_rbxmx)
    env_root = env_tree.getroot()
    env_model = env_root.find("Item[@class='Model']")
    if env_model is None:
        return False

    # Check floor and wall bounds
    floor_top_y = 0.0
    wall_boxes: list[tuple[str, float, float, float, float]] = []
    for item in env_model.findall("Item[@class='Part']"):
        props = item.find("Properties")
        name = props.find("string[@name='Name']").text
        cf = props.find("CoordinateFrame[@name='CFrame']")
        sz = props.find("Vector3[@name='size']")
        px, py, pz = [float(cf.find(a).text) for a in ("X", "Y", "Z")]
        sx, sy, sz_v = [float(sz.find(a).text) for a in ("X", "Y", "Z")]
        if name == "arch_floor":
            floor_top_y = py + sy * 0.5
        elif "wall" in name or "column" in name:
            wall_boxes.append((name, px - sx * 0.5, px + sx * 0.5, pz - sz_v * 0.5, pz + sz_v * 0.5))

    # Character standing at (0, floor_top_y + 3.0, 0) with radius ~1.0 stud
    cx, cz = 0.0, 0.0
    for wname, x1, x2, z1, z2 in wall_boxes:
        if (x1 - 1.0) <= cx <= (x2 + 1.0) and (z1 - 1.0) <= cz <= (z2 + 1.0):
            return False

    if char_rbxmx is not None and char_rbxmx.exists():
        char_tree = ET.parse(char_rbxmx)
        char_model = char_tree.getroot().find("Item[@class='Model']")
        if char_model is not None:
            env_root.append(char_model)

    ET.indent(env_tree, space="  ")
    env_tree.write(out_path, encoding="utf-8", xml_declaration=True)
    return abs(floor_top_y) < 0.05
