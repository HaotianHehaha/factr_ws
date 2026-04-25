#!/usr/bin/env python3
"""Update link masses in factr_teleop_franka_new.urdf and scale inertias.

Edit LINK_MASSES_KG below, then run:
  python3 scripts/update_franka_new_urdf_masses.py

By default this script writes a new file next to the input URDF:
  factr_teleop_franka_new_mass_updated.urdf

If you want to overwrite the input file, set OUTPUT_URDF = TARGET_URDF.
"""

from __future__ import annotations

from pathlib import Path
import xml.etree.ElementTree as ET


SCRIPT_DIR = Path(__file__).resolve().parent
URDF_DIR = SCRIPT_DIR.parent / "src" / "factr_teleop" / "urdf"
TARGET_URDF = URDF_DIR / "factr_teleop_franka_new.urdf"
OUTPUT_URDF = URDF_DIR / "factr_teleop_franka_new_mass_updated.urdf"

# Manually edit these masses in kg.
LINK_MASSES_KG = {
    "link_1": 0.115,
    "link_2": 0.042,
    "link_3": 0.113,
    "link_4": 0.051,
    "link_5": 0.048,
    "link_6": 0.035,
    "link_7": 0.051,
}

INERTIA_KEYS = ("ixx", "ixy", "ixz", "iyy", "iyz", "izz")


def format_float(value: float) -> str:
    return f"{value:.12g}"


def find_required(parent: ET.Element, tag: str) -> ET.Element:
    child = parent.find(tag)
    if child is None:
        raise ValueError(f"Missing <{tag}> under <{parent.tag}>")
    return child


def main() -> int:
    parser = ET.XMLParser(target=ET.TreeBuilder(insert_comments=True))
    tree = ET.parse(TARGET_URDF, parser=parser)
    root = tree.getroot()

    for link_name, new_mass in LINK_MASSES_KG.items():
        if new_mass <= 0.0:
            raise ValueError(f"{link_name}: new mass must be > 0, got {new_mass}")

        link = root.find(f"./link[@name='{link_name}']")
        if link is None:
            raise ValueError(f"Link not found in URDF: {link_name}")

        inertial = find_required(link, "inertial")
        mass_elem = find_required(inertial, "mass")
        inertia_elem = find_required(inertial, "inertia")

        old_mass = float(mass_elem.attrib["value"])
        if old_mass <= 0.0:
            raise ValueError(f"{link_name}: original mass must be > 0, got {old_mass}")

        scale = new_mass / old_mass

        mass_elem.set("value", format_float(new_mass))
        for key in INERTIA_KEYS:
            old_value = float(inertia_elem.attrib[key])
            inertia_elem.set(key, format_float(old_value * scale))

        print(
            f"{link_name}: mass {old_mass:.9g} -> {new_mass:.9g}, "
            f"inertia scale factor = {scale:.9g}"
        )

    ET.indent(tree, space="  ")
    tree.write(OUTPUT_URDF, encoding="utf-8", xml_declaration=True)
    print(f"\nWrote updated URDF to: {OUTPUT_URDF}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
