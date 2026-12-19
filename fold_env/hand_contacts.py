"""Collision exclusions supplied by Sharpa alongside the official URDF."""

import hashlib
import xml.etree.ElementTree as ET
from pathlib import Path


def official_contact_exclusions(meta):
    source = Path(meta["source"]).with_suffix(".xml")
    content = source.read_bytes()
    names = {
        name: i for i, body in enumerate(meta["bodies"]) for name in body["members"]
    }
    pairs = set()
    for exclude in ET.fromstring(content).findall("./contact/exclude"):
        a, b = (names[exclude.attrib[key]] for key in ("body1", "body2"))
        # A merged body has no inter-body contact; proxies have no surface.
        if a == b or any(meta["bodies"][i]["meshless_proxy"] for i in (a, b)):
            continue
        pairs.add(tuple(sorted((a, b))))
    if not pairs:
        raise ValueError(f"No official contact exclusions in {source}")
    return sorted(pairs), {
        "source": str(source),
        "sha256": hashlib.sha256(content).hexdigest(),
    }
