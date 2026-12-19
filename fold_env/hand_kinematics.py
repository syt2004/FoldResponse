"""Official fixed-merged hand forward kinematics for scripted grasp planning."""

import json
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation


class HandKinematics:
    def __init__(self, source):
        source = Path(source)
        self.meta = json.loads(source.with_suffix(".json").read_text())
        self.data = dict(np.load(source.with_suffix(".npz")))
        self.joints = self.meta["joints"]
        self.rest = np.array(
            [self.data[f"body{i}_transform"] for i in range(len(self.meta["bodies"]))]
        )
        self.relative = [
            np.linalg.solve(self.rest[j["parent"]], self.rest[j["child"]])
            for j in self.joints
        ]
        self.axes = [
            self.rest[j["child"], :3, :3].T @ np.array(j["axis_world"])
            for j in self.joints
        ]
        self.lower = np.array([j["lower"] for j in self.joints])
        self.upper = np.array([j["upper"] for j in self.joints])

    def fk(self, angles, base):
        if getattr(self, '_batch_joint_rotations', False):
            return self._batched_fk(angles, base)
        poses = np.empty_like(self.rest)
        poses[self.meta["root_body"]] = base @ self.rest[self.meta["root_body"]]
        for q, j, relative, axis in zip(
            angles, self.joints, self.relative, self.axes, strict=True
        ):
            rotation = np.eye(4)
            rotation[:3, :3] = Rotation.from_rotvec(q * axis).as_matrix()
            poses[j["child"]] = poses[j["parent"]] @ relative @ rotation
        return poses

    def _batched_fk(self, angles, base):
        """Batch rotvec conversion, retaining the exact FK matrix product order."""
        rotations = np.repeat(np.eye(4)[None], len(self.joints), axis=0)
        rotations[:, :3, :3] = Rotation.from_rotvec(
            np.asarray(angles, dtype=float)[:, None] * np.asarray(self.axes)
        ).as_matrix()
        poses = np.empty_like(self.rest)
        root = self.meta['root_body']
        poses[root] = base @ self.rest[root]
        for j, relative, rotation in zip(self.joints, self.relative, rotations, strict=True):
            poses[j['child']] = poses[j['parent']] @ relative @ rotation
        return poses

    def pad_marker(self, finger):
        """Actual extreme pad surface vertex; normal is the local pad -Z axis.

        This gives an IK contact candidate, not a collision-free grasp guarantee.
        """
        import trimesh

        root = ET.parse(self.meta["source"]).getroot()
        links = {l.get("name"): l for l in root.findall("link")}
        body_index = next(
            i
            for i, b in enumerate(self.meta["bodies"])
            if b["name"].endswith(f"_{finger}_DP")
        )
        body = self.meta["bodies"][body_index]
        pad = next(n for n in body["members"] if n.endswith(f"_{finger}_elastomer"))
        joint = next(
            j for j in root.findall("joint") if j.find("child").get("link") == pad
        )
        if (
            joint.get("type") != "fixed"
            or joint.find("parent").get("link") != body["name"]
        ):
            raise RuntimeError("Unexpected pad attachment")
        origin = joint.find("origin")
        tf = np.eye(4)
        tf[:3, :3] = Rotation.from_euler(
            "xyz", np.fromstring(origin.get("rpy", "0 0 0"), sep=" ")
        ).as_matrix()
        tf[:3, 3] = np.fromstring(origin.get("xyz", "0 0 0"), sep=" ")
        collision = links[pad].find("collision")
        co = collision.find("origin")
        if co is not None and (
            np.any(np.fromstring(co.get("xyz", "0 0 0"), sep=" "))
            or np.any(np.fromstring(co.get("rpy", "0 0 0"), sep=" "))
        ):
            raise RuntimeError(
                "Nonzero pad collision origin requires explicit transform"
            )
        filename = collision.find("geometry/mesh").get("filename")
        path = Path(self.meta["source"]).parent.parent / filename.removeprefix(
            "package://"
        )
        mesh = trimesh.load(path, force="mesh")
        point = np.asarray(mesh.vertices)[np.argmin(np.asarray(mesh.vertices)[:, 2])]
        return (
            body_index,
            (tf @ np.r_[point, 1])[:3],
            tf[:3, :3] @ np.array([0.0, 0.0, -1.0]),
        )
