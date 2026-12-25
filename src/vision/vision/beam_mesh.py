"""Finite centerline intersections with SDF visual meshes (metres)."""

from pathlib import Path
import hashlib
import xml.etree.ElementTree as ET

import numpy as np
import trimesh

def pose_matrices(positions, quaternions):
    """Batch equivalent of pose_matrix for model-state callbacks (xyzw)."""
    p = np.asarray(positions, dtype=float)
    q = np.asarray(quaternions, dtype=float)
    if p.size == 0 and q.size == 0:
        return np.empty((0, 4, 4))
    if p.ndim != 2 or p.shape[1] != 3 or not np.isfinite(p).all():
        raise ValueError('invalid position')
    if q.shape != (len(p), 4) or not np.isfinite(q).all():
        raise ValueError('invalid quaternion')
    norms = np.linalg.norm(q, axis=1)
    if (norms < 1e-12).any():
        raise ValueError('invalid quaternion')
    matrices = trimesh.transformations.quaternion_matrix(
        q[:, [3, 0, 1, 2]]).reshape((-1, 4, 4))
    matrices[:, :3, 3] = p
    return matrices

def pose_matrix(position, quaternion):
    q = np.asarray(quaternion, dtype=float)
    if q.shape != (4,) or not np.isfinite(q).all() or np.linalg.norm(q) < 1e-12:
        raise ValueError('invalid quaternion')
    matrix = trimesh.transformations.quaternion_matrix(q[[3, 0, 1, 2]])
    matrix[:3, 3] = position
    if not np.isfinite(matrix).all():
        raise ValueError('invalid position')
    return matrix

def fired_target_snapshot(fire_anchor, alive, body_poses):
    """Return the commanded target's model pose for offline-only diagnostics."""
    candidates = sorted(set(fire_anchor).intersection(alive))
    evidence = {'aim_target_candidates': candidates, 'aim_target_id': None}
    if len(candidates) != 1:
        return evidence
    pid = candidates[0]
    evidence['aim_target_id'] = pid
    evidence['aim_anchor_world_m'] = list(fire_anchor[pid])
    pose = body_poses.get(pid)
    evidence['aim_model_pose_world'] = pose.tolist() if pose is not None else None
    return evidence

def sdf_pose(element):
    pose = element.find('pose')
    if pose is None:
        return np.eye(4)
    if pose.get('relative_to') or pose.get('degrees', 'false') != 'false':
        raise ValueError('unsupported SDF pose frame/units')
    values = np.fromstring(pose.text or '', sep=' ')
    if len(values) != 6 or not np.isfinite(values).all():
        raise ValueError('invalid SDF pose')
    matrix = trimesh.transformations.euler_matrix(*values[3:])
    matrix[:3, 3] = values[:3]
    return matrix

class BodyMeshes:
    def __init__(self, world_file, prefix='pest'):
        path = Path(world_file).resolve(strict=True)
        self.meshes = {}
        self.evidence = {}
        root = ET.parse(path).getroot()
        for model in root.findall('./world/model'):
            name = model.get('name', '')
            if not name.startswith(prefix) or not name[len(prefix):].isdigit():
                continue
            pid = int(name[len(prefix):])
            pieces, evidence = [], []
            if model.find('joint') is not None or model.find('model') is not None:
                raise ValueError('articulated/nested target models unsupported')
            for link in model.findall('link'):
                for visual in link.findall('visual'):
                    mesh = visual.find('geometry/mesh')
                    if mesh is None or mesh.find('submesh') is not None:
                        raise ValueError('target requires complete visual mesh geometry')
                    uri = mesh.findtext('uri', '')
                    if uri.startswith('file://'):
                        uri = uri[7:]
                    elif '://' in uri:
                        raise ValueError('unresolved mesh URI: ' + uri)
                    mesh_path = Path(uri)
                    if not mesh_path.is_absolute():
                        mesh_path = path.parent / mesh_path
                    mesh_path = mesh_path.resolve(strict=True)
                    scale = np.fromstring(mesh.findtext('scale', '1 1 1'), sep=' ')
                    if len(scale) != 3 or not np.isfinite(scale).all() or (scale <= 0).any():
                        raise ValueError('invalid mesh scale')
                    body = trimesh.load(str(mesh_path), force='mesh', process=False)
                    if not isinstance(body, trimesh.Trimesh) or not len(body.faces):
                        raise ValueError('empty target mesh')
                    body.apply_scale(scale)
                    body.apply_transform(sdf_pose(link) @ sdf_pose(visual))
                    pieces.append(body)
                    evidence.append(dict(path=str(mesh_path), scale=scale.tolist(),
                                         sha256=hashlib.sha256(mesh_path.read_bytes()).hexdigest()))
            if not pieces:
                raise ValueError('no target visual meshes: ' + name)
            self.meshes[pid] = trimesh.util.concatenate(pieces)
            self.evidence[pid] = evidence
        if not self.meshes:
            raise ValueError('world contains no target meshes')

    def first_hit(self, origin, direction, reach, poses):
        origin = np.asarray(origin, dtype=float)
        direction = np.asarray(direction, dtype=float)
        if (origin.shape != (3,) or direction.shape != (3,) or
                not np.isfinite(origin).all() or not np.isfinite(direction).all() or
                not np.isfinite(reach) or reach <= 0 or np.linalg.norm(direction) < 1e-12):
            raise ValueError('invalid beam')
        direction = direction / np.linalg.norm(direction)
        best = None
        for pid, matrix in poses.items():
            body = self.meshes.get(pid)
            if body is None:
                raise ValueError('unregistered target geometry: ' + str(pid))
            inverse = np.linalg.inv(matrix)
            local_origin = inverse[:3, :3] @ origin + inverse[:3, 3]
            local_direction = inverse[:3, :3] @ direction
            locations, _, _ = body.ray.intersects_location(
                [local_origin], [local_direction], multiple_hits=True)
            for point in locations:
                distance = float(np.dot(point - local_origin, local_direction))
                if 0 <= distance <= reach and (best is None or distance < best['distance_m']):
                    best = dict(target_id=pid, distance_m=distance,
                                point_world_m=(origin + distance * direction).tolist())
        return best
