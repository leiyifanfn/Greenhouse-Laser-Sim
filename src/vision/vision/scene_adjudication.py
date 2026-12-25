'Conservative simulation-only environment first-surface and frozen dose rules.'
from pathlib import Path
from types import MappingProxyType
import hashlib
import math
import xml.etree.ElementTree as ET
import numpy as np
import trimesh
from .beam_mesh import sdf_pose

def freeze_dose(bodies, coefficient, use_mass_model, fixed_threshold):
    if not all(math.isfinite(x) and x > 0 for x in (coefficient, fixed_threshold)):
        raise ValueError('invalid dose configuration')
    rows = {}
    for pid, mesh in bodies.meshes.items():
        length = float(np.max(mesh.extents))
        threshold = coefficient * length ** 3 if use_mass_model else fixed_threshold
        if not math.isfinite(threshold) or threshold <= 0:
            raise ValueError('invalid fixed target geometry/dose')
        rows[pid] = MappingProxyType(dict(length_m=length, threshold=threshold,
            length_basis='maximum_axis_aligned_extent_in_target_model_frame',
            threshold_basis='fixed_model_length_cubed' if use_mass_model else 'fixed_constant'))
    if not rows:
        raise ValueError('empty target properties')
    return MappingProxyType(rows)

def unoccluded_hit(target_hit, environment_hit, tie_tolerance_m=1e-9):
    if not math.isfinite(tie_tolerance_m) or tie_tolerance_m < 0:
        raise ValueError('invalid intersection tolerance')
    for hit in (target_hit, environment_hit):
        if hit is not None and (not math.isfinite(hit['distance_m']) or hit['distance_m'] < 0):
            raise ValueError('invalid intersection')
    if target_hit is None:
        return None
    if environment_hit is not None and environment_hit['distance_m'] <= target_hit['distance_m'] + tie_tolerance_m:
        return None
    return target_hit

class StaticEnvironment:
    'Cache rigid SDF visuals; require runtime model identity and pose agreement.'
    def __init__(self, world_file, prefix='pest'):
        path = Path(world_file).resolve(strict=True)
        root = ET.parse(path).getroot().find('world')
        if root is None or root.find('include') is not None:
            raise ValueError('unresolved world/include')
        self.models, self.pieces, self.assets = {}, [], []
        self.target_names = set()
        cache = {}
        self.world_sha256 = hashlib.sha256(path.read_bytes()).hexdigest()
        for model in root.findall('model'):
            name = model.get('name', '')
            if name.startswith(prefix) and name[len(prefix):].isdigit():
                self.target_names.add(name)
                continue
            if (not name or name in self.models or model.findtext('static', 'false').lower() not in ('true', '1')
                    or any(model.find(tag) is not None for tag in ('joint', 'model', 'include'))):
                raise ValueError('unsupported environment model: ' + name)
            M = sdf_pose(model)
            self.models[name] = M
            count = 0
            for link in model.findall('link'):
                for visual in link.findall('visual'):
                    g = visual.find('geometry')
                    if g is None or len(g) != 1:
                        raise ValueError('missing/ambiguous visual geometry')
                    key = ET.tostring(g)
                    if key not in cache:
                        shape = g[0]
                        if shape.tag == 'mesh':
                            if shape.find('submesh') is not None:
                                raise ValueError('submesh unsupported')
                            uri = shape.findtext('uri', '').removeprefix('file://')
                            if not uri or '://' in uri:
                                raise ValueError('unresolved environment mesh URI')
                            asset = Path(uri)
                            if not asset.is_absolute():
                                asset = path.parent / asset
                            asset = asset.resolve(strict=True)
                            scale = np.fromstring(shape.findtext('scale', '1 1 1'), sep=' ')
                            if len(scale) != 3 or not np.isfinite(scale).all() or (scale <= 0).any():
                                raise ValueError('invalid visual scale')
                            mesh = trimesh.load(str(asset), force='mesh', process=False)
                            mesh.apply_scale(scale)
                            self.assets.append(dict(path=str(asset), sha256=hashlib.sha256(asset.read_bytes()).hexdigest()))
                        elif shape.tag == 'box':
                            size = np.fromstring(shape.findtext('size', ''), sep=' ')
                            if len(size) != 3 or not np.isfinite(size).all() or (size <= 0).any():
                                raise ValueError('invalid box')
                            mesh = trimesh.creation.box(extents=size)
                        elif shape.tag == 'plane':
                            size = np.fromstring(shape.findtext('size', ''), sep=' ')
                            normal = np.fromstring(shape.findtext('normal', '0 0 1'), sep=' ')
                            if len(size) != 2 or not np.isfinite(size).all() or (size <= 0).any() or not np.array_equal(normal, [0, 0, 1]):
                                raise ValueError('unsupported plane')
                            x, y = size / 2
                            mesh = trimesh.Trimesh(vertices=[[-x,-y,0],[x,-y,0],[x,y,0],[-x,y,0]], faces=[[0,1,2],[0,2,3]], process=False)
                        else:
                            raise ValueError('unsupported environment shape: ' + shape.tag)
                        if not len(mesh.faces) or not np.isfinite(mesh.vertices).all():
                            raise ValueError('invalid environment mesh')
                        cache[key] = mesh
                    transform = M @ sdf_pose(link) @ sdf_pose(visual)
                    self.pieces.append((name, cache[key], np.linalg.inv(transform)))
                    count += 1
            if not count:
                raise ValueError('environment model without registered visual: ' + name)

    def verify_models(self, poses):
        unknown = set(poses) - set(self.models) - self.target_names
        missing = set(self.models) - set(poses)
        if unknown or missing:
            raise ValueError('environment scope mismatch: unknown=' + str(sorted(unknown)) + ', missing=' + str(sorted(missing)))
        for name, reference in self.models.items():
            pose = np.asarray(poses[name])
            if pose.shape != (4, 4) or not np.isfinite(pose).all() or not np.allclose(pose, reference, atol=1e-6, rtol=0):
                raise ValueError('static environment moved: ' + name)

    def first_hit(self, origin, direction, reach):
        origin, direction = np.asarray(origin, float), np.asarray(direction, float)
        if (origin.shape != (3,) or direction.shape != (3,) or not np.isfinite(origin).all()
                or not np.isfinite(direction).all() or np.linalg.norm(direction) < 1e-12
                or not math.isfinite(reach) or reach <= 0):
            raise ValueError('invalid beam')
        direction = direction / np.linalg.norm(direction)
        best = None
        for name, mesh, inverse in self.pieces:
            o = inverse[:3, :3] @ origin + inverse[:3, 3]
            d = inverse[:3, :3] @ direction
            segment = np.stack([o, o + reach * d])
            if (segment.max(axis=0) < mesh.bounds[0]).any() or (segment.min(axis=0) > mesh.bounds[1]).any():
                continue
            if mesh.is_watertight and mesh.contains([o])[0]:
                distance = 0.
            else:
                hits, _, _ = mesh.ray.intersects_location([o], [d], multiple_hits=True)
                if not len(hits):
                    continue
                distances = (hits - o) @ d
                valid = distances[(distances >= 0) & (distances <= reach)]
                if not len(valid):
                    continue
                distance = float(valid.min())
            if best is None or distance < best['distance_m']:
                best = dict(model=name, distance_m=distance,
                            point_world_m=(origin + distance * direction).tolist())
        return best
