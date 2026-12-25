'Same-source-time first-surface queries for a registered Gazebo model.'
import hashlib
import math
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
import trimesh
from .beam_mesh import sdf_pose

def rigid_transform(value):
    T=np.asarray(value,float)
    if (T.shape!=(4,4) or not np.isfinite(T).all() or
        not np.allclose(T[3],[0,0,0,1],atol=1e-10,rtol=0) or
        not np.allclose(T[:3,:3].T@T[:3,:3],np.eye(3),atol=1e-8,rtol=0) or
        not np.isclose(np.linalg.det(T[:3,:3]),1.,atol=1e-8,rtol=0)):
        raise ValueError('invalid rigid reference pose')
    return T

def primitive_hit(kind, size, o, d, reach):
    """Exact ideal SDF box/sphere/cylinder intersections; inside means blocked."""
    candidates=[]
    if kind=='box':
        half=np.asarray(size)/2
        if (np.abs(o)<=half).all():return 0.
        lo,hi=0.,reach
        for k in range(3):
            if abs(d[k])<1e-14:
                if abs(o[k])>half[k]:return None
            else:
                a,b=sorted(((-half[k]-o[k])/d[k],(half[k]-o[k])/d[k]))
                lo=max(lo,a);hi=min(hi,b)
        return float(lo) if lo<=hi else None
    radius=size[0]
    if kind=='sphere':
        if o@o<=radius**2:return 0.
        b=float(o@d);disc=b*b-float(o@o)+radius**2
        if disc>=0:candidates=[-b-math.sqrt(disc),-b+math.sqrt(disc)]
    elif kind=='cylinder':
        half=size[1]/2
        if o[:2]@o[:2]<=radius**2 and abs(o[2])<=half:return 0.
        a=float(d[:2]@d[:2]);b=float(o[:2]@d[:2]);c=float(o[:2]@o[:2])-radius**2
        disc=b*b-a*c
        if a>1e-28 and disc>=0:
            candidates.extend(t for t in ((-b-math.sqrt(disc))/a,(-b+math.sqrt(disc))/a) if abs(o[2]+t*d[2])<=half)
        if abs(d[2])>1e-14:
            for z in (-half,half):
                t=(z-o[2])/d[2];q=o[:2]+t*d[:2]
                if q@q<=radius**2:candidates.append(t)
    else:raise ValueError('unsupported analytic shape')
    candidates=[float(t) for t in candidates if 0<=t<=reach]
    return min(candidates) if candidates else None

class ArticulatedOcclusion:
    def __init__(self, model_sdf, *, resolve_asset=None):
        root=ET.fromstring(model_sdf)
        if root.tag=='sdf':root=root.find('model')
        if root is None or root.tag!='model' or not root.get('name'):
            raise ValueError('spawned model SDF required')
        if root.find('model') is not None or root.find('include') is not None:
            raise ValueError('nested/unresolved model geometry')
        self.name=root.get('name');self.geometry_sha256=hashlib.sha256(model_sdf.encode()).hexdigest()
        self.links=set();self.visuals=[];self.assets=[];self.evaluation_sensors=set()
        for link in root.findall('link'):
            name=self.name+'::'+link.get('name','')
            if not link.get('name') or name in self.links:raise ValueError('invalid link identity')
            self.links.add(name)
            for sensor in link.findall('sensor'):
                if sensor.get('name') in ('cameracolor','cameradepth'):
                    if sensor.find('pose') is not None and sensor.find('pose').get('relative_to'):raise ValueError('unresolved camera pose')
                    self.evaluation_sensors.add(self.name+'::sensor::'+sensor.get('name'))
            seen=set()
            for v in link.findall('visual'):
                label=v.get('name','')
                if not label or label in seen:raise ValueError('invalid visual identity')
                seen.add(label)
                geometry=v.find('geometry')
                if geometry is None or len(geometry)!=1:raise ValueError('ambiguous visual geometry')
                shape=geometry[0];kind=shape.tag;mesh=None;size=None
                if kind=='mesh':
                    if shape.find('submesh') is not None:raise ValueError('unresolved submesh')
                    uri=shape.findtext('uri','')
                    if resolve_asset is not None:path=Path(resolve_asset(uri))
                    else:
                        uri=uri.removeprefix('file://')
                        if '://' in uri:raise ValueError('unresolved mesh URI')
                        path=Path(uri)
                    if not uri or not path.is_absolute():raise ValueError('mesh path must be resolved')
                    path=path.resolve(strict=True)
                    scale=np.fromstring(shape.findtext('scale','1 1 1'),sep=' ')
                    if scale.shape!=(3,) or not np.isfinite(scale).all() or (scale<=0).any():raise ValueError('invalid mesh scale')
                    mesh=trimesh.load(str(path),force='mesh',process=False)
                    if not isinstance(mesh,trimesh.Trimesh) or not len(mesh.faces) or not np.isfinite(mesh.vertices).all():raise ValueError('invalid mesh')
                    mesh.apply_scale(scale)
                    self.assets.append(dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),scale=scale.tolist()))
                elif kind=='box':size=np.fromstring(shape.findtext('size',''),sep=' ')
                elif kind=='sphere':size=np.array([float(shape.findtext('radius','nan'))])
                elif kind=='cylinder':size=np.array([float(shape.findtext('radius','nan')),float(shape.findtext('length','nan'))])
                else:raise ValueError('unsupported visual: '+kind)
                if size is not None and (size.shape!=({'box':(3,),'sphere':(1,),'cylinder':(2,)}[kind]) or not np.isfinite(size).all() or (size<=0).any()):raise ValueError('invalid primitive dimensions')
                self.visuals.append(dict(link=name,visual=label,kind=kind,size=size,mesh=mesh,pose=sdf_pose(v)))
        if not self.links or not self.visuals:raise ValueError('empty articulated visual model')

    def first_hit(self, origin, direction, reach, *, source_stamp_ns, geometry_stamp_ns,
                  geometry_sha256, link_poses):
        if type(source_stamp_ns)is not int or source_stamp_ns<=0 or source_stamp_ns!=geometry_stamp_ns:
            raise ValueError('reference is not source-time aligned')
        if geometry_sha256!=self.geometry_sha256:raise ValueError('model geometry changed')
        if set(link_poses)!=self.links:raise ValueError('missing or unregistered robot links')
        poses={k:rigid_transform(v) for k,v in link_poses.items()}
        o,d=np.asarray(origin,float),np.asarray(direction,float)
        if o.shape!=(3,) or d.shape!=(3,) or not np.isfinite(o).all() or not np.isfinite(d).all() or np.linalg.norm(d)<1e-12 or not math.isfinite(reach) or reach<=0:raise ValueError('invalid ray')
        d=d/np.linalg.norm(d);best=None
        for v in self.visuals:
            T=poses[v['link']]@v['pose'];local_o=T[:3,:3].T@(o-T[:3,3]);local_d=T[:3,:3].T@d
            if v['mesh'] is None:distance=primitive_hit(v['kind'],v['size'],local_o,local_d,reach)
            else:
                mesh=v['mesh'];segment=np.stack([local_o,local_o+reach*local_d])
                if (segment.max(axis=0)<mesh.bounds[0]).any() or (segment.min(axis=0)>mesh.bounds[1]).any():continue
                if mesh.is_watertight and mesh.contains([local_o])[0]:distance=0.
                else:
                    hits,_,_=mesh.ray.intersects_location([local_o],[local_d],multiple_hits=True)
                    if not len(hits):continue
                    distances=(hits-local_o)@local_d;valid=distances[(distances>=0)&(distances<=reach)]
                    distance=float(valid.min()) if len(valid) else None
            if distance is not None and (best is None or distance<best['distance_m']):
                best=dict(model=self.name,link=v['link'],visual=v['visual'],distance_m=distance,point_world_m=(o+distance*d).tolist())
        return best
