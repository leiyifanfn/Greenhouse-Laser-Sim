"""Load a frozen independent inspection candidate; never bypass planning."""
import hashlib,json,math
from pathlib import Path
import numpy as np

def load_route(path, expected_sha256, plant_id):
    p=Path(path);data=p.read_bytes()
    if len(expected_sha256)!=64 or hashlib.sha256(data).hexdigest()!=expected_sha256:raise ValueError('route digest mismatch')
    route=json.loads(data)
    if route.get('protocol')!='map_prior_whole_triangle_visibility_route_v1' or route.get('plant_id')!=plant_id:raise ValueError('route identity mismatch')
    rows=route['views']
    if not 1<=len(rows)<=60 or len({v['id'] for v in rows})!=len(rows):raise ValueError('invalid route budget/IDs')
    result=[]
    for row in rows:
        T=np.asarray(row['camera_to_world'],float)
        if T.shape!=(4,4) or not np.isfinite(T).all() or not np.allclose(T[3],[0,0,0,1]) or not np.allclose(T[:3,:3].T@T[:3,:3],np.eye(3),atol=1e-8) or not np.isclose(np.linalg.det(T[:3,:3]),1):raise ValueError('invalid camera transform')
        if T[2,3]<=0:raise ValueError('camera below ground')

        pitch=math.atan2(-T[2,0],math.hypot(T[0,0],T[1,0]))
        if abs(math.cos(pitch))<1e-8:raise ValueError('ambiguous route Euler pole')
        roll=math.atan2(T[2,1],T[2,2]);yaw=math.atan2(T[1,0],T[0,0])
        result.append(dict(x=float(T[0,3]),y=float(T[1,3]),z=float(T[2,3]),roll=roll,pitch=pitch,yaw=yaw))
    return result
