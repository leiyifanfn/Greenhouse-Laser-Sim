"""Place the demo pests on the scaled plant mesh, without feeding truth to YOLO."""
import numpy as np
from scipy.spatial.transform import Rotation

def place(tree, mesh):
    vertices, faces = [], []
    for line in mesh.read_text(errors='replace').splitlines():
        a = line.split()
        if not a:
            continue
        if a[0]=='v':
            vertices.append([float(t) for t in a[1:4]])
        elif a[0]=='f' and len(a)==4:
            faces.append([int(t.split('/')[0])-1 for t in a[1:]])
    triangles=np.asarray(vertices)[faces]
    plants={int(m.get('name')[16:]):m for m in tree.findall('./world/model')
            if m.get('name','').startswith('strawberry_plant')}
    assert len(plants)==56
    for i in range(1,57):
        plant=plants[i]
        pose=np.fromstring(plant.findtext('pose'),sep=' ')
        scale=np.fromstring(plant.findtext('./link/visual/geometry/mesh/scale'),sep=' ')
        xyz=Rotation.from_euler('xyz',pose[3:]).apply((triangles*scale).reshape(-1,3)).reshape(-1,3,3)
        centers=xyz.mean(axis=1)
        normals=np.cross(xyz[:,1]-xyz[:,0],xyz[:,2]-xyz[:,0])
        area=np.linalg.norm(normals,axis=1)
        normals/=np.maximum(area[:,None],1e-12)
        x,y,z=centers.T
        valid=(z>.13)&(z<.30)&(normals[:,2]>.55)&(area>1e-6)&(np.hypot(x,y)>.04)
        for pid,side in [(i,1),(i+56,-1)]:
            if pid>84:
                continue
            d=np.linalg.norm(centers-[.055*side,-.055,.155],axis=1)
            if not valid.any():
                raise ValueError(f'No suitable leaf surface on plant {i}')
            idx=np.argmin(np.where(valid,d,np.inf))
            n=normals[idx]
            tangent=np.cross([0,1,0],n)
            tangent/=np.linalg.norm(tangent)
            r=Rotation.from_matrix(np.column_stack((tangent,np.cross(n,tangent),n)))
            pest=tree.find(f"./world/model[@name='pest{pid}']")
            pest.find('pose').text=' '.join(f'{v:.8f}' for v in np.r_[pose[:3]+centers[idx]+.003*n,r.as_euler('xyz')])
            pest.find('./link/inertial/pose').text='0 0 0 0 0 0'
            valid &= np.linalg.norm(centers-centers[idx],axis=1)>.05

