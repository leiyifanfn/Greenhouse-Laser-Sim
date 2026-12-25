"""Evaluation-only source-time scene registration; never feeds robot control."""
from collections import OrderedDict
from .beam_mesh import pose_matrix
from .articulated_occlusion import rigid_transform

class StampedScene:
    def __init__(self, environment, robot, *, max_samples=600):
        if max_samples<1:raise ValueError('invalid cache bound')
        self.environment=environment;self.robot=robot;self.max_samples=max_samples
        self.samples=OrderedDict();self.latest=None

    def add(self, stamp, poses):
        if type(stamp)is not int or stamp<=0:raise ValueError('invalid physics stamp')
        if stamp in self.samples:
            if self.samples[stamp].keys()!=poses.keys():raise ValueError('inconsistent duplicate physics sample')

            import numpy as np
            if any(not np.array_equal(self.samples[stamp][k],poses[k]) for k in poses):raise ValueError('physics snapshot changed')
            return
        self.samples[stamp]=dict(poses);self.latest=max(stamp,self.latest or stamp)
        while len(self.samples)>self.max_samples:self.samples.popitem(last=False)

    def checked(self, stamp, alive):
        if stamp not in self.samples:raise ValueError('missing exact physics sample')
        sample=self.samples[stamp]
        sensors=getattr(self.robot,'evaluation_sensors',set())
        expected=set(self.environment.models)|set(self.robot.links)|set(sensors)|{self.robot.name}|{'pest'+str(i) for i in alive}

        allowed=expected|self.environment.target_names
        if not expected.issubset(sample) or set(sample)-allowed:
            raise ValueError('incomplete or unregistered source-time scene')
        poses={k:(pose_matrix(v[:3],v[3:]) if len(v)==7 else rigid_transform(v)) for k,v in sample.items()}
        self.environment.verify_models({k:v for k,v in poses.items() if k!=self.robot.name and k not in self.robot.links and k not in sensors})
        return poses

    def newest(self, now_ns, max_age_ns):
        valid=[n for n in self.samples if 0<=now_ns-n<=max_age_ns]
        if not valid:raise ValueError('no fresh source-time scene')
        return max(valid)

def grouped_transforms(message):
    groups={}
    for t in message.transforms:
        n=t.header.stamp.sec*10**9+t.header.stamp.nanosec
        if n<=0 or t.header.frame_id!='world':raise ValueError('invalid reference frame/stamp')
        row=groups.setdefault(n,{})
        if t.child_frame_id in row:raise ValueError('duplicate model/link in physics sample')
        p,q=t.transform.translation,t.transform.rotation
        row[t.child_frame_id]=[p.x,p.y,p.z,q.x,q.y,q.z,q.w]
    return groups
