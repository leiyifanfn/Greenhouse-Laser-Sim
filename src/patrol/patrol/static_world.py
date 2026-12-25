"""Import existing greenhouse and ground collision primitives, not visual meshes."""
import math
import xml.etree.ElementTree as ET

def numbers(text, count):
    values = [float(x) for x in text.split()]
    if len(values) != count or not all(math.isfinite(x) for x in values):
        raise ValueError('invalid static collision values')
    return values

def multiply(a, b):
    x, y, z, w = a
    u, v, t, s = b
    return [w*u+x*s+y*t-z*v, w*v-x*t+y*s+z*u,
            w*t+x*v-y*u+z*s, w*s-x*u-y*v-z*t]

def rotate(q, point):
    return multiply(multiply(q, [*point, 0.]), [-q[0], -q[1], -q[2], q[3]])[:3]

def pose(element):
    value = element.find('pose')
    if value is None:
        return [0., 0., 0.], [0., 0., 0., 1.]
    if value.attrib:
        raise ValueError('named/alternate SDF pose formats require explicit resolution')
    x, y, z, roll, pitch, yaw = numbers(value.text or '', 6)
    cr, cp, cy = (math.cos(a/2) for a in (roll, pitch, yaw))
    sr, sp, sy = (math.sin(a/2) for a in (roll, pitch, yaw))
    return [x, y, z], [sr*cp*cy-cr*sp*sy, cr*sp*cy+sr*cp*sy,
                       cr*cp*sy-sr*sp*cy, cr*cp*cy+sr*sp*sy]

def compose(a, b):
    offset = rotate(a[1], b[0])
    return [x+y for x, y in zip(a[0], offset)], multiply(a[1], b[1])

def static_world_parameters(path):
    world = ET.parse(path).getroot().find('world')
    if world is None:
        raise ValueError('SDF world required')
    selected = {'greenhouse', 'ground_plane'}
    for include in world.findall('include'):
        if (include.findtext('name') or include.findtext('uri', '').split('://')[-1]) in selected:
            raise ValueError('external static model include requires explicit resolution')
    box_ids, boxes = [], []
    for model in world.findall('model'):
        name = model.get('name')
        if name not in selected:
            continue
        if model.findtext('static', '').strip().lower() not in ('1', 'true') or model.find('model') is not None:
            raise ValueError('expected flat static greenhouse/ground model')
        model_pose = pose(model)
        for link in model.findall('link'):
            parent = compose(model_pose, pose(link))
            for collision in link.findall('collision'):
                p, q = compose(parent, pose(collision))
                identifier = 'static_world/'+name+'/'+link.attrib['name']+'/'+collision.attrib['name']
                geometry = collision.find('geometry')
                if geometry is None or len(geometry) != 1:
                    raise ValueError('missing or ambiguous static collision geometry')
                box, plane = geometry.find('box'), geometry.find('plane')
                if box is not None:
                    size = numbers(box.findtext('size', ''), 3)
                    if any(x <= 0. for x in size):
                        raise ValueError('static collision box must be positive')
                    box_ids.append(identifier)
                    boxes.extend([*p, *q, *size])
                elif plane is not None:
                    normal = numbers(plane.findtext('normal', ''), 3)
                    norm = math.sqrt(sum(x*x for x in normal))
                    if norm < 1e-12:
                        raise ValueError('invalid static collision plane')
                    normal = rotate(q, [x/norm for x in normal])
                    size = numbers(plane.findtext('size', ''), 2)
                    if max(abs(a-b) for a, b in zip(normal, [0., 0., 1.])) > 1e-9:
                        raise ValueError('tilted ground plane requires explicit collision representation')
                    if size[0]/2 < 10.+abs(p[0]) or size[1]/2 < 10.+abs(p[1]):
                        raise ValueError('ground proxy must cover the configured +/-10 m workspace')

                    thickness = max(size)
                    center = [a-b*thickness/2 for a, b in zip(p, normal)]
                    orientation = [-normal[1], normal[0], 0., 1.+normal[2]]
                    length = math.sqrt(sum(x*x for x in orientation))
                    orientation = ([x/length for x in orientation] if length > 1e-12
                                   else [1., 0., 0., 0.])
                    box_ids.append(identifier)
                    boxes.extend([*center, *orientation, *size, thickness])
                else:
                    raise ValueError('unsupported static greenhouse/ground collision geometry')
    if len(set(box_ids)) != len(box_ids):
        raise ValueError('duplicate static collision identifier')
    result = {}
    if box_ids:
        result.update(environment_box_ids=box_ids, environment_boxes=boxes)
    return result
