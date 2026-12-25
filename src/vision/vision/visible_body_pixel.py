"""Opt-in RGB foreground pixel candidate for the current simulated scene."""
import cv2
import numpy as np

def select_visible_pixel(rgb, depth_mm, bbox, keypoint_uv, *, excess_green_max=.2,
                         minimum_pixels=6, minimum_inradius_px=1.5):
    if keypoint_uv is None:
        return dict(ready=False,reason='keypoint_unavailable')
    if (rgb.ndim!=3 or rgb.shape[2]!=3 or rgb.dtype!=np.uint8 or
            depth_mm.shape!=rgb.shape[:2] or depth_mm.dtype!=np.uint16):
        raise ValueError('requires aligned uint8 BGR and uint16 millimetre depth')
    seed=np.asarray(keypoint_uv,dtype=float)
    if seed.shape!=(2,) or not np.isfinite(seed).all():
        raise ValueError('invalid recorded keypoint')
    center=bbox['center']['position'];width,height=bbox['size_x'],bbox['size_y']
    x0=max(0,int(np.floor(center['x']-width/2)));x1=min(rgb.shape[1],int(np.ceil(center['x']+width/2))+1)
    y0=max(0,int(np.floor(center['y']-height/2)));y1=min(rgb.shape[0],int(np.ceil(center['y']+height/2))+1)
    if x1<=x0 or y1<=y0:return dict(ready=False,reason='empty_bbox')
    patch=rgb[y0:y1,x0:x1].astype(np.float32);blue,green,red=np.moveaxis(patch,-1,0)
    excess=(2*green-red-blue)/np.maximum(red+green+blue,1)
    mask=(excess<=excess_green_max)&(depth_mm[y0:y1,x0:x1]>0)

    count,labels,stats,_=cv2.connectedComponentsWithStats(mask.astype(np.uint8),connectivity=8)
    components=[]
    for label in range(1,count):
        if stats[label,cv2.CC_STAT_AREA]<minimum_pixels:continue
        vv,uu=np.nonzero(labels==label)
        distance=np.min((uu+x0-seed[0])**2+(vv+y0-seed[1])**2)
        components.append((float(distance),-int(stats[label,cv2.CC_STAT_AREA]),label))
    if not components:return dict(ready=False,reason='no_supported_foreground_component')
    _,_,selected=min(components)
    component=(labels==selected).astype(np.uint8)
    radius=cv2.distanceTransform(np.pad(component,1),cv2.DIST_L2,cv2.DIST_MASK_PRECISE)[1:-1,1:-1]
    maximum=float(radius.max())
    if maximum<minimum_inradius_px:
        return dict(ready=False,reason='foreground_too_thin',maximum_inradius_px=maximum)
    vv,uu=np.nonzero(np.isclose(radius,maximum,atol=1e-6))
    choices=sorted(((float((u+x0-seed[0])**2+(v+y0-seed[1])**2),int(v),int(u))
                    for v,u in zip(vv,uu)))
    _,v,u=choices[0];u+=x0;v+=y0
    return dict(ready=True,reason='actual_foreground_pixel',pixel_uv=[u,v],
                depth_mm=int(depth_mm[v,u]),inradius_px=maximum,
                foreground_pixels=int(stats[selected,cv2.CC_STAT_AREA]),
                excess_green_max=excess_green_max,minimum_pixels=minimum_pixels,
                minimum_inradius_px=minimum_inradius_px,
                boundary='Scene-specific RGB-D candidate; not a validated semantic mask or precision guarantee')
