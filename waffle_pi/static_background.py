"""Map-based scan background filtering shared by simulator and ROS.

A simulated occupancy map is a geometric proxy for a real SLAM map; it never
uses human identities or positions. Filtered rays remain no-return rays.
"""
import math
import numpy as np
from scipy.ndimage import distance_transform_edt


def static_mask(points,grid,distance,origin,rot,resolution,threshold):
    local=(points-origin)@rot
    cell=np.floor(local[:,:2]/resolution).astype(np.int64)
    x,y=cell.T
    inside=(x>=0)&(x<grid.shape[1])&(y>=0)&(y<grid.shape[0])
    result=np.zeros(len(points),bool)
    xi,yi=x[inside],y[inside]
    result[inside]=(grid[yi,xi]>=0)&(distance[yi,xi]<=threshold)
    return result


def simulated_map(arena,rectangles,resolution):
    if not math.isfinite(arena) or arena<=0 or not math.isfinite(resolution) or not .01<=resolution<=.2:
        raise ValueError('Invalid simulated map extent or resolution')
    # Include the Gazebo walls, which occupy [arena, arena+.1] and the
    # corresponding negative intervals; center-based rasterization is a
    # deliberate map approximation, not access to dynamic-agent truth.
    half=arena+.2
    count=int(math.ceil(2*half/resolution))
    if count>4096:
        raise ValueError('Simulated map is too large')
    origin=np.array([-half,-half,0.],dtype=np.float64)
    centers=origin[0]+(np.arange(count)+.5)*resolution
    x,y=np.meshgrid(centers,centers)
    occupied=(np.abs(x)>=arena)|(np.abs(y)>=arena)
    for rect in rectangles:
        x0,y0,x1,y1=map(float,rect)
        if not all(map(math.isfinite,(x0,y0,x1,y1))) or x0>=x1 or y0>=y1:
            raise ValueError('Invalid simulated map rectangle')
        occupied|=(x>=x0)&(x<=x1)&(y>=y0)&(y<=y1)
    grid=np.where(occupied,100,0).astype(np.int16)
    distance=distance_transform_edt(~occupied)*resolution if occupied.any() else np.full(grid.shape,np.inf)
    return grid,distance,origin,np.eye(3),resolution


def filter_scan(ranges,frame,laser,static_map,threshold):
    raw=np.asarray(ranges,dtype=np.float32)
    if raw.ndim!=1 or not math.isfinite(threshold) or not 0<=threshold<=.25:
        raise ValueError('Invalid map filter input')
    valid=np.isfinite(raw)&(raw>=frame['min'])&(raw<=frame['max'])&(raw>0.)
    if not valid.any():
        raise ValueError('Raw scan has no usable returns')
    x,y,yaw=map(float,frame['pose'])
    offset_x,offset_y,laser_yaw=(laser[k] for k in ('offset_x','offset_y','yaw'))
    c,s=math.cos(yaw),math.sin(yaw)
    ox=x+c*offset_x-s*offset_y;oy=y+s*offset_x+c*offset_y
    a=yaw+laser_yaw+frame['angle_min']+np.arange(len(raw))*frame['angle_step']
    r=raw[valid];angle=a[valid]
    points=np.stack((ox+r*np.cos(angle),oy+r*np.sin(angle),np.zeros(len(r))),axis=-1)
    remove=static_mask(points,*static_map,threshold)
    filtered=raw.copy();filtered[np.flatnonzero(valid)[remove]]=np.inf
    return filtered
