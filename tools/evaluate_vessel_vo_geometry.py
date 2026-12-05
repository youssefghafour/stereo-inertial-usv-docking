#!/usr/bin/env python3
"""Evaluator-only VO drift, relative motion and accepted F2M point-depth audit.

No ROS publishers. A fixed MainPier reference is used ONLY for evaluation.
Pose-induced reference offset is not an independent stereo surface accuracy test.
"""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation as R, Slerp
from evaluate_vessel_imu import read, stamp

REFERENCE_NED = np.array([7.75, 2.5, 0.])


def stats(x):
    x=np.asarray(x,float)
    if not len(x):return dict(n=0,rmse=None,p95=None,maximum=None,mean=None)
    return dict(n=len(x),mean=float(x.mean()),rmse=float(np.sqrt(np.mean(x*x))),median=float(np.median(x)),p95=float(np.percentile(abs(x),95)),maximum=float(abs(x).max()))


def sample(a,t):
    p=np.column_stack([np.interp(t,a[:,0],a[:,i]) for i in range(1,4)])
    q=Slerp(a[:,0]-a[0,0],R.from_quat(a[:,4:8]))(t-a[0,0])
    return p,q


def covered(a,t,max_gap=1.):
    j=np.clip(np.searchsorted(a[:,0],t),1,len(a)-1)
    return (t>=a[0,0])&(t<=a[-1,0])&(a[j,0]-a[j-1,0]<=max_gap)


def relative_error(p0,q0,p1,q1,g0,r0,g1,r1):
    translation=q0.inv().apply(p1-p0)-r0.inv().apply(g1-g0)
    angle=( (r0.inv()*r1).inv()*(q0.inv()*q1) ).magnitude()*180/np.pi
    return translation,angle


def components(rows,truth,losses,out,name):
    begin=max(rows[0,0],truth[0,0]);end=min(rows[-1,0],truth[-1,0]);t=np.arange(begin,end,.1)
    t=t[covered(rows,t)];p,q=sample(rows,t);g,r=sample(truth,t);r=r*R.from_euler('x',np.pi)
    alignment=r[0]*q[0].inv();pa=alignment.apply(p-p[0])+g[0];qa=alignment*q
    world=pa-g;body=r.inv().apply(world);yaw=np.rad2deg(np.angle(np.exp(1j*(qa.as_euler('xyz')[:,2]-r.as_euler('xyz')[:,2]))))
    distance=np.linalg.norm(g[:,:2]-REFERENCE_NED[:2],axis=1)
    travel3d=np.r_[0,np.cumsum(np.linalg.norm(np.diff(g,axis=0),axis=1))];travel2d=np.r_[0,np.cumsum(np.linalg.norm(np.diff(g[:,:2],axis=0),axis=1))]
    offset=qa.inv().apply(REFERENCE_NED-pa)-r.inv().apply(REFERENCE_NED-g)
    metrics=dict(planar_m=stats(np.linalg.norm(world[:,:2],axis=1)),body_axes_m={k:stats(body[:,i]) for i,k in enumerate(['surge','sway','heave'])},vertical_world_m=stats(world[:,2]),yaw_deg=stats(yaw),duration_s=float(t[-1]-t[0]),planar_travel_m=float(travel2d[-1]),travel_3d_m=float(travel3d[-1]),closest_reference_m=float(distance.min()),final_planar_error_m=float(np.linalg.norm(world[-1,:2])),relative_motion={},near_reference={})
    for limit in [1.,2.,3.]:
        k=distance<=limit;metrics['near_reference'][str(limit)]=dict(planar_m=stats(np.linalg.norm(world[k,:2],axis=1)),surge_m=stats(body[k,0]),sway_m=stats(body[k,1]),heave_m=stats(body[k,2]),yaw_deg=stats(yaw[k]),pose_induced_reference_offset_m=stats(np.linalg.norm(offset[k],axis=1)),sampled_duration_s=float(k.sum()*.1))
    rpes=[]
    for window in [.5,1.,2.]:
        start=np.arange(begin,end-window,.1);good=covered(rows,start)&covered(rows,start+window)
        # Do not let a relative-accuracy statistic hide a known tracking loss.
        for lost in losses:good &= ~((start<=lost)&(start+window>=lost))
        start=start[good]
        if not len(start):continue
        p0,q0=sample(rows,start);p1,q1=sample(rows,start+window);g0,r0=sample(truth,start);g1,r1=sample(truth,start+window)
        r0=r0*R.from_euler('x',np.pi);r1=r1*R.from_euler('x',np.pi)
        e,a=relative_error(p0,q0,p1,q1,g0,r0,g1,r1);d=np.linalg.norm(g1[:,:2]-REFERENCE_NED[:2],axis=1)
        metrics['relative_motion'][str(window)]=dict(translation_m=stats(np.linalg.norm(e,axis=1)),axes_m={k:stats(e[:,i]) for i,k in enumerate(['surge','sway','heave'])},rotation_deg=stats(a),near_2m_translation_m=stats(np.linalg.norm(e[d<=2],axis=1)),windows_crossing_loss_excluded=True)
        rpes.extend([[float(s),window,*map(float,v),float(ang),float(ds)] for s,v,ang,ds in zip(start,e,a,d)])
    np.savez_compressed(out/(name+'_axis_errors.npz'),times=t,estimated=pa,truth=g,body_error=body,world_error=world,yaw_error_deg=yaw,distance_to_reference=distance,travel_3d=travel3d,travel_2d=travel2d,reference_offset=offset)
    with (out/(name+'_relative_errors.csv')).open('w') as f:
        w=csv.writer(f);w.writerow(['start_stamp','window_s','surge_m','sway_m','heave_m','rotation_deg','end_reference_distance_m']);w.writerows(rpes)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(3,1,figsize=(11,9),constrained_layout=True)
    for i,k in enumerate(['surge','sway','heave']):ax[0].plot(t-t[0],body[:,i],label=k);ax[1].plot(travel3d,body[:,i],label=k)
    ax[0].set(xlabel='Elapsed simulated time (s)',ylabel='Absolute body-axis error (m)');ax[1].set(xlabel='3D travelled distance (m)',ylabel='Absolute body-axis error (m)')
    ax[2].plot(t-t[0],yaw,label='Yaw error (deg)');ax[2].plot(t-t[0],distance,label='Distance to reference (m)');ax[2].set(xlabel='Elapsed simulated time (s)')
    for x in ax:x.grid();x.legend()
    fig.suptitle(name+' — one initial SE3 alignment; no near-zone re-alignment');fig.savefig(out/(name+'_axes.png'),dpi=150);plt.close(fig)
    return metrics


def inlier_depths(bag,vo,calibration_bag,out):
    mount=None;k=None;width=height=None
    for name,m,_ in read(calibration_bag,['/tf_static','/vessel/slam/stereo/left/camera_info']):
        if name=='/tf_static':
            for tr in m.transforms:
                if tr.child_frame_id=='vessel/StereoLeft':
                    q=tr.transform.rotation;p=tr.transform.translation;mount=(R.from_quat([q.x,q.y,q.z,q.w]),np.array([p.x,p.y,p.z]))
        else:k=np.array(m.k).reshape(3,3);width=m.width;height=m.height
    if mount is None or k is None:raise ValueError('Recorded camera calibration unavailable')
    values=[];frames=[];inlier_count=0
    for name,m,_ in read(bag,['/vessel/slam/odom_info']):
        t=stamp(m.header.stamp)
        if m.lost or not covered(vo,np.array([t]))[0]:continue
        p,r=sample(vo,np.array([t]));ids=set(m.word_inliers);inlier_count+=len(ids)
        points={int(i):np.array([v.x,v.y,v.z]) for i,v in zip(m.local_map_keys,m.local_map_values)}
        pixels={int(i):np.array([v.pt.x,v.pt.y]) for i,v in zip(m.words_keys,m.words_values)}
        depth=[]
        for id_ in ids & points.keys():
            body=r[0].inv().apply(points[id_]-p[0]);optical=mount[0].inv().apply(body-mount[1]);z=optical[2]
            if not np.isfinite(optical).all() or z<=0:continue
            uv=(k@optical)[:2]/z;residual=np.linalg.norm(uv-pixels[id_]) if id_ in pixels else float('nan')
            values.append([t,id_,*optical,np.linalg.norm(optical),residual,0<=uv[0]<width and 0<=uv[1]<height]);depth.append(z)
        frames.append(dict(stamp=t,inliers=int(m.inliers),matched_map_inliers=len(depth),optical_z_median=float(np.median(depth)) if depth else None))
    v=np.asarray(values,float)
    if not len(v):return dict(available=False,reason='No recorded inlier/map-point overlap')
    with (out/'f2m_inlier_depths.csv').open('w') as f:
        w=csv.writer(f);w.writerow(['stamp','word_id','optical_x','optical_y','optical_z','range_m','projection_residual_px','in_image']);w.writerows(v)
    report=dict(available=True,inlier_observations=len(v),reported_word_inliers=inlier_count,optical_z=stats(v[:,4]),range_m=stats(v[:,5]),projection_residual_px=stats(v[np.isfinite(v[:,6]),6]),in_image_fraction=float(v[:,7].mean()),fraction_deeper_than={str(limit):float(np.mean(v[:,4]>limit)) for limit in [5,8,10,15,20]},convention='F2M local-map inliers transformed from VO odom to body then camera optical frame. Accepted map landmark depth, not independently measured current-pixel depth.',frames=frames)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(9,5));ax.hist(v[:,4],bins=np.arange(0,32,1));ax.set(xlabel='Accepted F2M map-inlier optical Z (m)',ylabel='Observations');ax.grid();fig.tight_layout();fig.savefig(out/'f2m_inlier_depths.png',dpi=150);plt.close(fig)
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--source',type=Path,required=True);p.add_argument('--run',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
    # Cache files are existing evaluator products, not estimator inputs.
    if (a.source/'evaluation_cache.npz').exists():
        truth=np.load(a.source/'evaluation_cache.npz')['truth']
    else:
        truth=[]
        for _,m,_ in read(a.source/'bag',['/sensors/odometry']):
            p0,q0=m.pose.pose.position,m.pose.pose.orientation
            truth.append([stamp(m.header.stamp),p0.x,p0.y,p0.z,q0.x,q0.y,q0.z,q0.w])
        truth=np.asarray(truth)
    data=np.load(a.run/'evaluation_cache.npz');d=json.loads((a.run/'evaluation_diagnostics.json').read_text());losses=[x['source'] for x in d['odom'] if x['lost']]
    results={name:components(data[name],truth,losses if name=='vo' else [],a.output,name) for name in ['vo','ekf','nav'] if name in data and len(data[name])>1}
    results['depth']=inlier_depths(a.run/'bag',data['vo'],a.source/'bag',a.output)
    results['reference']=dict(ned=REFERENCE_NED.tolist(),name='previously documented mainpier_gap_05 entrance',evaluator_only=True)
    results['limitations']=['No near-zone pose re-alignment. Relative pose errors remove the starting pose by definition, not accumulated absolute error.','Reference offset is induced by pose error; no independent observed quay-surface ground truth or stereo depth accuracy is inferred.']
    (a.output/'summary.json').write_text(json.dumps(results,indent=2)+'\n');print(json.dumps({k:v for k,v in results.items() if k!='depth'},indent=2))

if __name__=='__main__':main()
