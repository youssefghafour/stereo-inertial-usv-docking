#!/usr/bin/env python3
"""Read-only IMU audit. Truth is confined here; this tool never publishes ROS data."""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation as R, Slerp
import rosbag2_py
from rclpy.serialization import deserialize_message
from rosidl_runtime_py.utilities import get_message


def read(path, topics):
    reader = rosbag2_py.SequentialReader()
    reader.open(rosbag2_py.StorageOptions(uri=str(path), storage_id='mcap'), rosbag2_py.ConverterOptions('', ''))
    types = {x.name: get_message(x.type) for x in reader.get_all_topics_and_types()}
    reader.set_filter(rosbag2_py.StorageFilter(topics=list(topics)))
    while reader.has_next():
        name, raw, receipt = reader.read_next()
        yield name, deserialize_message(raw, types[name]), receipt * 1e-9


def stamp(m):
    return m.sec + m.nanosec * 1e-9


def vector(v):
    return [getattr(v, k) for k in 'xyz']


def quat(q):
    return [getattr(q, k) for k in 'xyzw']


def axis_stats(error, t):
    error = np.asarray(error)
    slopes = np.polyfit(t-t[0], error, 1)[0]
    return dict(mean=error.mean(0).tolist(), rmse=np.sqrt((error**2).mean(0)).tolist(),
                standard_deviation=error.std(0).tolist(), p95_absolute=np.percentile(abs(error),95,axis=0).tolist(),
                max_absolute=abs(error).max(0).tolist(), linear_residual_slope_per_s=slopes.tolist(),
                first_five_seconds_mean=error[t<t[0]+5].mean(0).tolist(), last_five_seconds_mean=error[t>t[-1]-5].mean(0).tolist())


def run(bag, out):
    out.mkdir(parents=True, exist_ok=False)
    arrays={k:[] for k in ('raw','converted','truth','left','right')};meta={};transforms={}
    names={'/sensors/imu':'raw','/selene/slam/imu':'converted','/sensors/odometry':'truth',
           '/selene/slam/stereo/left/camera_info':'left','/selene/slam/stereo/right/camera_info':'right'}
    for name,m,receipt in read(bag,[*names,'/tf_static']):
        if name=='/tf_static':
            for x in m.transforms:
                transforms[x.child_frame_id]=dict(parent=x.header.frame_id,xyz=vector(x.transform.translation),xyzw=quat(x.transform.rotation))
            continue
        k=names[name];t=stamp(m.header.stamp)
        if k in ('left','right'):
            arrays[k].append([t,receipt]);meta[k]=dict(frame=m.header.frame_id,k=list(m.k),p=list(m.p),r=list(m.r));continue
        if k=='truth':
            arrays[k].append([t,*vector(m.pose.pose.position),*quat(m.pose.pose.orientation),*vector(m.twist.twist.linear),*vector(m.twist.twist.angular)])
        else:
            arrays[k].append([t,*quat(m.orientation),*vector(m.angular_velocity),*vector(m.linear_acceleration)])
            meta[k]=dict(frame=m.header.frame_id,orientation_covariance=list(m.orientation_covariance),angular_velocity_covariance=list(m.angular_velocity_covariance),linear_acceleration_covariance=list(m.linear_acceleration_covariance))
    arrays={k:np.asarray(v) for k,v in arrays.items()};truth=arrays['truth'];raw=arrays['raw'];t=raw[:,0]
    keep=(t>=truth[0,0])&(t<=truth[-1,0]);raw=raw[keep];t=raw[:,0]
    gt=R.from_quat(truth[:,4:8]);r=Slerp(truth[:,0]-truth[0,0],gt)(t-truth[0,0]);measured=R.from_quat(raw[:,1:5])
    gtgyro=np.column_stack([np.interp(t,truth[:,0],truth[:,j]) for j in range(11,14)])
    # Odometry twist is local FRD, confirmed in Stonefish Odometry.cpp; differentiate world velocity.
    world_v=gt.apply(truth[:,8:11]);world_a=np.gradient(world_v,truth[:,0],axis=0,edge_order=2)
    expected_acc=r.inv().apply(np.column_stack([np.interp(t,truth[:,0],world_a[:,j]) for j in range(3)])-[0,0,9.81])
    er=np.rad2deg(np.angle(np.exp(1j*(measured.as_euler('xyz')-r.as_euler('xyz')))))
    ge=raw[:,5:8]-gtgyro;ae=raw[:,8:11]-expected_acc
    core=(t>t[0]+.1)&(t<t[-1]-.1)
    ned_enu=R.from_matrix([[0,1,0],[1,0,0],[0,0,-1]])
    converted=arrays['converted'];inds=np.searchsorted(converted[:,0],t);ok=(inds<len(converted))
    ok &= converted[np.minimum(inds,len(converted)-1),0]==t
    cr=R.from_quat(converted[inds[ok],1:5]);conversion_error=(cr.inv()*ned_enu*measured[ok]).magnitude()
    offsets=[]
    for delta in np.linspace(-.03,.03,61):
        valid=core&(t+delta>truth[0,0])&(t+delta<truth[-1,0])
        wg=np.column_stack([np.interp(t[valid]+delta,truth[:,0],truth[:,j]) for j in range(11,14)])
        ac=r[valid].inv().apply(np.column_stack([np.interp(t[valid]+delta,truth[:,0],world_a[:,j]) for j in range(3)])-[0,0,9.81])
        offsets.append(dict(offset_s=float(delta),gyro_rmse=float(np.sqrt(np.mean((raw[valid,5:8]-wg)**2))),accel_rmse=float(np.sqrt(np.mean((raw[valid,8:11]-ac)**2)))))
    baseline=abs(meta['right']['p'][3]/meta['right']['p'][0])
    result=dict(source=str(bag),ground_truth_evaluator_only=True,units=dict(angles='degrees',gyro='rad/s',acceleration='m/s^2'),
        raw_orientation=axis_stats(er,t),raw_gyro=axis_stats(ge,t),raw_acceleration_vs_differentiated_truth=axis_stats(ae[core],t[core]),
        acceleration_reference_limitation='Numerical differentiation of recorded truth velocity; residual includes discretisation, not a pure sensor-noise estimate.',
        converted_attitude_max_rad=float(conversion_error.max()),raw_converted_exact_stamp_matches=int(ok.sum()),
        timing={k:dict(count=len(a),out_of_order=int(np.sum(np.diff(a[:,0])<0)),duplicates=int(np.sum(np.diff(a[:,0])==0)),max_gap_s=float(np.diff(a[:,0]).max()),rate_hz=float((len(a)-1)/np.ptp(a[:,0]))) for k,a in arrays.items()},
        stereo_equal_stamps=bool(np.array_equal(arrays['left'][:,0],arrays['right'][:,0])),baseline_m=float(baseline),
        camera_to_nearest_imu_p95_s=float(np.percentile([abs(t-x).min() for x in arrays['left'][:,0]],95)),
        best_gyro_time_offset=min(offsets,key=lambda x:x['gyro_rmse']),best_acceleration_time_offset=min(offsets,key=lambda x:x['accel_rmse']),offset_sweep=offsets,static_tf=transforms,metadata=meta)
    # Independent measured attitude increments permit gyro-bias consistency checks without using truth.
    dt=np.diff(t);orientation_rate=(measured[:-1].inv()*measured[1:]).as_rotvec()/dt[:,None]
    mismatch=.5*(raw[:-1,5:8]+raw[1:,5:8])-orientation_rate
    result['gyro_vs_measured_attitude_residual']=axis_stats(mismatch,(t[1:]+t[:-1])/2)
    np.savez_compressed(out/'imu_audit.npz',**arrays,t=t,orientation_error_deg=er,gyro_error=ge,accel_error=ae,expected_acc=expected_acc,attitude_rate=orientation_rate)
    (out/'imu_audit.json').write_text(json.dumps(result,indent=2)+'\n')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(3,2,figsize=(13,9),constrained_layout=True)
    for i,a in enumerate('xyz'):
        ax[0,0].plot(t-t[0],np.rad2deg(measured.as_euler('xyz')[:,i]),label=a+' IMU');ax[0,0].plot(t-t[0],np.rad2deg(r.as_euler('xyz')[:,i]),'--',alpha=.6)
        ax[0,1].plot(t-t[0],er[:,i],label=a)
        ax[1,0].plot(t-t[0],raw[:,5+i],label=a+' IMU');ax[1,0].plot(t-t[0],gtgyro[:,i],'--',alpha=.6)
        ax[1,1].plot(t-t[0],ge[:,i],label=a)
        ax[2,0].plot(t-t[0],raw[:,8+i],label=a+' IMU');ax[2,0].plot(t-t[0],expected_acc[:,i],'--',alpha=.6)
        ax[2,1].plot(t[core]-t[0],ae[core,i],label=a)
    for a,title in zip(ax.flat,['Orientation / dashed truth (deg)','Orientation residual (deg)','Angular rate / dashed truth (rad/s)','Gyro residual (rad/s)','Specific force / differentiated truth (m/s²)','Acceleration residual (m/s²)']):a.set(title=title,xlabel='Simulated seconds');a.legend();a.grid()
    fig.savefig(out/'imu_audit.png',dpi=150)
    print(json.dumps({k:result[k] for k in ('raw_orientation','raw_gyro','raw_acceleration_vs_differentiated_truth','best_gyro_time_offset','best_acceleration_time_offset','converted_attitude_max_rad')},indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('bag',type=Path);p.add_argument('--output',type=Path,required=True);a=p.parse_args();run(a.bag,a.output)
