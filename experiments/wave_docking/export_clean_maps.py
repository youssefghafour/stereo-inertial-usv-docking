"""Export observed occupancy only: no paths, poses, labels, axes or smoothing."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

OUT=Path(__file__).resolve().parent

def export(source, name):
    with np.load(source) as data:
        grid=data['grid'];resolution=float(data['resolution']);origin=data['origin'].copy()
        observed=np.argwhere(grid>=0)
        margin=int(np.ceil(1.0/resolution))
        if len(observed):
            y0,x0=np.maximum(0,observed.min(0)-margin)
            y1,x1=np.minimum(grid.shape,observed.max(0)+margin+1)
        else:y0,x0,y1,x1=0,0,*grid.shape
        crop=grid[y0:y1,x0:x1].copy()
        pixels=np.full(crop.shape,153,dtype=np.uint8)
        pixels[crop==0]=255;pixels[crop>0]=0
        scale=3 if len(observed) else 1
        image=np.repeat(np.repeat(pixels,scale,axis=0),scale,axis=1)
        dest=OUT/name
        for suffix in ('.png','.npz','.json'):
            if dest.with_suffix(suffix).exists():raise FileExistsError(dest.with_suffix(suffix))
        plt.imsave(dest.with_suffix('.png'),image,cmap='gray',vmin=0,vmax=255,origin='lower')
        crop_origin=origin.copy();crop_origin[:2]+=np.array([x0,y0])*resolution
        stamps=data['observation_timestamps'] if 'observation_timestamps' in data else data['last_seen']
        np.savez_compressed(dest.with_suffix('.npz'),grid=crop,
            observation_timestamps=stamps[y0:y1,x0:x1],resolution=resolution,
            origin=crop_origin,generation=data['generation'],source_stamp=data['source_stamp'])
        metadata=dict(source=str(source.relative_to(OUT)),frame='map',
            registration='Estimated Stereo/IMU SLAM pose; no truth correction',
            grid_resolution_m=resolution,origin=crop_origin.tolist(),
            dimensions_cells=list(crop.shape[::-1]),generation=int(data['generation']),
            source_stamp_s=float(data['source_stamp']),
            crop_xyxy=[int(x0),int(y0),int(x1),int(y1)],unknown_padding_m=1.0,
            png_cell_scale=scale,png_interpolation='nearest; no new spatial information',
            grayscale=dict(unknown=153,free=255,occupied=0),
            counts=dict(unknown=int((crop<0).sum()),free=int((crop==0).sum()),occupied=int((crop>0).sum())),
            overlays=[],axes=False,labels=False,trajectory_in_png=False)
        dest.with_suffix('.json').write_text(json.dumps(metadata,indent=2)+'\n')
        print(dest.with_suffix('.png'))

if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',type=Path,required=True)
    OUT=parser.parse_args().output.resolve()
    export(OUT/'maps/accumulated_final.npz','map_only')
    entry=OUT/'entry_maps/entry_submap_final.npz'
    if entry.exists():export(entry,'entry_map_only')
