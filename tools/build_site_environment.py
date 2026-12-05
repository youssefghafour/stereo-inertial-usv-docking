#!/usr/bin/env python3
"""Generate the fixed, boat-free site in Stonefish NED coordinates (metres)."""
import argparse
import hashlib
import json
import math
import tempfile
from pathlib import Path
import xml.etree.ElementTree as ET


def _prism_obj(name, length, cross_section):
    """Extrude a convex YZ polygon along X; triangulate with outward normals."""
    vertices = [(x, y, z) for x in (-length / 2, length / 2)
                for y, z in cross_section]
    n = len(cross_section)
    polygons = [list(range(n)), list(range(n, 2 * n))]
    polygons += [[i, (i + 1) % n, (i + 1) % n + n, i + n] for i in range(n)]
    center = [sum(v[k] for v in vertices) / len(vertices) for k in range(3)]
    lines = [f'# Deterministic Site {name}; metres; flat outward normals.', f'o {name}']
    lines += ['v ' + ' '.join(f'{a:.12f}' for a in v) for v in vertices]
    triangles = []
    uv_count = 0
    for normal_id, face in enumerate(polygons, 1):
        a, b, c = [vertices[i] for i in face[:3]]
        u, v = [b[k] - a[k] for k in range(3)], [c[k] - a[k] for k in range(3)]
        normal = [u[1]*v[2]-u[2]*v[1], u[2]*v[0]-u[0]*v[2], u[0]*v[1]-u[1]*v[0]]
        if sum(normal[k] * (a[k] - center[k]) for k in range(3)) < 0:
            face.reverse()
            normal = [-a for a in normal]
        magnitude = math.sqrt(sum(a*a for a in normal))
        lines.append('vn ' + ' '.join(f'{a/magnitude:.12f}' for a in normal))
        dominant = max(range(3), key=lambda k: abs(normal[k]))
        axes = (1, 2) if dominant == 0 else ((0, 2) if dominant == 1 else (0, 1))
        uv_ids = {}
        for i in face:
            uv_count += 1
            uv_ids[i] = uv_count
            u, v = vertices[i][axes[0]]/2, vertices[i][axes[1]]/2
            if axes[1] == 2:
                v = -v
            lines.append(f'vt {u:.12f} {v:.12f}')
        for j in range(1, len(face) - 1):
            triangles.append('f ' + ' '.join(f'{i+1}/{uv_ids[i]}/{normal_id}' for i in (face[0], face[j], face[j+1])))
    return '\n'.join(lines + triangles) + '\n'


def _visual_obj(name, quads):
    """Unmerged face vertices keep hard normals/UVs on decorative surfaces."""
    lines = [f'# Site visual-only detail mesh: {name}', f'o {name}']
    for index, quad in enumerate(quads):
        a, b, c = quad[:3]
        u, v = [b[k]-a[k] for k in range(3)], [c[k]-a[k] for k in range(3)]
        normal = [u[1]*v[2]-u[2]*v[1], u[2]*v[0]-u[0]*v[2], u[0]*v[1]-u[1]*v[0]]
        mag = math.sqrt(sum(x*x for x in normal))
        normal = [x/mag for x in normal]
        horizontal = 1 if abs(normal[0]) > .5 else 0
        vertical = 1 if abs(normal[2]) > .5 else 2
        for vertex in quad:
            lines.append('v ' + ' '.join(f'{x:.12f}' for x in vertex))
            lines.append(f'vt {vertex[horizontal]/2:.12f} {(-vertex[vertical] if vertical == 2 else vertex[vertical])/2:.12f}')
        lines.append('vn '+' '.join(f'{x:.12f}' for x in normal))
        for tri in ((0, 1, 2), (0, 2, 3)):
            lines.append('f '+' '.join(f'{index*4+i+1}/{index*4+i+1}/{index+1}' for i in tri))
    return '\n'.join(lines)+'\n'


def house_detail_meshes(p, gable_height):
    """Batched cladding, joinery, glazing and doors; all are collision-free."""
    length, width, height = (p['building_'+k] for k in ('length', 'width', 'height'))
    parts = {name: [] for name in ('cladding', 'trim', 'glass', 'door')}

    def cuboid(kind, center, dims):
        x, y, z = center
        dx, dy, dz = [v/2 for v in dims]
        v = [(x+a*dx, y+b*dy, z+c*dz) for a, b, c in
             ((-1,-1,-1),(-1,1,-1),(1,1,-1),(1,-1,-1),
              (-1,-1,1),(-1,1,1),(1,1,1),(1,-1,1))]
        for ids in ((0,1,2,3),(4,7,6,5),(0,4,5,1),(3,2,6,7),(1,5,6,2),(0,3,7,4)):
            parts[kind].append([v[i] for i in ids])

    def on_wall(kind, axis, sign, horizontal, z, w, h, depth=.025, offset=.025):
        face = (length if axis == 0 else width)/2
        center = [0., 0., z]
        center[axis] = sign*(face+offset)
        center[1-axis] = horizontal
        dims = [w, w, h]
        dims[axis] = depth
        cuboid(kind, center, dims)

    def window(axis, sign, horizontal, z, w, h):
        on_wall('glass', axis, sign, horizontal, z, w, h, .012, .024)
        trim = min(.085, w*.09, h*.09)
        for dy in (-w/2, w/2):
            on_wall('trim', axis, sign, horizontal+dy, z, trim, h+trim, .055, .043)
        for dz in (-h/2, h/2):
            on_wall('trim', axis, sign, horizontal, z+dz, w+trim, trim, .055, .043)
        on_wall('trim', axis, sign, horizontal, z, trim*.65, h, .04, .045)
        on_wall('trim', axis, sign, horizontal, z, w, trim*.65, .04, .045)
        on_wall('trim', axis, sign, horizontal, z+h/2+.025, w+.15, .065, .12, .05)

    # Flush cladding shell; retained original boxes supply all wall collision.
    eps = .003
    parts['cladding'] += [
        [(length/2+eps,-width/2,0),(length/2+eps,width/2,0),(length/2+eps,width/2,height),(length/2+eps,-width/2,height)],
        [(-length/2-eps,width/2,0),(-length/2-eps,-width/2,0),(-length/2-eps,-width/2,height),(-length/2-eps,width/2,height)],
        [(length/2,width/2+eps,0),(-length/2,width/2+eps,0),(-length/2,width/2+eps,height),(length/2,width/2+eps,height)],
        [(-length/2,-width/2-eps,0),(length/2,-width/2-eps,0),(length/2,-width/2-eps,height),(-length/2,-width/2-eps,height)],
    ]
    for axis in (0, 1):
        span = width if axis == 0 else length
        for sign in (-1, 1):
            for horizontal in ((-.30*span,.30*span) if axis == 0 else (-.32*span,0,.32*span)):
                window(axis, sign, horizontal, height*.47, min(1.15,span*.19), min(1.35,height*.34))
            if axis == 0:
                window(axis, sign, 0, -gable_height*.43, min(.65,width*.12), min(.70,gable_height*.37))
            for corner in (-1, 1):
                on_wall('trim', axis, sign, corner*(span/2-.065), height/2, .13, height, .045, .03)
            on_wall('trim', axis, sign, 0, .06, span, .12, .05, .035)
            on_wall('trim', axis, sign, 0, height-.075, span, .15, .04, .025)
    # Road-facing paneled entrance, no door collider and no physical wall cutout.
    door_w, door_h = min(1.05,width*.20), min(2.25,height*.57)
    on_wall('door',0,1,0,height-door_h/2,door_w,door_h,.025,.025)
    for dy in (-door_w/2,door_w/2):
        on_wall('trim',0,1,dy,height-door_h/2,.09,door_h+.06,.06,.04)
    on_wall('trim',0,1,0,height-door_h,door_w+.12,.11,.06,.04)
    for z in (height-door_h*.72,height-door_h*.28):
        for dy in (-door_w*.26,door_w*.26):
            on_wall('trim',0,1,dy,z,.022,door_h*.30,.015,.048)
        for dz in (-door_h*.15,door_h*.15):
            on_wall('trim',0,1,0,z+dz,door_w*.52,.022,.015,.048)
    on_wall('trim',0,1,door_w*.32,height-door_h*.47,.045,.11,.06,.065)
    return {f'site_house_{name}.obj': _visual_obj('site_house_'+name, quads)
            for name, quads in parts.items()}


def _srgb_linear(value):
    return value/12.92 if value <= .04045 else ((value+.055)/1.055)**2.4


def roof_geometry(p, mesh_dir=None):
    """Generate dimensioned meshes: Stonefish supports only scalar mesh scale.

    roof_height is the underside rise from the OUTER eave to the ridge.
    Seat that underside on the rectangular wall's top at y=+/-width/2.
    Miter roof solids vertically at ridge/eaves; thickness is normal to slope.
    """
    span = p['building_width']/2 + p['roof_overhang']
    angle = math.atan2(p['roof_height'], span)
    slope = math.hypot(span, p['roof_height'])
    gable_height = p['roof_height'] * p['building_width']/2 / span
    gable_thickness = min(0.15, p['building_length']/4)
    contents = {'site_gable_end.obj': _prism_obj(
        'site_gable_end', gable_thickness,
        [(-p['building_width']/2, 0), (p['building_width']/2, 0), (0, -gable_height)])}
    for side, label in ((-1, 'negative'), (1, 'positive')):
        # In panel coordinates Rx(side*angle), a vertical thickness offset is
        # (0, -side*t*tan(angle), -t). This gives exact coplanar ridge cuts.
        shift = -side * p['roof_thickness'] * math.tan(angle)
        contents[f'site_roof_{label}.obj'] = _prism_obj(
            f'site_roof_{label}', p['building_length']+2*p['roof_overhang'],
            [(0, 0), (side*slope, 0),
             (side*slope+shift, -p['roof_thickness']), (shift, -p['roof_thickness'])])
    contents.update(house_detail_meshes(p, gable_height))
    bundled = Path(__file__).resolve().parents[1]/'data/meshes/site'
    if mesh_dir is None:
        if all((bundled/name).is_file() and (bundled/name).read_text() == data
               for name, data in contents.items()):
            mesh_dir = bundled
        else:
            # Custom configs are isolated by content: simultaneous launches
            # cannot overwrite each other's geometry or the installed assets.
            digest = hashlib.sha256(''.join(contents.values()).encode()).hexdigest()[:20]
            mesh_dir = Path(tempfile.gettempdir())/'site_site_meshes'/digest
    mesh_dir = Path(mesh_dir).resolve()
    mesh_dir.mkdir(parents=True, exist_ok=True)
    filenames = {}
    for name, data in contents.items():
        path = mesh_dir/name
        if not path.exists() or path.read_text() != data:
            with tempfile.NamedTemporaryFile(mode='w', dir=mesh_dir, prefix='site_', delete=False) as file:
                file.write(data)
                temporary = Path(file.name)
            temporary.replace(path)
        filenames[name] = 'meshes/site/'+name if mesh_dir == bundled else str(path)
    return filenames, dict(roof_half_span=span, roof_angle_deg=math.degrees(angle),
                          roof_slope_length=slope, roof_panel_length=p['building_length']+2*p['roof_overhang'],
                          roof_thickness=p['roof_thickness'], gable_height=gable_height,
                          gable_thickness=gable_thickness,
                          roof_vertical_thickness=p['roof_thickness']/math.cos(angle))


def generate(p, inspection=False, *, mesh_dir=None):
    for key, value in p.items():
        if not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError(f'{key} must be finite')
        if key.startswith('roof_color_'):
            if not 0 <= value <= 1:
                raise ValueError(f'{key} must be in [0, 1]')
            continue
        if key == 'roof_overhang' and value == 0:
            continue
        if key not in ('latitude', 'longitude', 'heading_deg', 'gangway_angle_deg') and value <= 0:
            raise ValueError(f'{key} must be positive')
    if not 0 <= p['gangway_angle_deg'] < 85:
        raise ValueError('gangway_angle_deg must be in [0, 85)')
    if p['timber_tint'] > 1 or p['timber_roughness'] > 1:
        raise ValueError('Timber tint and roughness must be in (0, 1]')
    if int(p['finger_count']) != p['finger_count']:
        raise ValueError('finger_count must be an integer')
    centers = [p['finger_first_center']+i*p['finger_spacing'] for i in range(int(p['finger_count']))]
    if centers[0]-p['finger_width']/2 < 0 or centers[-1]+p['finger_width']/2 > p['pier_length']:
        raise ValueError('Fingers must fit within the pier')
    if p['finger_width'] >= p['finger_spacing'] or p['pier_thickness'] >= p['deck_height']:
        raise ValueError('Finger gaps and deck clearance must be positive')
    if p['road_setback']+p['road_width'] > p['shore_length']:
        raise ValueError('Road must fit on shore')
    # Positive slope is downward from horizontal (20 degrees = 70 from vertical).
    a, yaw = map(math.radians, (p['gangway_angle_deg'], p['heading_deg']))
    run, drop = p['gangway_length']*math.cos(a), p['gangway_length']*math.sin(a)
    h, t = p['deck_height'], p['pier_thickness']
    sh = h+drop
    meshes, roof_report = roof_geometry(p, mesh_dir)
    roof_angle = math.radians(roof_report['roof_angle_deg'])
    root = ET.Element('scenario')
    def add(parent, tag, **attrs):
        return ET.SubElement(parent, tag, {k: str(v) for k, v in attrs.items()})
    def vec(v):
        return ' '.join(f'{x:.9f}' for x in v)
    def world(x, y, z):
        return x*math.cos(yaw)-y*math.sin(yaw), x*math.sin(yaw)+y*math.cos(yaw), z
    add(add(root, 'materials'), 'material', name='SiteSolid', density=2300, restitution=0.1)
    looks = add(root, 'looks')
    for name, rgb in {'Rock':'0.34 0.32 0.27', 'Sand':'0.28 0.25 0.19', 'Road':'0.10 0.11 0.12', 'Wall':'0.82 0.83 0.80', 'Roof':vec(tuple(p.get('roof_albedo_scale', .4)*_srgb_linear(p['roof_color_'+c]) for c in 'rgb'))}.items():
        look = add(looks, 'look', name=name, rgb=rgb, roughness=0.98 if name == 'Roof' else 0.85, metalness=0)
        if name == 'Roof':
            look.set('normal_map', 'textures/site/site_roof_tiles_normal.png')
    add(looks, 'look', name='SiteCladding', rgb='0.82 0.83 0.80',
        texture='textures/site/site_painted_timber.png', roughness=.93, metalness=0)
    for name, rgb, roughness in [('Trim',(.82,.80,.74),.85), ('Glass',(.025,.055,.075),.32), ('Door',(.035,.065,.08),.88)]:
        add(looks, 'look', name='Site'+name, rgb=vec(rgb), roughness=roughness, metalness=0)
    # Installed box UV mode 2 tiles at one repeat per metre, avoiding stretch.
    for name, tint in [('Deck', 1.0), ('DeckWarm', 0.96), ('DeckCool', 1.04), ('Gangway', 1.0)]:
        add(looks, 'look', name=name, gray=min(1.0, p['timber_tint']*tint),
            texture='textures/site/weathered_timber.png',
            roughness=p['timber_roughness'], metalness=0)
    env = add(root, 'environment')
    add(env, 'ned', latitude=p['latitude'], longitude=p['longitude'])
    ocean = add(env, 'ocean')
    add(ocean, 'water', density=1025, jerlov=0.18, temperature=12)
    add(ocean, 'waves', height=0)
    add(ocean, 'particles', enabled='false')
    add(add(ocean, 'current', type='uniform'), 'velocity', xyz='0 0 0')
    atmosphere = add(env, 'atmosphere')
    add(atmosphere, 'sun', azimuth=205, elevation=55)
    add(add(atmosphere, 'wind', type='uniform'), 'velocity', xyz='0 0 0')
    def box(name, dims, pos, look, *, roll=0, pitch=0):
        e = add(root, 'static', name=name, type='box')
        add(e, 'dimensions', xyz=vec(dims))
        add(e, 'material', name='SiteSolid')
        add(e, 'look', name=look, uv_mode=2 if look.startswith('Deck') or look == 'Gangway' else 0)
        add(e, 'world_transform', xyz=vec(world(*pos)), rpy=vec((roll, pitch, yaw)))
    def model(name, filename, pos, look, *, roll=0):
        e = add(root, 'static', name=name, type='model')
        physical = add(e, 'physical')
        add(physical, 'mesh', filename=meshes[filename], scale=1, convex='true')
        add(physical, 'origin', xyz='0 0 0', rpy='0 0 0')
        add(e, 'material', name='SiteSolid')
        add(e, 'look', name=look)
        add(e, 'world_transform', xyz=vec(world(*pos)), rpy=vec((roll, 0, yaw)))

    def decoration(name, filename, pos, look):
        # Stonefish's animated type supports collision-free visuals. A single
        # manual keyframe fixes the object forever; there is no animation node.
        e = add(root, 'animated', name=name, type='model', collisions='false')
        add(e, 'material', name='SiteSolid')
        add(e, 'look', name=look)
        trajectory = add(e, 'trajectory', type='manual')
        add(trajectory, 'keypoint', time=0, xyz=vec(world(*pos)), rpy=vec((0,0,yaw)))
        physical = add(e, 'physical')
        add(physical, 'mesh', filename=meshes[filename], scale=1)
        add(physical, 'origin', xyz='0 0 0', rpy='0 0 0')

    box('Seabed', (p['seabed_size'], p['seabed_size'], 1), (0, 0, p['seabed_depth']+0.5), 'Sand')
    box('Shore', (p['shore_length'], p['shore_width'], p['seabed_depth']+sh), (-run-p['shore_length']/2, 0, (p['seabed_depth']-sh)/2), 'Rock')
    box('Road', (p['road_width'], p['shore_width'], 0.10), (-run-p['road_setback']-p['road_width']/2, 0, -sh+0.049), 'Road')
    box('MainPier', (p['pier_length'], p['pier_width'], t), (p['pier_length']/2, 0, -h+t/2), 'Deck')
    for i, x in enumerate(centers):
        box(f'Finger{i+1:02}', (p['finger_width'], p['finger_length'], t), (x, (p['pier_width']+p['finger_length'])/2, -h+t/2), ('Deck', 'DeckWarm', 'DeckCool')[i % 3])
    # Offset the slab centre down along its normal, aligning both TOP endpoints.
    gt = p['gangway_thickness']
    box('Gangway', (p['gangway_length'], p['gangway_width'], gt), (-run/2-gt*math.sin(a)/2, 0, -h-drop/2+gt*math.cos(a)/2), 'Gangway', pitch=-a)
    for side in (-1, 1):
        x, y = -run-p['shore_length']+p['building_length']/2+1, side*p['building_lateral_offset']
        box(f'Warehouse{side}', (p['building_length'], p['building_width'], p['building_height']), (x, y, -sh-p['building_height']/2), 'Wall')
        wall_top = -sh-p['building_height']
        ridge_z = wall_top-roof_report['gable_height']
        for roof_side, label in ((-1, 'negative'), (1, 'positive')):
            model(f'SiteHouse{side}Roof{label}', f'site_roof_{label}.obj',
                  (x, y, ridge_z), 'Roof', roll=roof_side*roof_angle)
        for end, label in ((-1, 'Back'), (1, 'Front')):
            model(f'SiteHouse{side}Gable{label}', 'site_gable_end.obj',
                  (x+end*(p['building_length']-roof_report['gable_thickness'])/2, y, wall_top), 'SiteCladding')
        for detail in ('cladding', 'trim', 'glass', 'door'):
            decoration(f'SiteHouse{side}{detail.title()}', f'site_house_{detail}.obj',
                       (x, y, wall_top), 'Site'+detail.title())
    if inspection:
        # Optical +Z forward, +X right, +Y down. Rotate with the site heading.
        for name, pos, rpy in [('overhead', (4, 0, -42), (0, 0, math.pi/2)), ('water_level', (-1, 9, -1.2), (math.pi/2, 0, 0.4)), ('gangway', (1, 5, -sh-0.5), (1.2, 0, -0.415)), ('side_view', (-run/2, 6, -h-drop/2), (math.pi/2, 0, 0))]:
            e = add(root, 'sensor', name=name, type='camera', rate=2)
            add(e, 'specs', resolution_x=1000, resolution_y=800, horizontal_fov=75)
            add(e, 'world_transform', xyz=vec(world(*pos)), rpy=vec((rpy[0], rpy[1], rpy[2]+yaw)))
            add(e, 'ros_publisher', topic=f'/site_inspection/{name}')
    if inspection:
        bx = -run-p['shore_length']+p['building_length']/2+1
        by = -p['building_lateral_offset']
        wall_top = -sh-p['building_height']
        views = [
            ('front', (bx+18, by, -sh-3), (bx, by, wall_top)),
            ('back', (bx-15, by, -sh-3), (bx, by, wall_top)),
            ('side', (bx, by-18, -sh-3.5), (bx, by, wall_top)),
            ('overhead', (bx, 0, -sh-48), (bx, 0, -sh)),
            ('closeup', (bx+8, by-8, wall_top-4), (bx, by, wall_top-0.5)),
        ]
        for name, pos, target in views:
            dx, dy, dz = (target[i]-pos[i] for i in range(3))
            rpy = (math.atan2(math.hypot(dx, dy), dz), 0, math.atan2(dx, -dy)+yaw)
            e = add(root, 'sensor', name='site_house_'+name, type='camera', rate=2)
            add(e, 'specs', resolution_x=1200, resolution_y=900, horizontal_fov=65)
            add(e, 'world_transform', xyz=vec(world(*pos)), rpy=vec(rpy))
            add(e, 'ros_publisher', topic='/site_inspection/site_house_'+name)
    ET.indent(root)
    return ET.ElementTree(root), dict(**roof_report, gangway_horizontal_run=run, gangway_drop=drop, shore_height=sh, pier_deck_elevation=h, road_elevation=sh+0.001, gangway_shore_endpoint=list(world(-run, 0, -sh)), gangway_pier_endpoint=list(world(0, 0, -h)), finger_centers=centers, static_count=len(root.findall('static')))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--inspection-cameras', action='store_true')
    parser.add_argument('--mesh-dir', type=Path, help='Explicit asset output directory; otherwise reuse bundled meshes or an isolated cache')
    args = parser.parse_args()
    tree, report = generate(json.loads(args.config.read_text()), args.inspection_cameras,
                            mesh_dir=args.mesh_dir)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    tree.write(args.output, encoding='utf-8', xml_declaration=True)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
