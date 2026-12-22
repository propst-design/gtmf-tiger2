"""Inspect pz6h1_td1.json rig (wheels, cpillars, col_bounds, heads, weapons, addins)
and classify all 265 objects of TIGR_2.obj into hull / turret / mantlet / barrel / running-gear."""
import json, os, sys
import numpy as np
from collections import defaultdict, deque

td1 = json.load(open('tiger2_mod/work/pz6h1_td1.json'))
for tname in ('wheels', 'cpillars', 'col_bounds', 'heads', 'weapons', 'addins', 'detachable'):
    if tname in td1['tables']:
        t = td1['tables'][tname]
        print(f"=== pz6h1 table: {tname} ({len(t['rows'])} rows, fmt={t['fmt']}) ===")
        for r in t['rows'][:6]:
            print(" ", r)
        if len(t['rows']) > 6:
            print(f"  ... ({len(t['rows'])-6} more rows)")

# Now classify ALL 265 objects of TIGR_2.obj!
obj_path = r'C:\Users\wrrr0\Documents\my\tank-tiger-2\source\TIGR_2.obj'
verts = []
obj_tris = defaultdict(list)
cur = None
with open(obj_path, 'r', encoding='utf-8', errors='ignore') as f:
    for line in f:
        if line.startswith('v '):
            p = line.split()
            verts.append((float(p[1]), float(p[2]), float(p[3])))
        elif line.startswith('o '):
            cur = line[2:].strip()
        elif line.startswith('f ') and cur:
            toks = line.split()[1:]
            vis = [int(t.split('/')[0]) - 1 for t in toks]
            for k in range(1, len(vis) - 1):
                obj_tris[cur].append((vis[0], vis[k], vis[k+1]))

V = np.array(verts, dtype=np.float64)

# Get turret (.башня_Cube.002), mantlet (.маска_Cylinder.007), barrel (.ствол_Cylinder.041), hull (Cube.019_Cube.022) bounds
def obj_bbox(nm):
    idx = np.unique(np.array(obj_tris[nm]).ravel())
    pts = V[idx]
    return pts.min(0), pts.max(0)

t_mn, t_mx = obj_bbox('.башня_Cube.002')
m_mn, m_mx = obj_bbox('.маска_Cylinder.007')
b_mn, b_mx = obj_bbox('.ствол_Cylinder.041')
h_mn, h_mx = obj_bbox('Cube.019_Cube.022')
print(f"\n=== TIGR_2 Key BBoxes (model units) ===")
print(f"  HULL:    x=[{h_mn[0]:.3f},{h_mx[0]:.3f}] y=[{h_mn[1]:.3f},{h_mx[1]:.3f}] z=[{h_mn[2]:.3f},{h_mx[2]:.3f}]")
print(f"  TURRET:  x=[{t_mn[0]:.3f},{t_mx[0]:.3f}] y=[{t_mn[1]:.3f},{t_mx[1]:.3f}] z=[{t_mn[2]:.3f},{t_mx[2]:.3f}]")
print(f"  MANTLET: x=[{m_mn[0]:.3f},{m_mx[0]:.3f}] y=[{m_mn[1]:.3f},{m_mx[1]:.3f}] z=[{m_mn[2]:.3f},{m_mx[2]:.3f}]")
print(f"  BARREL:  x=[{b_mn[0]:.3f},{b_mx[0]:.3f}] y=[{b_mn[1]:.3f},{b_mx[1]:.3f}] z=[{b_mn[2]:.3f},{b_mx[2]:.3f}]")

# Classify all 265 objects!
# Note: Turret sits above y >= 0.566, z in [-0.72, +0.43], x in [-0.45, +0.45]
# Mantlet & barrel are z > 0.40, y > 0.60
# Let's check objects whose y_min >= 0.57 (everything sitting ON or ABOVE the turret ring!)
turret_objs = []
mantlet_objs = []
barrel_objs = []
hull_objs = []
track_objs = []
grille_objs = []

for nm, tris in obj_tris.items():
    if 'гусеница' in nm:
        track_objs.append((nm, len(tris)))
        continue
    mn, mx = obj_bbox(nm)
    ctr = (mn + mx) / 2
    if nm == '.ствол_Cylinder.041':
        barrel_objs.append((nm, len(tris), mn, mx))
    elif nm == '.маска_Cylinder.007' or (ctr[1] > 0.62 and ctr[2] > 0.43 and abs(ctr[0]) < 0.15):
        mantlet_objs.append((nm, len(tris), mn, mx))
    elif nm == '.башня_Cube.002' or (mn[1] >= 0.58 and ctr[2] >= -0.72 and ctr[2] <= 0.44 and abs(ctr[0]) <= 0.44):
        turret_objs.append((nm, len(tris), mn, mx))
    elif nm in ('Plane.006_Plane.005', 'Plane.004_Plane', 'Plane_Plane.003', 'Plane.002_Plane.010'):
        grille_objs.append((nm, len(tris), mn, mx))
    else:
        hull_objs.append((nm, len(tris), mn, mx))

print(f"\n=== Classification Summary ===")
print(f"  Tracks:  {len(track_objs)} objs, {sum(x[1] for x in track_objs)} tris")
print(f"  Grilles: {len(grille_objs)} objs, {sum(x[1] for x in grille_objs)} tris (will replace with low-poly quads!)")
print(f"  Barrel:  {len(barrel_objs)} objs, {sum(x[1] for x in barrel_objs)} tris -> {[x[0] for x in barrel_objs]}")
print(f"  Mantlet: {len(mantlet_objs)} objs, {sum(x[1] for x in mantlet_objs)} tris -> {[x[0] for x in mantlet_objs]}")
print(f"  Turret:  {len(turret_objs)} objs, {sum(x[1] for x in turret_objs)} tris")
print(f"  Hull:    {len(hull_objs)} objs, {sum(x[1] for x in hull_objs)} tris")

# Check boundary objects near y=0.56..0.62 so nothing from turret accidentally stays on hull or vice versa!
print("\n=== Boundary objects (ctr_y in [0.55, 0.64]) ===")
for nm, tris in obj_tris.items():
    if 'гусеница' in nm: continue
    mn, mx = obj_bbox(nm)
    ctr = (mn + mx) / 2
    if 0.55 <= ctr[1] <= 0.64:
        cls = 'TURRET' if any(x[0]==nm for x in turret_objs) else ('MANTLET' if any(x[0]==nm for x in mantlet_objs) else ('GRILLE' if any(x[0]==nm for x in grille_objs) else 'HULL'))
        print(f"  [{cls:7s}] {len(tris):6d} tris | y=[{mn[1]:.3f},{mx[1]:.3f}] z=[{mn[2]:.3f},{mx[2]:.3f}] x=[{mn[0]:.3f},{mx[0]:.3f}] | {nm}")

# Print exact wheel centers from левая_гусеница_Cube.021!
print("\n=== Exact wheel / sprocket / idler centers in левая_гусеница_Cube.021 ===")
tris = obj_tris['левая_гусеница_Cube.021']
adj = defaultdict(list)
for ti, (a, b, c) in enumerate(tris):
    adj[a].append(ti); adj[b].append(ti); adj[c].append(ti)
visited = [False] * len(tris)
wheels_info = []
for ti in range(len(tris)):
    if visited[ti]: continue
    q = deque([ti]); visited[ti] = True
    ctris, cverts = [], set()
    while q:
        u = q.popleft(); ctris.append(u)
        for v in tris[u]:
            cverts.add(v)
            for nb in adj[v]:
                if not visited[nb]:
                    visited[nb] = True; q.append(nb)
    pts = V[list(cverts)]
    mn, mx = pts.min(0), pts.max(0)
    sz = mx - mn
    ctr = (mn + mx) / 2
    # Wheels/sprocket/idler have sz_y > 0.15 and sz_z > 0.15
    if sz[1] > 0.15 and sz[2] > 0.15:
        wheels_info.append((len(ctris), ctr, sz))
wheels_info.sort(key=lambda w: -w[1][2])
for tc, ctr, sz in wheels_info:
    print(f"  {tc:5d} tris | ctr=({ctr[0]:.4f}, {ctr[1]:.4f}, {ctr[2]:.4f}) | sz=({sz[0]:.4f}, {sz[1]:.4f}, {sz[2]:.4f})")
