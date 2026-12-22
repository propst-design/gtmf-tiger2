"""Analyze TIGR_2.obj:
1) Check orientation (which way does the gun barrel point? +Z or -Z? Left/right X?)
2) Separate connected components inside правая_гусеница and левая_гусеница (wheels, sprocket, idler, track links!)
3) Classify all 265 objects into Graviteam chunks (d_hull, d_head, d_gunmask, d_gun/d_barrel, hatches, wheels, etc.)
4) Inspect bump_pz6h1_norsp & reg_pz6h1_dift channel layout from vanilla tex_techn.flatdata!
"""
import struct, os, sys
import numpy as np
from collections import defaultdict, deque

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from azp3 import extract_by_name

# 1. Inspect vanilla bump_pz6h1_norsp DXT5 mip (e.g. 64x32) to see which channels hold normal X, Y, Z and specular!
def decode_dxt5_block(blk):
    # Alpha (8 bytes): a0, a1, 48-bit 3-bit indices
    a0, a1 = blk[0], blk[1]
    acode = int.from_bytes(blk[2:8], 'little')
    if a0 > a1:
        atab = [a0, a1, (6*a0+a1)//7, (5*a0+2*a1)//7, (4*a0+3*a1)//7, (3*a0+4*a1)//7, (2*a0+5*a1)//7, (a0+6*a1)//7]
    else:
        atab = [a0, a1, (4*a0+a1)//5, (3*a0+2*a1)//5, (2*a0+3*a1)//5, (a0+4*a1)//5, 0, 255]
    # Color (8 bytes): c0, c1 RGB565, 32-bit 2-bit indices
    c0, c1, ccode = struct.unpack_from('<HHI', blk, 8)
    def rgb565(c):
        return (((c >> 11) & 31) * 255 // 31, ((c >> 5) & 63) * 255 // 63, (c & 31) * 255 // 31)
    r0, g0, b0 = rgb565(c0)
    r1, g1, b1 = rgb565(c1)
    ctab = [(r0,g0,b0), (r1,g1,b1), ((2*r0+r1)//3,(2*g0+g1)//3,(2*b0+b1)//3), ((r0+2*r1)//3,(g0+2*g1)//3,(b0+2*b1)//3)]
    out = []
    for i in range(16):
        ai = (acode >> (3*i)) & 7
        ci = (ccode >> (2*i)) & 3
        r, g, b = ctab[ci]
        out.append((r, g, b, atab[ai]))
    return out

norsp = extract_by_name('data/common/shared/packed_data/tex_techn.flatdata', 'bump_pz6h1_norsp', typ='texture')
mcnt = struct.unpack_from('<I', norsp, 0x80)[0]
# Pick mip 7 (128x64)
w, h, moff = struct.unpack_from('<HHI', norsp, 0x88 + 7*8)
print(f"=== bump_pz6h1_norsp mip 7: {w}x{h} @ {hex(0x2000+moff)} ===")
px = []
base = 0x2000 + moff
for bi in range((w//4)*(h//4)):
    px.extend(decode_dxt5_block(norsp[base + bi*16 : base + (bi+1)*16]))
arr = np.array(px, dtype=np.float32)
print("  channel means (R, G, B, A):", np.round(arr.mean(axis=0), 1))
print("  channel stds  (R, G, B, A):", np.round(arr.std(axis=0), 1))
print("  channel mins  (R, G, B, A):", arr.min(axis=0))
print("  channel maxs  (R, G, B, A):", arr.max(axis=0))
# Check if R=Nx, G=Ny, B=Nz (centered ~128, 128, 255) or R=spec, G=Ny, A=Nx (DXT5nm)!
print("  percentiles 50% (R, G, B, A):", np.percentile(arr, 50, axis=0))

# 2. Parse TIGR_2.obj and inspect connected components of left/right track assemblies!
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
print(f"\n=== TIGR_2.obj orientation check ===")
for nm in ['.башня_Cube.002', '.маска_Cylinder.007', '.ствол_Cylinder.041', 'Cube.019_Cube.022']:
    tris = obj_tris[nm]
    idx = np.unique(np.array(tris).ravel())
    pts = V[idx]
    print(f"  {nm:28s}: min={np.round(pts.min(0),3)} max={np.round(pts.max(0),3)} ctr={np.round(pts.mean(0),3)}")

# Connected components of левая_гусеница_Cube.021!
print("\n=== Connected components of левая_гусеница_Cube.021 ===")
tris = obj_tris['левая_гусеница_Cube.021']
adj = defaultdict(list)
for ti, (a, b, c) in enumerate(tris):
    adj[a].append(ti); adj[b].append(ti); adj[c].append(ti)
visited = [False] * len(tris)
comps = []
for ti in range(len(tris)):
    if visited[ti]: continue
    q = deque([ti])
    visited[ti] = True
    ctris = []
    cverts = set()
    while q:
        u = q.popleft()
        ctris.append(u)
        for v in tris[u]:
            cverts.add(v)
            for nb in adj[v]:
                if not visited[nb]:
                    visited[nb] = True
                    q.append(nb)
    pts = V[list(cverts)]
    mn, mx = pts.min(0), pts.max(0)
    comps.append((len(ctris), mn, mx, mx - mn))

comps.sort(key=lambda x: -x[0])
print(f"Total connected components in левая_гусеница_Cube.021: {len(comps)}")
# Group components by tri count!
by_tcnt = defaultdict(list)
for tc, mn, mx, sz in comps:
    by_tcnt[tc].append((mn, mx, sz))
print("Component groups by triangle count (top 20):")
for tc, lst in sorted(by_tcnt.items(), key=lambda kv: (-len(kv[1])*kv[0], -kv[0]))[:20]:
    sample_mn, sample_mx, sample_sz = lst[0]
    ys = [(m[1]+x[1])/2 for m,x,_ in lst]
    zs = [(m[2]+x[2])/2 for m,x,_ in lst]
    print(f"  count={len(lst):3d} x {tc:5d} tris (tot={len(lst)*tc:6d}) | sample sz={np.round(sample_sz,3)} y_ctr=[{min(ys):.3f}..{max(ys):.3f}] z_ctr=[{min(zs):.3f}..{max(zs):.3f}]")
