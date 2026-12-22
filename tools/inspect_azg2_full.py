"""Inspect ALL details of pz6h1.go2 and pz6_wheel1.go2 so our AZG2 compiler is 100% bit-accurate."""
import struct, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from azp3 import extract_by_name

m = extract_by_name('data/common/shared/packed_data/gos_techn.flatdata', 'pz6h1', typ='mesh')
u = struct.unpack_from('<20I', m, 0)
ch_off, ch_cnt = u[2], u[3]
mat_off, mat_cnt = u[4], u[5]
mtx_off, mtx_cnt = u[6], u[7]
geo_off, geo_cnt = u[10], u[11]
itab_off, itab_cnt = u[12], u[13]
hash_off, hash_cnt = u[16], u[17]

print(f"pz6h1.go2 header: sz={hex(u[1])} ch@{hex(ch_off)}({ch_cnt}) mat@{hex(mat_off)}({mat_cnt}) mtx@{hex(mtx_off)}({mtx_cnt}) geo@{hex(geo_off)}({geo_cnt}) itab@{hex(itab_off)}({itab_cnt}) hash@{hex(hash_off)}({hash_cnt})")
print(f"header u[8..9]={u[8:10]} u[14..15]={u[14:16]} u[18..19]={u[18:20]}")

# Inspect first 30 chunks & key chunks (d_hull, d_head, d_gunmask, d_gun, d_barrel, s_wheel*, s_gun*)
# Chunk struct (320 bytes):
#   0x00..0x1f: name[32]
#   0x20: i0 (mtx_idx or flags! Earlier: s_root=-1, d_hull=-1, d_mgun_hatch=0x80000000, d_drv_hatch=0x80000001, d_head=0x80000002!)
#         WAIT A SECOND!! 0x80000000 | mtx_idx!!
#         Let's verify! 0x80000000 -> matrix 0! 0x80000001 -> matrix 1! 0x80000002 -> matrix 2!
#         And s_root=-1, d_hull=-1 have NO matrix (identity!)! That's why mtx_cnt=194 for 197 chunks!
#   0x24: i1 = nlods (0 for helper/empty, 4 for 4 LODs)
#   0x28: i2 = parent_idx (-1 for root)
#   0x2c: i3 = first_child_idx
#   0x30: i4 = num_children
#   0x34..0x3f: ?
#   0x40..0x7f (64 bytes): LOD 0 descriptor (for pz6h1: PNTl! for pz6_wheel1: GXT2 LOD 0!)
#     +0x00: vcnt, icnt, voff, ioff
#     +0x10: geo_idx (0, 1, 2, 3), flags/mat (-1), 0, 0
#     +0x20: bbox_center (x, y, z, 0)
#     +0x30: bbox_half   (hx, hy, hz, 0)
#   0x80..0xbf (64 bytes): LOD 1 descriptor!
#   0xc0..0xff (64 bytes): LOD 2 descriptor!
#   0x100..0x13f (64 bytes): LOD 3 descriptor!
# OMG! 0x40 + 4 * 0x40 = 0x140 = 320 bytes!! EXACT!!

chunks = []
for i in range(ch_cnt):
    c = m[ch_off + i*320 : ch_off + (i+1)*320]
    name = c[:32].split(b'\0',1)[0].decode('ascii','ignore')
    mtx_tag, nlods, parent, fchild, nchild, u5, u6, u7 = struct.unpack_from('<8i', c, 0x20)
    lods = []
    for l in range(4):
        lo = 0x40 + l * 64
        vc, ic, vo, io, gidx, gflg, r0, r1 = struct.unpack_from('<8i', c, lo)
        cx, cy, cz, cw, hx, hy, hz, hw = struct.unpack_from('<8f', c, lo + 32)
        if vc or ic or gidx:
            lods.append((l, vc, ic, vo, io, gidx, gflg, (round(cx,3),round(cy,3),round(cz,3)), (round(hx,3),round(hy,3),round(hz,3))))
    chunks.append((i, name, mtx_tag, nlods, parent, fchild, nchild, u5, u6, u7, lods))

print("\n=== Key chunks in pz6h1.go2 ===")
for ch in chunks:
    i, name, mtx_tag, nlods, parent, fchild, nchild, u5, u6, u7, lods = ch
    if i < 12 or any(k in name for k in ['head', 'gun', 'barrel', 'hull', 'wheel', 'star', 'lazy', 'shot', 'sight', 'engine', 'ammo', 'fuel', 'pricep', 'water']):
        mtx_idx = (mtx_tag & 0x7fffffff) if (mtx_tag & 0x80000000) and mtx_tag != -1 else -1
        pos_str = ""
        if 0 <= mtx_idx < mtx_cnt:
            mat = struct.unpack_from('<16f', m, mtx_off + mtx_idx * 64)
            # Check whether translation is row 3 (mat[12..14]) or col 3 (mat[3,7,11])
            pos_str = f"T=({mat[12]:.3f},{mat[13]:.3f},{mat[14]:.3f}) diag=({mat[0]:.2f},{mat[5]:.2f},{mat[10]:.2f})"
        pname = chunks[parent][1] if 0 <= parent < len(chunks) else 'NONE'
        print(f"  [{i:3d}] {name:24s} parent={pname:14s}({parent:3d}) nlods={nlods} mtx={mtx_idx:3d} {pos_str}")
        if name in ('d_hull', 'd_head', 'd_gunmask', 'd_gun', 'd_barrel'):
            for ld in lods:
                print(f"        LOD{ld[0]}: vc={ld[1]} ic={ld[2]} vo={ld[3]} io={ld[4]} gidx={ld[5]} gflg={ld[6]} ctr={ld[7]} half={ld[8]}")

# Check all chunk names in pz6h1 that are referenced in pz6h1_td1.json!
import json
td1 = json.load(open('tiger2_mod/work/pz6h1_td1.json'))
chunk_set = {c[1] for c in chunks}
refs = set()
def walk(x):
    if isinstance(x, str):
        if x in chunk_set:
            refs.add(x)
    elif isinstance(x, list):
        for y in x: walk(y)
    elif isinstance(x, dict):
        for y in x.values(): walk(y)
walk(td1)
print(f"\nChunks in pz6h1.go2 referenced by pz6h1_td1.json ({len(refs)} of {len(chunk_set)}):")
print(" ", sorted(refs))
