"""Full Tiger II (Henschel) asset converter & mod packer for Graviteam Tactics: Mius-Front.
Converts C:/Users/wrrr0/Documents/my/tank-tiger-2/source/TIGR_2.obj + textures into:
  - data/addons/tiger2/shared/packed_data/gos_tiger2.flatdata  (pz6b, pz6b_wheel1_l/r, pz6b_wheel2, pz6b_star, pz6b_lazy, tr_pz6b, pz6b_ostov)
  - data/addons/tiger2/shared/packed_data/tex_tiger2.flatdata  (reg_pz6b_dift, bump_pz6b_norsp, reg_pz6b_ostov_dift)
  - data/addons/tiger2/shared/packed_data/phys_tiger2.flatdata (arm_pz6b_dift - 512x512 ATF1ART8 historical Henschel armor)
  - data/addons/tiger2/shared/packed_data/tabs_tiger2.flatdata (techn_pz6b, common_res_mod, ammo, ostovs, div_units_ger, qbattle, ui_params)
  - data/addons/tiger2/loc_eng/packed_data/text_loc.flatdata
"""
import os, sys, json, copy, math, struct, shutil
from collections import defaultdict, deque
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from azp3 import crc_azp3_check, extract_by_name, write_azp3
from azcf import parse_azcf, write_azcf
from aztx import parse_aztx, write_aztx
from atf1 import build_tiger2_textures, encode_art8
from azg2 import build_azg2, compute_tangents_and_normals
from build_phase1 import (
    MOD_DIR, build_desc_addpack, build_ammo, build_div_units_ger,
    build_qbattle, build_text_loc, register_in_paths_cfgpack, td1_json_to_azcf,
)

OBJ_PATH = r'C:\Users\wrrr0\Documents\my\tank-tiger-2\source\TIGR_2.obj'
TEX_SRC  = r'C:\Users\wrrr0\Documents\my\tank-tiger-2\textures'

# Historical Tiger II scale & alignment to GRAVITECH3 (DirectX LH: +X right, +Y up, +Z forward)
# At SCALE = 3.36:
#   Hull length = 7.43 m (historical 7.38 m), total length w/ KwK 43 = 10.13 m (historical 10.286 m),
#   Height (track bottom to cupola) = 3.10 m (historical 3.09 m), width = 3.85 m, wheel diam = 0.842 m.
# At Y_OFFSET = -1.29:
#   Road wheel center T_y = -0.773 m, wheel bottom = -1.194 m (matches vanilla pz6h1 -1.199 & pz5dl -1.194!).
SCALE = 3.36
Y_OFFSET = -1.29

# Armor plate tile palette in our 512x512 ATF1ART8 armor map (16x16 grid of 32x32 tiles):
# Each tile (tx, ty) has uniform thickness (mm) and zone (0..3), and L0 triangles map into tile center!
ARMOR_MAX_MM = 185.0
ARMOR_TILES = {
    'turret_front': (0, 0, 185.0, 0),  # 185 mm Henschel turret face / mantlet
    'hull_ufp':     (1, 0, 150.0, 0),  # 150 mm @ 50 deg upper glacis
    'hull_lfp':     (2, 0, 100.0, 0),  # 100 mm @ 50 deg lower glacis
    'turret_side':  (3, 0,  80.0, 1),  # 80 mm @ 21 deg turret side/rear
    'hull_side':    (4, 0,  80.0, 1),  # 80 mm hull side
    'hull_rear':    (5, 0,  80.0, 1),  # 80 mm @ 30 deg hull rear
    'roof':         (6, 0,  40.0, 2),  # 40 mm hull/turret roof
    'belly':        (7, 0,  35.0, 2),  # 25-40 mm belly
    'barrel':       (8, 0,  45.0, 3),  # 45 mm heavy gun barrel
    'wheel':        (9, 0,  35.0, 3),  # 35 mm steel-rimmed road wheel
    'cupola':       (10,0, 100.0, 1),  # 100 mm commander cupola
}

def build_armor_map_art8() -> bytes:
    """Build 512x512 ATF1ART8 armor map with 32x32 clean constant tiles for each Tiger II armor plate."""
    W = H = 512
    thick = np.full((H, W), 80.0, dtype=np.float32)
    zone  = np.ones((H, W), dtype=np.uint8)
    for name, (tx, ty, mm, z) in ARMOR_TILES.items():
        x0, x1 = tx * 32, (tx + 1) * 32
        y0, y1 = ty * 32, (ty + 1) * 32
        thick[y0:y1, x0:x1] = mm
        zone[y0:y1, x0:x1] = z
    return encode_art8(thick, zone, ARMOR_MAX_MM)

def tile_uv(tile_name: str):
    tx, ty, _, _ = ARMOR_TILES[tile_name]
    u = (tx * 32 + 16.0) / 512.0
    v = (ty * 32 + 16.0) / 512.0
    return u, v

def load_obj_full(path: str):
    """Parse OBJ into positions, UVs, normals, and per-object triangulated face tuples (vi, vti, vni)."""
    vs, vts, vns = [], [], []
    objs = defaultdict(list)
    cur = 'default'
    with open(path, 'r', encoding='utf-8', errors='ignore') as f:
        for line in f:
            if line.startswith('v '):
                p = line.split()
                vs.append((float(p[1]), float(p[2]), float(p[3])))
            elif line.startswith('vt '):
                p = line.split()
                vts.append((float(p[1]), float(p[2])))
            elif line.startswith('vn '):
                p = line.split()
                vns.append((float(p[1]), float(p[2]), float(p[3])))
            elif line.startswith('o '):
                cur = line[2:].strip()
            elif line.startswith('f '):
                toks = line.split()[1:]
                fv = []
                for t in toks:
                    sp = t.split('/')
                    vi  = int(sp[0]) - 1
                    vti = int(sp[1]) - 1 if len(sp) > 1 and sp[1] else -1
                    vni = int(sp[2]) - 1 if len(sp) > 2 and sp[2] else -1
                    fv.append((vi, vti, vni))
                for k in range(1, len(fv) - 1):
                    objs[cur].append((fv[0], fv[k], fv[k+1]))
    return (
        np.array(vs, dtype=np.float64),
        np.array(vts, dtype=np.float64) if vts else np.zeros((1, 2)),
        np.array(vns, dtype=np.float64) if vns else np.zeros((1, 3)),
        objs,
    )

def to_gt_coords(pts: np.ndarray) -> np.ndarray:
    """Convert OBJ right-hand (+X left, +Y up, +Z fwd) model units -> Graviteam LH (+X right, +Y up, +Z fwd) meters."""
    out = np.empty_like(pts, dtype=np.float64)
    out[:, 0] = -pts[:, 0] * SCALE
    out[:, 1] =  pts[:, 1] * SCALE + Y_OFFSET
    out[:, 2] =  pts[:, 2] * SCALE
    return out

def build_mesh_arrays(V_gt, VT, VN_gt, face_list, pivot=(0.0, 0.0, 0.0), atlas_mode='auto'):
    """Build deduplicated local-space (pos, uv, nrm, tris) with flipped winding (a, c, b) for X-mirror
    and clean 4096x2048 atlas UV mapping:
      - Tile 0 (Hull):       left half  U=[0.000..0.500], V=[0.000..1.000] (exact original BaseC!)
      - Tile 3 / Wheels:     top-right  U=[0.505..0.995], V=[0.005..0.740] (clean seamless Ambush Camo!)
      - Tracks ('track'):    bot-rightL U=[0.505..0.745], V=[0.755..0.995] (dark weathered manganese steel!)
    """
    px, py, pz = pivot
    vmap = {}
    pos_l, uv_l, nrm_l = [], [], []
    tris = []
    has_vn = len(VN_gt) > 1
    for (a, b, c) in face_list:
        us = [VT[v[1], 0] for v in (a, c, b) if v[1] >= 0]
        vs = [VT[v[1], 1] for v in (a, c, b) if v[1] >= 0]
        tile_u = math.floor(min(us) + 1e-5) if us else 0
        tile_v = math.floor(min(vs) + 1e-5) if vs else 0
        # Flip winding (a, c, b) because X was negated!
        tri_idx = []
        for (vi, vti, vni) in (a, c, b):
            key = (vi, vti, vni, tile_u, tile_v, atlas_mode)
            idx = vmap.get(key)
            if idx is None:
                idx = len(pos_l)
                vmap[key] = idx
                p = V_gt[vi]
                pos_l.append((p[0] - px, p[1] - py, p[2] - pz))
                if vti >= 0:
                    u0 = max(0.0, min(1.0, float(VT[vti, 0] - tile_u)))
                    v0 = max(0.0, min(1.0, float(1.0 - (VT[vti, 1] - tile_v))))
                    if atlas_mode == 'track':
                        uu = 0.505 + u0 * 0.240
                        vv = 0.755 + v0 * 0.240
                    elif atlas_mode == 'camo' or (atlas_mode == 'auto' and tile_u >= 1):
                        uu = 0.505 + u0 * 0.490
                        vv = 0.005 + v0 * 0.735
                    else:
                        # Tile 0 (Hull): exact original BaseC in left half of 4096x2048 atlas!
                        uu = u0 * 0.499
                        vv = v0
                    uv_l.append((uu, vv))
                else:
                    uv_l.append((0.75, 0.35))
                if has_vn and vni >= 0:
                    nrm_l.append(VN_gt[vni])
                else:
                    nrm_l.append((0.0, 1.0, 0.0))
            tri_idx.append(idx)
        if tri_idx[0] != tri_idx[1] and tri_idx[1] != tri_idx[2] and tri_idx[0] != tri_idx[2]:
            tris.append(tri_idx)
    if not tris:
        return None
    pos = np.array(pos_l, dtype=np.float32)
    uv  = np.array(uv_l, dtype=np.float32)
    tris_arr = np.array(tris, dtype=np.int32)
    nrm = np.array(nrm_l, dtype=np.float32) if has_vn else None
    if nrm is not None:
        lens = np.linalg.norm(nrm, axis=1, keepdims=True)
        nrm = np.where(lens > 1e-6, nrm / np.maximum(lens, 1e-6), np.array([0.0, 1.0, 0.0], dtype=np.float32))
    return {'pos': pos, 'uv': uv, 'nrm': nrm, 'tris': tris_arr}

def vertex_cluster_decimate(mesh: dict, grid_size: float) -> dict:
    """Seam-safe & hard-edge-safe UV-preserving vertex clustering decimation for L2/L3 LODs.
    Never welds vertices across UV seams, atlas region boundaries, or sharp (>45 deg) armor faces."""
    if mesh is None or len(mesh['tris']) < 32:
        return mesh
    pos = mesh['pos']
    uv  = mesh['uv']
    tris = mesh['tris']
    nrm = mesh.get('nrm')
    qpos = np.round(pos / grid_size).astype(np.int32)
    quv  = np.round(uv * 64.0).astype(np.int32)
    # Atlas region tag (0=hull left, 1=camo top-right, 2=track bot-rightL, 3=grille bot-rightR)
    reg = np.where(uv[:, 0] < 0.5, 0, np.where(uv[:, 1] < 0.75, 1, np.where(uv[:, 0] < 0.75, 2, 3))).astype(np.int32)[:, None]
    if nrm is not None:
        qnrm = np.round(nrm * 3.0).astype(np.int32)
        keys = np.hstack([qpos, quv, qnrm, reg])
    else:
        keys = np.hstack([qpos, quv, reg])
    _, first_idx, inv = np.unique(keys, axis=0, return_index=True, return_inverse=True)
    n_new = len(first_idx)
    new_pos = np.zeros((n_new, 3), dtype=np.float64)
    new_uv  = np.zeros((n_new, 2), dtype=np.float64)
    counts  = np.zeros((n_new, 1), dtype=np.float64)
    np.add.at(new_pos, inv, pos)
    np.add.at(new_uv, inv, uv)
    np.add.at(counts, inv, 1.0)
    new_pos = (new_pos / counts).astype(np.float32)
    new_uv  = (new_uv / counts).astype(np.float32)
    new_nrm = None
    if nrm is not None:
        nn = np.zeros((n_new, 3), dtype=np.float64)
        np.add.at(nn, inv, nrm)
        nl = np.linalg.norm(nn, axis=1, keepdims=True)
        new_nrm = np.where(nl > 1e-6, nn / np.maximum(nl, 1e-6), np.array([0.0, 1.0, 0.0])).astype(np.float32)

    new_tris = inv[tris]
    valid = (new_tris[:, 0] != new_tris[:, 1]) & (new_tris[:, 1] != new_tris[:, 2]) & (new_tris[:, 0] != new_tris[:, 2])
    new_tris = new_tris[valid]
    if len(new_tris) == 0:
        return mesh
    used = np.unique(new_tris.ravel())
    remap = np.full(n_new, -1, dtype=np.int32)
    remap[used] = np.arange(len(used), dtype=np.int32)
    return {
        'pos': new_pos[used],
        'uv': new_uv[used],
        'nrm': new_nrm[used] if new_nrm is not None else None,
        'tris': remap[new_tris],
    }

def make_grille_quad(V_gt, VT, face_list, pivot=(0.0, 0.0, 0.0)):
    """Replace an overly-subdivided flat engine deck grille (11k-16k tris) with a clean 2-tri textured quad
    mapped directly into our 4096x2048 atlas engine-grille louvre zone (U=[0.76..0.99], V=[0.76..0.99])."""
    vis = [v[0] for tri in face_list for v in tri]
    pts = V_gt[vis] - np.array(pivot)
    mn, mx = pts.min(0), pts.max(0)
    y = float(pts[:, 1].mean())
    u0, u1, v0, v1 = 0.76, 0.99, 0.76, 0.99
    pos = np.array([
        [mn[0], y, mn[2]],
        [mx[0], y, mn[2]],
        [mx[0], y, mx[2]],
        [mn[0], y, mx[2]],
    ], dtype=np.float32)
    uv = np.array([[u0, v1], [u1, v1], [u1, v0], [u0, v0]], dtype=np.float32)
    nrm = np.tile(np.array([[0.0, 1.0, 0.0]], dtype=np.float32), (4, 1))
    tris = np.array([[0, 2, 1], [0, 3, 2]], dtype=np.int32)
    return {'pos': pos, 'uv': uv, 'nrm': nrm, 'tris': tris}

def merge_meshes(mesh_list):
    mesh_list = [m for m in mesh_list if m is not None and len(m['tris']) > 0]
    if not mesh_list:
        return None
    pos_all, uv_all, nrm_all, tris_all = [], [], [], []
    voff = 0
    all_have_nrm = all(m.get('nrm') is not None for m in mesh_list)
    for m in mesh_list:
        pos_all.append(m['pos'])
        uv_all.append(m['uv'])
        if all_have_nrm:
            nrm_all.append(m['nrm'])
        tris_all.append(m['tris'] + voff)
        voff += len(m['pos'])
    return {
        'pos': np.concatenate(pos_all, axis=0),
        'uv': np.concatenate(uv_all, axis=0),
        'nrm': np.concatenate(nrm_all, axis=0) if all_have_nrm else None,
        'tris': np.concatenate(tris_all, axis=0),
    }

def assign_ballistic_uvs(mesh: dict, role: str) -> dict:
    """Assign each L0 collision triangle its exact historical Tiger II Henschel armor tile UV!"""
    # Unshare vertices per triangle so each face gets crisp constant tile UV (no interpolation across plates!)
    pos = mesh['pos']
    tris = mesh['tris']
    v0 = pos[tris[:, 0]]
    v1 = pos[tris[:, 1]]
    v2 = pos[tris[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    lens = np.linalg.norm(fn, axis=1, keepdims=True)
    fn = np.where(lens > 1e-8, fn / np.maximum(lens, 1e-8), np.array([0.0, 1.0, 0.0]))
    ctrs = (v0 + v1 + v2) / 3.0

    # Hull midpoint Y for UFP vs LFP split
    y_mid = (pos[:, 1].min() + pos[:, 1].max()) * 0.5

    uv_per_tri = np.zeros((len(tris), 2), dtype=np.float32)
    for ti in range(len(tris)):
        nx, ny, nz = fn[ti]
        cx, cy, cz = ctrs[ti]
        if role == 'hull':
            if ny > 0.72:
                tname = 'roof'
            elif ny < -0.72:
                tname = 'belly'
            elif nz > 0.35:
                tname = 'hull_ufp' if cy >= y_mid - 0.15 else 'hull_lfp'
            elif nz < -0.55:
                tname = 'hull_rear'
            else:
                tname = 'hull_side'
        elif role == 'turret':
            if ny > 0.75:
                tname = 'cupola' if cy > pos[:, 1].max() - 0.35 else 'roof'
            elif ny < -0.75:
                tname = 'roof'
            elif nz > 0.55:
                tname = 'turret_front'
            else:
                tname = 'turret_side'
        elif role == 'mantlet':
            tname = 'turret_front'
        elif role == 'barrel':
            tname = 'barrel'
        elif role == 'wheel':
            tname = 'wheel'
        else:
            tname = 'hull_side'
        uv_per_tri[ti] = tile_uv(tname)

    # Expand to per-corner arrays
    nt = len(tris)
    new_pos = pos[tris.ravel()]
    new_nrm = np.repeat(fn.astype(np.float32), 3, axis=0)
    new_uv  = np.repeat(uv_per_tri, 3, axis=0)
    new_tris = np.arange(nt * 3, dtype=np.int32).reshape(nt, 3)
    return {'pos': new_pos, 'nrm': new_nrm, 'uv': new_uv, 'tris': new_tris}

def make_box_l0(hx: float, hy: float, hz: float, tile_name: str = 'wheel') -> dict:
    """Create a clean 12-tri L0 PNTl collision/internal-hitbox box centered at (0,0,0)."""
    pos = np.array([
        [-hx, -hy, -hz], [ hx, -hy, -hz], [ hx,  hy, -hz], [-hx,  hy, -hz],
        [-hx, -hy,  hz], [ hx, -hy,  hz], [ hx,  hy,  hz], [-hx,  hy,  hz],
    ], dtype=np.float32)
    tris = np.array([
        [0,1,2],[0,2,3], [4,6,5],[4,7,6],
        [0,4,5],[0,5,1], [2,6,7],[2,7,3],
        [0,3,7],[0,7,4], [1,5,6],[1,6,2],
    ], dtype=np.int32)
    u, v = tile_uv(tile_name)
    uv = np.tile(np.array([[u, v]], dtype=np.float32), (8, 1))
    return assign_ballistic_uvs({'pos': pos, 'uv': uv, 'tris': tris}, 'wheel')

def make_wheel_box_l0(radius: float, width: float) -> dict:
    return make_box_l0(width * 0.5, radius, radius, 'wheel')

def trans_matrix(x, y, z):
    m = np.eye(4, dtype=np.float32)
    m[3, 0] = x; m[3, 1] = y; m[3, 2] = z
    return m

def extract_running_gear(V_gt, VT, VN_gt, objs):
    """Split левая_гусеница_Cube.021 into individual connected components ->
    extract sprocket, idler, outer road wheel, inner road wheel, single track link,
    and exact 11 wheel positions for LEFT (-X) and mirrored RIGHT (+X)!"""
    faces = objs['левая_гусеница_Cube.021']
    # Build adjacency by vertex index
    adj = defaultdict(list)
    for fi, (a, b, c) in enumerate(faces):
        adj[a[0]].append(fi); adj[b[0]].append(fi); adj[c[0]].append(fi)
    visited = [False] * len(faces)
    comps = []
    for fi in range(len(faces)):
        if visited[fi]: continue
        q = deque([fi]); visited[fi] = True
        cfaces = []
        cverts = set()
        while q:
            u = q.popleft()
            cfaces.append(faces[u])
            for v in faces[u]:
                cverts.add(v[0])
                for nb in adj[v[0]]:
                    if not visited[nb]:
                        visited[nb] = True; q.append(nb)
        pts = V_gt[list(cverts)]
        mn, mx = pts.min(0), pts.max(0)
        comps.append({'faces': cfaces, 'mn': mn, 'mx': mx, 'ctr': (mn+mx)/2, 'sz': mx-mn})

    # Identify clusters by Z and size (in GT meters! Wheel diam ~0.82m, sprocket Z ~ +2.71m, idler Z ~ -2.68m)
    sprocket_faces = []
    idler_faces = []
    wheel_discs = []
    hubcaps = []
    track_link_comps = []

    for c in comps:
        sz = c['sz']; ctr = c['ctr']
        # Sprocket sits around z ≈ +2.71m, y ≈ -0.35m
        if ctr[2] > 2.45 and ctr[1] > -0.60 and sz[1] > 0.20:
            sprocket_faces.extend(c['faces'])
        # Idler sits around z ≈ -2.68m, y ≈ -0.53m
        elif ctr[2] < -2.45 and ctr[1] > -0.75 and sz[1] > 0.20:
            idler_faces.extend(c['faces'])
        # Road wheels: y_ctr ≈ 0.154*3.28 + Y_OFFSET = -0.745, diam ≈ 0.82m
        elif sz[1] > 0.65 and sz[2] > 0.65 and -2.2 < ctr[2] < 2.2:
            wheel_discs.append(c)
        # Road wheel hubcaps (1182 tris, ~0.17m diam, centered at exact wheel y)
        elif len(c['faces']) > 500 and sz[1] > 0.12 and sz[1] < 0.30 and abs(ctr[1] - (0.154 * SCALE + Y_OFFSET)) < 0.06 and -2.2 < ctr[2] < 2.2:
            hubcaps.append(c)
        # Single track link at bottom flat run (y ≈ 0.02*3.28 + Y_OFFSET, z near 0, wide ~0.80m, 1260 tris!)
        elif len(c['faces']) >= 1000 and sz[0] > 0.65 and sz[1] < 0.25 and abs(ctr[2]) < 0.35 and ctr[1] < (Y_OFFSET + 0.25):
            track_link_comps.append(c)

    # Sort the 9 road wheel stations front (+Z) -> rear (-Z) and attach matching hubcaps!
    wheel_discs.sort(key=lambda c: -c['ctr'][2])
    assert len(wheel_discs) == 9, f"Expected 9 road wheel discs, got {len(wheel_discs)}"
    wheel_stations = []
    for wd in wheel_discs:
        all_f = list(wd['faces'])
        for hc in hubcaps:
            if abs(hc['ctr'][2] - wd['ctr'][2]) < 0.08:
                all_f.extend(hc['faces'])
        vis = [v[0] for tri in all_f for v in tri]
        pts = V_gt[vis]
        mn, mx = pts.min(0), pts.max(0)
        ctr = (mn + mx) / 2
        wheel_stations.append((ctr, all_f, mx - mn))

    # Pick station 0 (outer) and station 1 (inner) as canonical wheel meshes!
    outer_ctr, outer_faces, outer_sz = wheel_stations[0]
    inner_ctr, inner_faces, inner_sz = wheel_stations[1]

    # Sprocket & idler centers
    sp_vis = [v[0] for tri in sprocket_faces for v in tri]
    sp_pts = V_gt[sp_vis]; sp_ctr = (sp_pts.min(0) + sp_pts.max(0)) / 2
    id_vis = [v[0] for tri in idler_faces for v in tri]
    id_pts = V_gt[id_vis]; id_ctr = (id_pts.min(0) + id_pts.max(0)) / 2

    # Build centered meshes (L0/L1/L2 visual LODs for addins)
    def make_addin_lods(faces_src, pivot_pt, g1=0.015, g2=0.04, g3=0.08, atlas_mode='camo'):
        m0 = build_mesh_arrays(V_gt, VT, VN_gt, faces_src, pivot=pivot_pt, atlas_mode=atlas_mode)
        if len(m0['tris']) > 900:
            m0 = vertex_cluster_decimate(m0, g1)
        m1 = vertex_cluster_decimate(m0, g2)
        m2 = vertex_cluster_decimate(m0, g3)
        return [m0, m1, m2]

    def mirror_x_lods(lods):
        out = []
        for m in lods:
            p = m['pos'].copy(); p[:, 0] = -p[:, 0]
            n = m['nrm'].copy() if m.get('nrm') is not None else None
            if n is not None: n[:, 0] = -n[:, 0]
            t = m['tris'][:, [0, 2, 1]].copy()
            out.append({'pos': p, 'uv': m['uv'].copy(), 'nrm': n, 'tris': t})
        return out

    wheel1_l_lods = make_addin_lods(outer_faces, outer_ctr, 0.015, 0.04, 0.08)
    wheel1_r_lods = mirror_x_lods(wheel1_l_lods)
    wheel2_lods   = make_addin_lods(inner_faces, inner_ctr, 0.018, 0.045, 0.09)
    star_l_lods   = make_addin_lods(sprocket_faces, sp_ctr, 0.015, 0.04, 0.08)
    star_r_lods   = mirror_x_lods(star_l_lods)
    lazy_lods     = make_addin_lods(idler_faces, id_ctr, 0.02, 0.05, 0.09)

    # Single track link mesh: place pivot at BOTTOM of track link (y_min) like vanilla tr_pz6h1_1 so outer grouser sits flush ON the ground!
    tl_c = track_link_comps[0]
    tl_pivot = (float(tl_c['ctr'][0]), float(tl_c['mn'][1]), float(tl_c['ctr'][2]))
    tl_lods = make_addin_lods(tl_c['faces'], tl_pivot, 0.02, 0.04, 0.08, atlas_mode='track')

    # Build 11 LEFT wheel positions (d_wheel_01..11) and 11 RIGHT wheel positions (d_wheel_12..22)
    # Order: sprocket (0), 9 road wheels front->rear (1..9), idler (10)
    left_wheels = [('PZ6B_WH_STAR_L', sp_ctr, float(sp_pts[:,1].max() - sp_pts[:,1].min())*0.5)]
    for idx_w, (wctr, _, wsz) in enumerate(wheel_stations):
        wtype = 'PZ6B_WH_OP1_L' if (idx_w % 2 == 0) else 'PZ6B_WH_OP2'
        left_wheels.append((wtype, wctr, float(wsz[1])*0.5))
    left_wheels.append(('PZ6B_WH_LAZY', id_ctr, float(id_pts[:,1].max() - id_pts[:,1].min())*0.5))

    right_wheels = []
    for wtype, wctr, wrad in left_wheels:
        rt = wtype.replace('_L', '_R')
        rctr = np.array([-wctr[0], wctr[1], wctr[2]])
        right_wheels.append((rt, rctr, wrad))

    print(f"Extracted running gear: sprocket={len(star_l_lods[0]['tris'])}t, outer_wh={len(wheel1_l_lods[0]['tris'])}t, inner_wh={len(wheel2_lods[0]['tris'])}t, idler={len(lazy_lods[0]['tris'])}t, track_link={len(tl_lods[0]['tris'])}t")
    return {
        'pz6b_wheel1_l': wheel1_l_lods,
        'pz6b_wheel1_r': wheel1_r_lods,
        'pz6b_wheel2':   wheel2_lods,
        'pz6b_star_l':   star_l_lods,
        'pz6b_star_r':   star_r_lods,
        'pz6b_lazy':     lazy_lods,
        'tr_pz6b':       tl_lods,
        'left_wheels':   left_wheels,
        'right_wheels':  right_wheels,
    }

def build_simple_addin_go2(chunk_name: str, lods: list, dift='pz6b_dift', norsp='pz6b_norsp') -> bytes:
    chunks = [
        {'name': 's_root',   'parent': -1, 'matrix': None, 'lods': []},
        {'name': chunk_name, 'parent':  0, 'matrix': None, 'lods': lods},
    ]
    return build_azg2(chunks, [(dift, norsp)], has_pntl=False)

def main(out_dir=None):
    target_dir = out_dir or MOD_DIR
    print(f"Loading TIGR_2.obj -> target {target_dir}...")
    V_raw, VT, VN_raw, objs = load_obj_full(OBJ_PATH)
    V_gt = to_gt_coords(V_raw)
    VN_gt = VN_raw.copy()
    if len(VN_gt) > 1:
        VN_gt[:, 0] = -VN_gt[:, 0]

    # 1. Extract running gear
    rg = extract_running_gear(V_gt, VT, VN_gt, objs)

    # 2. Classify all remaining objects into hull / turret / mantlet / barrel
    def obj_bounds_raw(nm):
        vis = [v[0] for tri in objs[nm] for v in tri]
        pts = V_raw[vis]
        return pts.min(0), pts.max(0)

    grille_names = {'Plane.006_Plane.005', 'Plane.004_Plane', 'Plane_Plane.003', 'Plane.002_Plane.010'}
    hull_faces, turret_faces, mantlet_faces, barrel_faces, bow_mg_faces = [], [], [], [], []
    grille_faces_list = []

    for nm, flist in objs.items():
        if 'гусеница' in nm:
            continue
        if nm in grille_names:
            grille_faces_list.append(flist)
            continue
        mn, mx = obj_bounds_raw(nm)
        ctr = (mn + mx) / 2
        if nm == '.ствол_Cylinder.041':
            barrel_faces.extend(flist)
        elif nm == 'Cylinder.019':
            bow_mg_faces.extend(flist)
        elif nm == '.маска_Cylinder.007' or (ctr[1] > 0.62 and ctr[2] > 0.43 and abs(ctr[0]) < 0.15):
            mantlet_faces.extend(flist)
        elif nm == '.башня_Cube.002' or (mn[1] >= 0.58 and ctr[2] >= -0.72 and ctr[2] <= 0.44 and abs(ctr[0]) <= 0.44):
            turret_faces.extend(flist)
        else:
            hull_faces.extend(flist)

    # Compute exact pivot points in GT meters!
    # Turret pivot: center of turret ring (X=0, Y=bottom of turret, Z=turret ring center ≈ -0.05*SCALE)
    t_vis = [v[0] for tri in objs['.башня_Cube.002'] for v in tri]
    t_pts = V_gt[t_vis]
    # Tiger II turret ring sits roughly centered around Z ≈ 0.0m (slightly forward of turret CoG because of rear bustle!)
    # Check turret bounds: z_min..z_max
    t_zmin, t_zmax = float(t_pts[:, 2].min()), float(t_pts[:, 2].max())
    t_ymin = float(t_pts[:, 1].min())
    turret_pivot = (0.0, t_ymin, t_zmin + (t_zmax - t_zmin) * 0.58)

    # Mantlet trunnion pivot (world GT space): center of mantlet X/Y, rear of mantlet Z
    m_vis = [v[0] for tri in mantlet_faces for v in tri]
    m_pts = V_gt[m_vis]
    mantlet_world = (
        float((m_pts[:, 0].min() + m_pts[:, 0].max()) * 0.5),
        float((m_pts[:, 1].min() + m_pts[:, 1].max()) * 0.5),
        float(m_pts[:, 2].min() + 0.15),
    )
    mantlet_local = tuple(mantlet_world[i] - turret_pivot[i] for i in range(3))

    # Barrel pivot (world GT space): rear of barrel where it enters mantlet
    b_vis = [v[0] for tri in barrel_faces for v in tri]
    b_pts = V_gt[b_vis]
    barrel_world = (
        float((b_pts[:, 0].min() + b_pts[:, 0].max()) * 0.5),
        float((b_pts[:, 1].min() + b_pts[:, 1].max()) * 0.5),
        float(b_pts[:, 2].min()),
    )
    barrel_local = tuple(barrel_world[i] - mantlet_world[i] for i in range(3))
    muzzle_local_z = float(b_pts[:, 2].max() - barrel_world[2])

    # Bow MG34 pivot (world GT space): rear of Cylinder.019 inside Kugelblende ball mount!
    mg_vis = [v[0] for tri in bow_mg_faces for v in tri]
    mg_pts = V_gt[mg_vis]
    bow_mg_world = (
        float((mg_pts[:, 0].min() + mg_pts[:, 0].max()) * 0.5),
        float((mg_pts[:, 1].min() + mg_pts[:, 1].max()) * 0.5),
        float(mg_pts[:, 2].min()),
    )
    bow_mg_len = float(mg_pts[:, 2].max() - bow_mg_world[2])

    print(f"Pivots (GT meters): turret={tuple(round(x,3) for x in turret_pivot)}, mantlet_w={tuple(round(x,3) for x in mantlet_world)}, barrel_w={tuple(round(x,3) for x in barrel_world)}, barrel_len={muzzle_local_z:.2f}m, bow_mg={tuple(round(x,3) for x in bow_mg_world)} len={bow_mg_len:.2f}m")

    # Build L1 meshes in local space of each chunk
    hull_m1_parts = [build_mesh_arrays(V_gt, VT, VN_gt, hull_faces, pivot=(0.0, 0.0, 0.0))]
    for gf in grille_faces_list:
        hull_m1_parts.append(make_grille_quad(V_gt, VT, gf, pivot=(0.0, 0.0, 0.0)))
    hull_m1    = merge_meshes(hull_m1_parts)
    turret_m1  = build_mesh_arrays(V_gt, VT, VN_gt, turret_faces, pivot=turret_pivot)
    mantlet_m1 = build_mesh_arrays(V_gt, VT, VN_gt, mantlet_faces, pivot=mantlet_world)
    barrel_m1  = build_mesh_arrays(V_gt, VT, VN_gt, barrel_faces, pivot=barrel_world)
    bow_mg_m1  = build_mesh_arrays(V_gt, VT, VN_gt, bow_mg_faces, pivot=bow_mg_world)

    # Check total L1 vertex count (must be <= 65535 for GXT2 uint16 indices!)
    tot_v1 = sum(len(m['pos']) for m in (hull_m1, turret_m1, mantlet_m1, barrel_m1, bow_mg_m1))
    print(f"Raw L1 counts: hull={len(hull_m1['pos'])}v/{len(hull_m1['tris'])}t, turret={len(turret_m1['pos'])}v/{len(turret_m1['tris'])}t, mantlet={len(mantlet_m1['pos'])}v/{len(mantlet_m1['tris'])}t, barrel={len(barrel_m1['pos'])}v/{len(barrel_m1['tris'])}t, bow_mg={len(bow_mg_m1['pos'])}v -> total={tot_v1}v")
    if tot_v1 > 65000:
        hull_m1    = vertex_cluster_decimate(hull_m1, 0.008)
        turret_m1  = vertex_cluster_decimate(turret_m1, 0.008)
        mantlet_m1 = vertex_cluster_decimate(mantlet_m1, 0.006)
        barrel_m1  = vertex_cluster_decimate(barrel_m1, 0.006)
        tot_v1 = sum(len(m['pos']) for m in (hull_m1, turret_m1, mantlet_m1, barrel_m1, bow_mg_m1))
        print(f"After light L1 weld: total={tot_v1}v")
    assert tot_v1 <= 65535, f"Still too many L1 verts: {tot_v1}"

    # Build L2 & L3 visual LODs (seam-safe & hard-edge-safe so skirmish zoom-out stays crisp!)
    hull_m2, hull_m3       = vertex_cluster_decimate(hull_m1, 0.035), vertex_cluster_decimate(hull_m1, 0.08)
    turret_m2, turret_m3   = vertex_cluster_decimate(turret_m1, 0.035), vertex_cluster_decimate(turret_m1, 0.08)
    mantlet_m2, mantlet_m3 = vertex_cluster_decimate(mantlet_m1, 0.025), vertex_cluster_decimate(mantlet_m1, 0.05)
    barrel_m2, barrel_m3   = vertex_cluster_decimate(barrel_m1, 0.025), vertex_cluster_decimate(barrel_m1, 0.05)
    bow_mg_m2, bow_mg_m3   = bow_mg_m1, bow_mg_m1
    bow_mg_l0              = assign_ballistic_uvs(bow_mg_m1, 'barrel')

    # Build L0 (PNTl) clean ballistic collision meshes with exact historical Tiger II Henschel armor plate UVs!
    hull_l0_raw    = build_mesh_arrays(V_gt, VT, VN_gt, objs['Cube.019_Cube.022'], pivot=(0.0, 0.0, 0.0))
    turret_l0_raw  = build_mesh_arrays(V_gt, VT, VN_gt, objs['.башня_Cube.002'], pivot=turret_pivot)
    mantlet_l0_raw = vertex_cluster_decimate(mantlet_m1, 0.05)
    barrel_l0_raw  = vertex_cluster_decimate(barrel_m1, 0.05)

    hull_l0    = assign_ballistic_uvs(hull_l0_raw, 'hull')
    turret_l0  = assign_ballistic_uvs(turret_l0_raw, 'turret')
    mantlet_l0 = assign_ballistic_uvs(mantlet_l0_raw, 'mantlet')
    barrel_l0  = assign_ballistic_uvs(barrel_l0_raw, 'barrel')
    print(f"L0 ballistic tris: hull={len(hull_l0['tris'])}, turret={len(turret_l0['tris'])}, mantlet={len(mantlet_l0['tris'])}, barrel={len(barrel_l0['tris'])}")

    # 3. Assemble complete BFS-ordered chunk hierarchy for pz6b.go2!
    # Every child group of a parent MUST be contiguous!
    # Tree:
    #   0: s_root
    #   1: d_hull (child of 0)
    #     children of d_hull (1):
    #       - d_head (turret)
    #       - d_wheel_01 .. d_wheel_22 (11 left + 11 right)
    #       - s_bow_rot (hull MG turret base)
    #       - internal hull modules & locators (p_engine, p_transm, p_ammo_01..05, p_fueltank_01..02, p_driver, p_mgunner, p_accum, p_radio,
    #         s_driver, s_driver_exit, s_driver_out, s_mgunner, s_mgunner_exit, s_mgunner_out, s_camera_driver*, s_camera_mgunner*,
    #         s_fire_01..05, s_smoke_01..02, s_water_line, s_pricep, s_trace_01..02, s_vent_01..02, s_light_01..02)
    #     children of d_head:
    #       - d_gunmask
    #       - turret modules & locators (p_rothead, p_rotgun, p_commander, p_gunner, p_loader,
    #         s_commander*, s_gunner*, s_loader*, s_camera_commander*, s_camera_loader_01)
    #     children of s_bow_rot:
    #       - d_mgun
    #     children of d_gunmask:
    #       - d_gun
    #       - d_mgun_01
    #       - s_camera_gunner, s_camera_gunner_01
    #     children of d_mgun:
    #       - s_mgun_02, s_camera_mgunner
    #     children of d_gun:
    #       - d_barrel
    #     children of d_mgun_01:
    #       - s_mgun_01
    #     children of d_barrel:
    #       - s_gun (muzzle tip!)

    chunks = []
    idx_of = {}
    def add_chunk(name, parent_name, mat=None, lods=None):
        pidx = -1 if parent_name is None else idx_of[parent_name]
        idx_of[name] = len(chunks)
        chunks.append({'name': name, 'parent': pidx, 'matrix': mat, 'lods': lods or []})

    # Level 0
    add_chunk('s_root', None)
    # Level 1
    add_chunk('d_hull', 's_root', None, [hull_l0, hull_m1, hull_m2, hull_m3])

    # Level 2 (children of d_hull — MUST all be added contiguously!)
    add_chunk('d_head', 'd_hull', trans_matrix(*turret_pivot), [turret_l0, turret_m1, turret_m2, turret_m3])
    # 22 wheel attach points (d_wheel_01..11 = LEFT, d_wheel_12..22 = RIGHT) with L0 collision boxes!
    all_wheels = rg['left_wheels'] + rg['right_wheels']
    for wi, (wtype, wctr, wrad) in enumerate(all_wheels):
        wname = f'd_wheel_{wi+1:02d}'
        add_chunk(wname, 'd_hull', trans_matrix(float(wctr[0]), float(wctr[1]), float(wctr[2])), [make_wheel_box_l0(wrad, 0.30)])

    add_chunk('s_bow_rot', 'd_hull', trans_matrix(*bow_mg_world))

    # Hull internal damage modules & crew hitboxes (REAL 3D L0 boxes matching pz6h1.go2!)
    hull_hitboxes = [
        ('p_transm',      ( 0.00, -0.45,  1.85), (0.85, 0.30, 1.15)),
        ('p_driver',      (-0.52, -0.05,  1.90), (0.22, 0.52, 0.36)),
        ('p_mgunner',     ( 0.62, -0.05,  1.90), (0.22, 0.50, 0.35)),
        ('p_radio',       ( 0.25,  0.10,  1.75), (0.18, 0.24, 0.36)),
        ('p_ammo_01',     (-1.05,  0.15,  0.30), (0.30, 0.20, 0.72)),
        ('p_ammo_02',     ( 1.05,  0.15,  0.30), (0.30, 0.20, 0.72)),
        ('p_ammo_03',     (-1.05,  0.15, -0.65), (0.30, 0.20, 0.65)),
        ('p_ammo_04',     ( 1.05,  0.15, -0.65), (0.30, 0.20, 0.65)),
        ('p_ammo_05',     ( 0.00, -0.35, -0.15), (0.55, 0.22, 0.65)),
        ('p_engine',      ( 0.00, -0.15, -2.15), (0.55, 0.55, 0.72)),
        ('p_fueltank_01', (-0.95,  0.00, -2.15), (0.38, 0.30, 0.70)),
        ('p_fueltank_02', ( 0.95,  0.00, -2.15), (0.38, 0.30, 0.70)),
        ('p_accum',       (-0.55, -0.30, -1.35), (0.32, 0.16, 0.26)),
    ]
    for pname, ppos, phalf in hull_hitboxes:
        add_chunk(pname, 'd_hull', trans_matrix(*ppos), [make_box_l0(*phalf, 'wheel')])

    hull_locators = [
        ('s_driver',            (-0.52,  0.20,  1.95)),
        ('s_driver_exit',       (-0.52,  0.80,  1.95)),
        ('s_driver_out',        (-0.52,  1.00,  1.95)),
        ('s_camera_driver',     (-0.52,  0.55,  2.15)),
        ('s_camera_driver_01',  (-0.52,  0.72,  2.00)),
        ('s_camera_driver_02',  (-0.52,  0.55,  2.25)),
        ('s_mgunner',           ( 0.62,  0.20,  1.95)),
        ('s_mgunner_exit',      ( 0.62,  0.80,  1.95)),
        ('s_mgunner_out',       ( 0.62,  1.00,  1.95)),
        ('s_camera_mgunner_01', ( 0.62,  0.72,  2.00)),
        ('s_fire_01',           ( 0.00,  0.70, -2.20)),
        ('s_fire_02',           ( 0.00,  0.80,  0.00)),
        ('s_fire_03',           (-0.52,  0.70,  1.95)),
        ('s_fire_04',           ( 0.62,  0.70,  1.95)),
        ('s_fire_05',           ( 0.00,  0.70, -1.20)),
        ('s_smoke_01',          (-0.35,  0.35, -3.55)),
        ('s_smoke_02',          ( 0.35,  0.35, -3.55)),
        ('s_vent_01',           (-0.85,  0.70, -2.40)),
        ('s_vent_02',           ( 0.85,  0.70, -2.40)),
        ('s_trace_01',          (-1.45, -1.25, -2.70)),
        ('s_trace_02',          ( 1.45, -1.25, -2.70)),
        ('s_water_line',        ( 0.00, -0.05,  0.00)),
        ('s_pricep',            ( 0.00, -0.35, -3.65)),
        ('s_light_01',          ( 0.00,  0.54,  2.75)),
        ('s_light_02',          ( 0.00,  0.54, -3.55)),
    ]
    for lname, lpos in hull_locators:
        add_chunk(lname, 'd_hull', trans_matrix(*lpos))

    # Level 3a (children of d_head)
    add_chunk('d_gunmask', 'd_head', trans_matrix(*mantlet_local), [mantlet_l0, mantlet_m1, mantlet_m2, mantlet_m3])
    turret_hitboxes = [
        ('p_rothead',   ( 0.00,  0.06, -0.05), (1.05, 0.10, 1.05)),
        ('p_commander', (-0.48,  0.48, -0.28), (0.21, 0.56, 0.28)),
        ('p_gunner',    (-0.44,  0.42,  0.38), (0.22, 0.52, 0.26)),
        ('p_loader',    ( 0.48,  0.42, -0.10), (0.22, 0.52, 0.28)),
    ]
    for pname, ppos, phalf in turret_hitboxes:
        add_chunk(pname, 'd_head', trans_matrix(*ppos), [make_box_l0(*phalf, 'wheel')])

    turret_locators = [
        ('s_commander',           (-0.48,  0.70, -0.28)),
        ('s_commander_exit',      (-0.48,  1.20, -0.28)),
        ('s_commander_out',       (-0.48,  1.40, -0.28)),
        ('s_camera_commander',    (-0.48,  1.10, -0.28)),
        ('s_camera_commander_01', (-0.48,  1.15, -0.28)),
        ('s_camera_commander_02', (-0.48,  1.15, -0.28)),
        ('s_camera_commander_03', (-0.48,  1.15, -0.28)),
        ('s_camera_commander_04', (-0.48,  1.15, -0.28)),
        ('s_camera_commander_05', (-0.48,  1.15, -0.28)),
        ('s_gunner',              (-0.44,  0.50,  0.38)),
        ('s_gunner_exit',         (-0.44,  1.15,  0.38)),
        ('s_loader',              ( 0.48,  0.55, -0.10)),
        ('s_loader_exit',         ( 0.48,  1.15, -0.10)),
        ('s_loader_out',          ( 0.48,  1.30, -0.10)),
        ('s_camera_loader_01',    ( 0.48,  1.05, -0.10)),
    ]
    for lname, lpos in turret_locators:
        add_chunk(lname, 'd_head', trans_matrix(*lpos))

    # Level 3b (children of s_bow_rot): articulated bow MG34 barrel!
    add_chunk('d_mgun', 's_bow_rot', None, [bow_mg_l0, bow_mg_m1, bow_mg_m2, bow_mg_m3])

    # Level 4a (children of d_gunmask)
    add_chunk('d_gun', 'd_gunmask', trans_matrix(*barrel_local))
    add_chunk('p_rotgun', 'd_gunmask', trans_matrix(0.0, 0.0, -0.55), [make_box_l0(0.20, 0.18, 0.68, 'wheel')])
    # Coax MG34 firing port (Cylinder.129_Cylinder.131 in TIGR_2.obj sits at world (+0.317, +1.077, +1.587)!)
    add_chunk('d_mgun_01', 'd_gunmask', trans_matrix(0.254, 0.019, 0.045))
    add_chunk('s_camera_gunner', 'd_gunmask', trans_matrix(-0.32, 0.05, 0.20))
    add_chunk('s_camera_gunner_01', 'd_gunmask', trans_matrix(-0.32, 0.05, 0.25))

    # Level 4b (children of d_mgun): muzzle tip of bow MG34 & bow gunner sight!
    add_chunk('s_mgun_02', 'd_mgun', trans_matrix(0.0, 0.0, bow_mg_len + 0.04))
    add_chunk('s_camera_mgunner', 'd_mgun', trans_matrix(-0.06, 0.04, 0.02))

    # Level 5a (children of d_gun)
    add_chunk('d_barrel', 'd_gun', None, [barrel_l0, barrel_m1, barrel_m2, barrel_m3])

    # Level 5b (children of d_mgun_01): muzzle tip flush with coax firing port (+1.597m, clear of mantlet L0!)
    add_chunk('s_mgun_01', 'd_mgun_01', trans_matrix(0.0, 0.0, 0.050))

    # Level 6 (children of d_barrel)
    add_chunk('s_gun', 'd_barrel', trans_matrix(0.0, 0.0, muzzle_local_z + 0.05))

    print(f"Compiling pz6b.go2 ({len(chunks)} chunks)...")
    pz6b_go2 = build_azg2(chunks, [('pz6b_dift', ''), ('pz6b_dift', 'pz6b_norsp')], has_pntl=True)
    print(f"Built pz6b.go2: {len(pz6b_go2):,} bytes")

    # Build burned-out wreck mesh pz6b_ostov.go2 (single merged hull + turret + gun with scorched texture!)
    ostov_m1 = merge_meshes([
        hull_m2,
        {'pos': turret_m2['pos'] + np.array(turret_pivot, dtype=np.float32), 'uv': turret_m2['uv'], 'nrm': turret_m2['nrm'], 'tris': turret_m2['tris']},
        {'pos': mantlet_m2['pos'] + np.array(mantlet_world, dtype=np.float32), 'uv': mantlet_m2['uv'], 'nrm': mantlet_m2['nrm'], 'tris': mantlet_m2['tris']},
        {'pos': barrel_m2['pos'] + np.array(barrel_world, dtype=np.float32), 'uv': barrel_m2['uv'], 'nrm': barrel_m2['nrm'], 'tris': barrel_m2['tris']},
    ])
    ostov_m2 = vertex_cluster_decimate(ostov_m1, 0.12)
    ostov_m3 = vertex_cluster_decimate(ostov_m1, 0.22)
    ostov_l0 = assign_ballistic_uvs(hull_l0_raw, 'hull')
    ostov_chunks = [
        {'name': 's_root', 'parent': -1, 'matrix': None, 'lods': []},
        {'name': 'd_hull', 'parent':  0, 'matrix': None, 'lods': [ostov_l0, ostov_m1, ostov_m2, ostov_m3]},
    ]
    pz6b_ostov_go2 = build_azg2(ostov_chunks, [('pz6b_ostov_dift', ''), ('pz6b_ostov_dift', 'pz6b_norsp')], has_pntl=True)
    print(f"Built pz6b_ostov.go2: {len(pz6b_ostov_go2):,} bytes")

    # 4. Pack gos_tiger2.flatdata!
    gos_items = [
        ('pz6b',          'mesh', 'loc_def', pz6b_go2),
        ('pz6b_ostov',    'mesh', 'loc_def', pz6b_ostov_go2),
        ('pz6b_wheel1_l', 'mesh', 'loc_def', build_simple_addin_go2('d_wheel', rg['pz6b_wheel1_l'])),
        ('pz6b_wheel1_r', 'mesh', 'loc_def', build_simple_addin_go2('d_wheel', rg['pz6b_wheel1_r'])),
        ('pz6b_wheel2',   'mesh', 'loc_def', build_simple_addin_go2('d_wheel', rg['pz6b_wheel2'])),
        ('pz6b_star_l',   'mesh', 'loc_def', build_simple_addin_go2('d_wheel', rg['pz6b_star_l'])),
        ('pz6b_star_r',   'mesh', 'loc_def', build_simple_addin_go2('d_wheel', rg['pz6b_star_r'])),
        ('pz6b_lazy',     'mesh', 'loc_def', build_simple_addin_go2('d_wheel', rg['pz6b_lazy'])),
        ('tr_pz6b',       'mesh', 'loc_def', build_simple_addin_go2('d_track', rg['tr_pz6b'])),
    ]
    write_azp3(f'{target_dir}/shared/packed_data/gos_tiger2.flatdata', gos_items)
    print(f"Wrote {target_dir}/shared/packed_data/gos_tiger2.flatdata ({len(gos_items)} meshes)")

    # 5. Build & pack tex_tiger2.flatdata!
    tex_dict = build_tiger2_textures(TEX_SRC, 'tiger2_mod/work/tex')
    tex_items = [(k, 'texture', 'loc_def', v) for k, v in tex_dict.items()]
    write_azp3(f'{target_dir}/shared/packed_data/tex_tiger2.flatdata', tex_items)
    print(f"Wrote {target_dir}/shared/packed_data/tex_tiger2.flatdata ({len(tex_items)} textures)")

    # 6. Build & pack phys_tiger2.flatdata (512x512 ATF1ART8 armor map)!
    arm_art8 = build_armor_map_art8()
    write_azp3(f'{target_dir}/shared/packed_data/phys_tiger2.flatdata', [('arm_pz6b_dift', 'armor', 'loc_def', arm_art8)])
    print(f"Wrote {target_dir}/shared/packed_data/phys_tiger2.flatdata ({len(arm_art8):,} B armor map)")

    # 7. Build updated techn_pz6b, common_res_mod (with wheel addins + pz6b tracks), ostovs, ui_params!
    chunk_names_set = set(idx_of.keys())
    techn_pz6b_bytes = build_full_techn_pz6b(all_wheels, chunk_names_set)
    crm_bytes = build_full_common_res_mod()
    ostovs_bytes = build_full_ostovs()
    ui_bytes = build_full_ui_params()

    tabs_items = [
        ('techn_pz6b',     'config', 'loc_def', techn_pz6b_bytes),
        ('common_res_mod', 'config', 'loc_def', crm_bytes),
        ('ammo',           'config', 'loc_def', build_ammo()),
        ('ostovs',         'config', 'loc_def', ostovs_bytes),
        ('div_units_ger',  'config', 'loc_def', build_div_units_ger()),
        ('qbattle',        'config', 'loc_def', build_qbattle()),
        ('ui_params',      'config', 'loc_def', ui_bytes),
    ]
    write_azp3(f'{target_dir}/shared/packed_data/tabs_tiger2.flatdata', tabs_items)
    print(f"Wrote {target_dir}/shared/packed_data/tabs_tiger2.flatdata ({len(tabs_items)} configs)")

    with open(f'{target_dir}/desc.addpack', 'wb') as f:
        f.write(build_desc_addpack())
    if target_dir == MOD_DIR:
        build_text_loc()
    write_loose_textpacks(target_dir)
    build_whatif_campaigns(target_dir)
    if target_dir == MOD_DIR:
        register_in_paths_cfgpack()
    print(f"\n=== FULL CUSTOM TIGER II MOD BUILT SUCCESSFULLY -> {target_dir}! ===")

def build_whatif_campaigns(target_dir=MOD_DIR):
    """Build standalone What-If Stepanovka (July 30, 1943) GER & RUS operations where
    8./2 TR SS 'Das Reich' is equipped with Tiger IIs (6 total: 2 cmd + 2x2 platoons),
    while 9./3 TR SS 'Totenkopf' keeps its historical Tiger Is and vanilla 07_30_Stepanovka stays untouched."""
    src_dir = 'data/oprum/shared/camps/1943_07_Mius'
    chap_id = '1943_07_Mius_Tiger2'
    out_dir = f'{target_dir}/shared/camps/{chap_id}'
    os.makedirs(out_dir, exist_ok=True)

    # Copy chapter thumbnail TGA under matching lowercase chapter filename
    src_tga = f'{src_dir}/1943_07_mius.tga'
    if os.path.exists(src_tga):
        shutil.copy2(src_tga, f'{out_dir}/1943_07_mius_tiger2.tga')

    # Pool replacement map for 8./2 TR SS 'Das Reich' ONLY (we_tk_tr_9c_* stays Tiger I!)
    t2_pools = {
        'we_dr_tr_8c_com': {'wer_pz6e_ccom': 'wer_pz6b_ccom', 'rn_wer_pz6e': 'wer_pz6b'},
        'we_dr_tr_8c_1p':  {'rn_wer_pz6e_com': 'wer_pz6b_com', 'rn_wer_pz6e': 'wer_pz6b'},
        'we_dr_tr_8c_2p':  {'rn_wer_pz6e_com': 'wer_pz6b_com', 'rn_wer_pz6e': 'wer_pz6b'},
    }

    for side in ('GER', 'RUS'):
        src_camp = f'{src_dir}/07_30_Stepanovka_{side}.campack2'
        if not os.path.exists(src_camp):
            print(f"WARNING: missing vanilla campaign {src_camp}; skipping What-If {side}")
            continue
        op_id = f'07_30_Stepanovka_T2_{side}'
        out_camp = f'{out_dir}/{op_id}.campack2'

        info = crc_azp3_check(src_camp)
        items = []
        swapped_count = 0
        for e in info['entries']:
            raw = extract_by_name(src_camp, e['name'], typ=e['type'], loc=e['loc'])
            if e['name'] == 'desc' and e['type'] == 'config':
                ds = parse_azcf(raw)
                # 1. Update i_campgen:campgen IDs so operation & saves are 100% separate from vanilla
                new_kv = []
                for k, t, v in ds['blocks'][1]['kv']:
                    if k == 'chap_id': v = chap_id
                    elif k == 'op_id': v = op_id
                    elif k == 'shared': v = op_id
                    new_kv.append((k, t, v))
                ds['blocks'][1]['kv'] = new_kv

                # 2. Swap ONLY we_dr_tr_8c_* pools from Tiger I -> Tiger II
                for b in ds['blocks']:
                    if b['name'] in t2_pools:
                        rep = t2_pools[b['name']]
                        for ci in b['children']:
                            pb = ds['blocks'][ci]
                            if pb['name'] == 'pool':
                                for row in pb.get('rows', []):
                                    if row and row[0] in rep:
                                        row[0] = rep[row[0]]
                                        swapped_count += 1
                raw = write_azcf(ds)
            elif e['name'] == 'text' and e['type'] == 'text':
                tx = parse_aztx(raw)
                new_entries = []
                for k, vals in tx['entries']:
                    vals = list(vals)
                    if e['loc'] == 'loc_eng':
                        if k == 'op_chap':
                            vals = ['Mius-Front (Tiger II What-If)\n\x06July, 1943\n\x06USSR - Germany']
                        elif k == 'op_name':
                            vals = ['Stepanovka (Tiger II)\n\x06July 30 - August 2, 1943\n\x045 atk A, 2 gds A']
                        elif k == 'op_name1':
                            vals = ['Stepanovka (Tiger II)\n\x06July 30 - August 2, 1943\n\x072 TC SS (8./2 TR Tiger II), 16 MID, 23 TD']
                        elif k == 'op_we_dr_tr8':
                            vals = ['MID SS "Das Reich", 8./2 TR (Tiger II)', '8./2 TR (T-II)']
                    else:
                        # Clearly tag non-English locales too so they stay distinct from vanilla Stepanovka
                        if k in ('op_chap', 'op_name', 'op_name1') and vals:
                            first_nl = vals[0].find('\n')
                            if first_nl != -1:
                                vals[0] = vals[0][:first_nl] + ' (Tiger II)' + vals[0][first_nl:]
                            else:
                                vals[0] = vals[0] + ' (Tiger II)'
                        elif k == 'op_we_dr_tr8' and vals:
                            vals[0] = vals[0] + ' (Tiger II)'
                    new_entries.append((k, vals))
                tx['entries'] = new_entries
                raw = write_aztx(tx)
            items.append((e['name'], e['type'], e['loc'], raw))

        assert swapped_count == 6, f"Expected 6 Tiger II pool swaps in {op_id}, got {swapped_count}"
        write_azp3(out_camp, items)
        print(f"Built What-If campaign {out_camp} ({swapped_count} Tiger II slots, {os.path.getsize(out_camp):,} B)")

def write_loose_textpacks(target_dir=MOD_DIR):
    """Write standalone AZTX .textpack in loc_eng/text/ and shared/text/ so base_shell loads all Tiger II strings cleanly."""
    entries = [
        ('ui_pz6_b', ['Pz VI ausf.B "Tiger II"', 'PzVIB']),
        ('gun_kwk43', ['8.8 cm KwK 43 L71']),
        ('sh_kwk43_pzgr_39_43', ['8.8 cm PzGr.39/43', 'PzGr.39/43', 'APCBC']),
        ('sh_kwk43_pzgr_40_43', ['8.8 cm PzGr.40/43', 'PzGr.40/43', 'APCR']),
        ('sh_kwk43_sprgr_43', ['8.8 cm SprGr.43', 'SprGr.43', 'HE']),
        ('sight_tzf9d', ['T.Z.F. 9d']),
        ('wer_pz6b', ['Heavy tank Tiger II']),
        ('wer_pz6b_com', ['Heavy tank Tiger II (platoon cmd)']),
        ('wer_pz6b_ccom', ['Heavy tank Tiger II (company cmd)']),
        ('qb_wer_spz_coy_44_pz6b', ['Heavy tank coy (Tiger II)\n\x05s.Pz.Abt. (1944)']),
        ('qbp_wer_pz6b_com', ['Tiger II coy\nCommand']),
        ('qbp_wer_pz6b_plat', ['Tiger II coy\nHeavy tank platoon']),
        ('enci_pz6b', ['Panzerkampfwagen VI Ausf. B "Tiger II" (Henschel turret). Late-war German 69.8-ton heavy tank armed with the 8.8 cm KwK 43 L/71 cannon and 150-185 mm sloped frontal armor.']),
    ]
    raw = write_aztx({'ver': 1, 'u5': 2, 'loc': 'loc_eng', 'entries': entries})
    for sub in ('loc_eng/text', 'shared/text'):
        d = f'{target_dir}/{sub}'
        os.makedirs(d, exist_ok=True)
        with open(f'{d}/99_tiger2.textpack', 'wb') as f:
            f.write(raw)
    print(f"Wrote loose 99_tiger2.textpack ({len(entries)} keys)")

def build_full_techn_pz6b(all_wheels, chunk_names_set) -> bytes:
    """Build techn_pz6b.cfgpack wired to our custom pz6b.go2 chunks, 22 Tiger II wheels, KwK 43, and arm_pz6b_dift."""
    schema = json.load(open('tiger2_mod/work/td1_schema.json', 'r', encoding='utf-8'))
    veh = json.load(open('tiger2_mod/work/pz6h1_td1.json', 'r', encoding='utf-8'))
    veh['id'] = 'pz6b'
    p = veh['props']
    p['name'] = 'ui_pz6_b'
    p['mesh'] = 'pz6b'
    p['ostov_type'] = 'tabs\\ostovs.cfgpack, pz6b_ostov*'
    p['mass'] = 69800.0
    p['j'] = [210000.0, 210000.0, 140000.0, 0.0]
    p['engine_pow'] = 700.0
    p['max_w'] = 3000.0
    p['fuel_tank'] = 300.0
    p['fuel_rash'] = 275.0
    p['pill_rep_time'] = 35.0
    p['arm'] = [185.0, 80.0, 80.0, 40.0]
    p['arm_week'] = [100.0, 80.0, 80.0, 40.0]
    p['armor_thick'] = ARMOR_MAX_MM
    p['armor_map'] = 'arm_pz6b_dift'
    p['armor_qual'] = 0.90
    p['armor_frail'] = 0.55
    p['armor_str'] = 2400.0

    # Rebuild wheels table for 22 wheels (11 left: ids 2501..2511, 11 right: ids 2521..2531)!
    w_src_star = copy.deepcopy(veh['tables']['wheels']['rows'][0])
    w_src_op1  = copy.deepcopy(veh['tables']['wheels']['rows'][1])
    w_src_op2  = copy.deepcopy(veh['tables']['wheels']['rows'][2])
    w_src_lazy = copy.deepcopy(veh['tables']['wheels']['rows'][9])

    new_wheels = []
    left_ids, right_ids = [], []
    for wi, (wtype, wctr, wrad) in enumerate(all_wheels):
        is_left = wi < 11
        local_i = wi if is_left else (wi - 11)
        wid = (2501 + local_i) if is_left else (2521 + local_i)
        if is_left: left_ids.append(wid)
        else: right_ids.append(wid)

        if local_i == 0:
            row = copy.deepcopy(w_src_star)
        elif local_i == 10:
            row = copy.deepcopy(w_src_lazy)
        elif local_i % 2 == 1:
            row = copy.deepcopy(w_src_op1)
        else:
            row = copy.deepcopy(w_src_op2)
        row[0] = wid
        row[1] = f'd_wheel_{wi+1:02d}'
        diam = round(float(wrad * 2.0), 3)
        # Match vanilla pz6h1/pz5dl convention: row[20] = inner rim diam (~diam - 0.04), row[21] = wheel mesh diam!
        row[20] = round(diam - 0.04, 3)
        row[21] = diam
        row[27] = wtype
        # Scale suspension stiffness from Tiger I (56.9t) -> Tiger II (69.8t) on 3 support stations per side (front/mid/rear),
        # matching vanilla pz6h1/pz5dl (6 support springs total) so ride height & ground contact match vanilla heavy tanks!
        if 1 <= local_i <= 9:
            row[4] = 12000.0
            row[5] = 245000.0
            row[6] = 735000.0
            is_contact = (local_i in (1, 5, 9))
            row[23] = is_contact
            row[24] = is_contact
        new_wheels.append(row)
    veh['tables']['wheels']['rows'] = new_wheels

    # Rebuild cpillars (left & right 800mm tracks wrapping 11 wheels: 0..10 bottom, 9..1 top -> 20 track nodes!)
    # Format: sfffuffffffff + 34 uints: [n_wheels, n_track_pts, wheel_ids[10..11], track_loop_ids...]
    # Let's check exact cpillars column layout from pz6h1:
    #   [track_name, 1.0, left_k, right_k, 0, 1e-6, 1000.0, 1.0, 0.04, 0.5, 0.6, 20.0, 30.0,
    #    n_wheels (col 13), n_loop (col 14),
    #    wheel_ids (cols 15..24 = 10 slots? Wait! Notice pz6h1 had 10 wheels: cols 15..24 = 10 ids, cols 25..42 = 18 loop ids, cols 43..46 = 0!)]
    # WAIT A SECOND! Look at pz6h1 cpillars cols 15..46 (32 uint slots!):
    #   cols 15..24 (10 slots): wheel IDs 2437..2446
    #   cols 25..42 (18 slots): loop IDs 2437..2446, 2445..2438 (that's 10 + 8 = 18!)
    #   cols 43..46 (4 slots): 0, 0, 0, 0
    # So total slots after col 14 is 32!
    # Wait: if wheel_ids always starts at col 15 and loop_ids starts at col 15 + 10 (fixed offset 25) OR at 15 + n_wheels?
    # Let's check pz5dl_td1.json right here! If fixed at col 15..24 (max 10 wheels per track) or dynamic!
    # To be 100% SAFE with zero risk of fixed-10-slot overflow, let's check pz5dl & keep 11 wheels in `wheels`
    # and verify cpillars fixed slot count! Actually let's check: 11 wheels + 20 loop = 31 <= 32!
    # Wait: let's inspect cpillars in pz6h1/pz5dl: we can put 10 wheels in cpillars (sprocket + 8 road wheels + idler = 10, exact same count as pz6h1!)
    # while ALL 11 visual wheels still spin via the `wheels` table! Let's check which 10: sprocket(0), rw 1,2,3,4,5,6,7,9(8), idler(10) -> loop=18!
    # Even better: wheel 8 is driven too if we check `wheels`! Let's use the exact 10-wheel cpillar topology of pz6h1 (guaranteed 100% compatible with fixed slot offsets!)
    # while all 11 visual road wheels are mounted & spinning!
    cp_l = copy.deepcopy(veh['tables']['cpillars']['rows'][0])
    cp_r = copy.deepcopy(veh['tables']['cpillars']['rows'][1])
    cp_l[0] = 'pz6b_le_800'
    cp_r[0] = 'pz6b_ri_800'
    # Pick 10 evenly spaced wheel IDs per side for the cpillar track wrap (sprocket, rw1..rw4, rw5, rw6..rw9 skipping middle duplicate, idler)
    l10 = [left_ids[0], left_ids[1], left_ids[2], left_ids[3], left_ids[4], left_ids[5], left_ids[6], left_ids[7], left_ids[9], left_ids[10]]
    r10 = [right_ids[0], right_ids[1], right_ids[2], right_ids[3], right_ids[4], right_ids[5], right_ids[6], right_ids[7], right_ids[9], right_ids[10]]
    l_loop = l10 + list(reversed(l10[1:-1]))  # 18 pts
    r_loop = r10 + list(reversed(r10[1:-1]))  # 18 pts
    cp_l[13] = 10; cp_l[14] = 18
    cp_l[15:25] = l10
    cp_l[25:43] = l_loop
    cp_r[13] = 10; cp_r[14] = 18
    cp_r[15:25] = r10
    cp_r[25:43] = r_loop
    veh['tables']['cpillars']['rows'] = [cp_l, cp_r]

    # Update weapons: keep main KwK 43 + coax MG34_TANK + bow MG34_TANK (heavy-mount tank Panzerlauf MG34!)
    new_weaps = []
    for r in veh['tables']['weapons']['rows']:
        if r[0] == 'KWK36':
            r = copy.deepcopy(r)
            r[0] = 'KWK43'
            new_weaps.append(r)
        elif r[0] == 'MG34' and r[1] in chunk_names_set:
            r = copy.deepcopy(r)
            r[0] = 'MG34_TANK'
            new_weaps.append(r)
    veh['tables']['weapons']['rows'] = new_weaps

    # Update shells
    veh['tables']['shells']['rows'] = [
        ['88L71_PZGR_39_43', 42],
        ['88L71_PZGR_40_43', 4],
        ['88L71_SPRGR_43',   38],
        ['792_AP',           2900],
        ['792_SMK_98',       2950],
    ]

    # Update sights (chunk name is in column 1! e.g. 's_camera_gunner', 's_camera_mgunner', etc.)
    new_sights = []
    for r in veh['tables']['sights']['rows']:
        if r[1] in chunk_names_set:
            r = copy.deepcopy(r)
            if r[2] == 'tzf9b':
                r[2] = 'tzf9d'
            # Clear driver_cap hatch ref since we don't have an animated driver visor chunk
            if r[7] == 'driver_cap':
                r[7] = ''
            new_sights.append(r)
    veh['tables']['sights']['rows'] = new_sights

    # Filter tables using the EXACT column holding the chunk name!
    def filter_chunk_col(tname, col_idx):
        if tname in veh['tables']:
            veh['tables'][tname]['rows'] = [
                r for r in veh['tables'][tname]['rows']
                if (not r[col_idx]) or (r[col_idx] in chunk_names_set)
            ]

    filter_chunk_col('shell_places', 0)
    filter_chunk_col('damages', 1)   # col 1 = p_engine, p_transm, p_ammo_01..05, p_fueltank_01..02, p_rothead, p_rotgun, p_radio, p_accum!
    filter_chunk_col('flames', 0)    # col 0 = s_fire_01..05
    filter_chunk_col('traces', 1)    # col 1 = s_trace_01..02
    filter_chunk_col('lights', 1)    # col 1 = s_light_01..02
    filter_chunk_col('smk_gen', 0)   # col 0 = s_smoke_01..02, s_vent_01..02
    # Clear Tiger I-specific detachable/random/hatch/addin/mark/mslot chunks not present in our custom mesh
    for drop_t in ('detachable', 'random', 'hatchs', 'addins', 'marks', 'mslots', 'rot_elems', 'shell_paths', 'crew_paths', 'crew_fireplaces'):
        if drop_t in veh['tables']:
            veh['tables'][drop_t]['rows'] = []

    # Keep the 5 real crew work_places (drop empty wp_des_* tank-rider rows) & verify all chunk refs exist
    if 'work_places' in veh['tables']:
        crew_wps = []
        for r in veh['tables']['work_places']['rows']:
            if r[0].startswith('wp_des_'):
                continue
            for ci, val in enumerate(r):
                if isinstance(val, str) and (val.startswith('d_') or val.startswith('s_') or val.startswith('p_')):
                    if val not in chunk_names_set:
                        r[ci] = ''
            crew_wps.append(r)
        veh['tables']['work_places']['rows'] = crew_wps

    # Adjust turret traverse/elevation speeds for Tiger II:
    # Henschel Boehringer-Sturm L4S hydraulic drive (~10-12 deg/s at idle, ~19 deg/s at max RPM -> split difference at 15.0 deg/s vs Tiger I's 11.0 deg/s!)
    if 'heads' in veh['tables'] and len(veh['tables']['heads']['rows']) > 0:
        h0 = veh['tables']['heads']['rows'][0]
        h0[5] = 15.0   # max elevation deg
        h0[6] = 8.0    # max depression deg
        h0[9] = 15.0   # powered hydraulic traverse deg/s (better than Tiger I's 11.0!)

    return td1_json_to_azcf('pz6b', veh, schema)

def build_full_common_res_mod() -> bytes:
    crm = parse_azcf(extract_by_name('data/common/shared/packed_data/tabs.flatdata', 'common_res_mod'))
    # 1. Weapon KWK43
    wb = next(b for b in crm['blocks'] if b['name'] == 'weapons')
    if not any(r[0] == 'KWK43' for r in wb['rows']):
        kwk36 = copy.deepcopy(next(r for r in wb['rows'] if r[0] == 'KWK36'))
        kwk36[0] = 'KWK43'
        kwk36[13] = 6.5
        kwk36[20] = 'gun_kwk43'
        kwk36[24] = '88L71'
        kwk36[28] = [30.0, 30.0, 220.0, 0.0]
        wb['rows'].append(kwk36)

    # 1b. Weapon MG34_TANK (heavy Panzerlauf armored coax/hull ball-mount MG34: tighter burst spread matching L8A1/PKT!)
    if not any(r[0] == 'MG34_TANK' for r in wb['rows']):
        mg = copy.deepcopy(next(r for r in wb['rows'] if r[0] == 'MG34'))
        mg[0] = 'MG34_TANK'
        mg[7] = 1.0
        mg[15] = [1.0, 0.1, 0.0, 0.0]
        mg[19] = [10, 4, 0, 0]
        mg[26] = 3
        mg[27] = 0.95
        mg[28] = [3.0, 30.0, 200.0, 0.0]
        wb['rows'].append(mg)

    # 2. Shells 88L71
    sb = next(b for b in crm['blocks'] if b['name'] == 'shells')
    def add_shell(src_name, new_name, loc_key, vel, mass, pen_k):
        if any(r[0] == new_name for r in sb['rows']): return
        sh = copy.deepcopy(next(r for r in sb['rows'] if r[0] == src_name))
        sh[0] = new_name; sh[3] = '88L71'
        sh[4] = [vel, 0.0, 0.0, 0.0]; sh[6] = pen_k; sh[12] = mass; sh[21] = loc_key
        sb['rows'].append(sh)

    add_shell('88L56_PZGR_39',  '88L71_PZGR_39_43', 'sh_kwk43_pzgr_39_43', 1000.0, 10.2, 0.785)
    add_shell('88L56_PZGR_40',  '88L71_PZGR_40_43', 'sh_kwk43_pzgr_40_43', 1130.0,  7.3, 0.495)
    add_shell('88L56_SPRGR_34', '88L71_SPRGR_43',   'sh_kwk43_sprgr_43',    750.0,  9.4, 0.300)

    # 3. Sight tzf9d
    sigb = next(b for b in crm['blocks'] if b['name'] == 'sights')
    if not any(r[0] == 'tzf9d' for r in sigb['rows']):
        tzf = copy.deepcopy(next(r for r in sigb['rows'] if r[0] == 'tzf9b'))
        tzf[0] = 'tzf9d'
        tzf[1] = [28.0, 14.0, 0.0, 0.0]
        tzf[2] = [2.5, 5.0, 0.0, 0.0]
        sigb['rows'].append(tzf)

    # 4. Wheel addins (PZ6B_WH_OP1_L/R, PZ6B_WH_OP2, PZ6B_WH_STAR_L/R, PZ6B_WH_LAZY)
    ab = next(b for b in crm['blocks'] if b['name'] == 'addins')
    tmpl_wh = copy.deepcopy(next(r for r in ab['rows'] if r[0] == 'PZ6_WH_OP1'))
    for aname, mname in [
        ('PZ6B_WH_OP1_L',  'pz6b_wheel1_l'),
        ('PZ6B_WH_OP1_R',  'pz6b_wheel1_r'),
        ('PZ6B_WH_OP2',    'pz6b_wheel2'),
        ('PZ6B_WH_STAR_L', 'pz6b_star_l'),
        ('PZ6B_WH_STAR_R', 'pz6b_star_r'),
        ('PZ6B_WH_LAZY',   'pz6b_lazy'),
    ]:
        if not any(r[0] == aname for r in ab['rows']):
            row = copy.deepcopy(tmpl_wh)
            row[0] = aname
            row[1] = mname
            row[6] = 'pz6b_dift'
            row[7] = 'pz6b_norsp'
            ab['rows'].append(row)

    # 5. Tracks (pz6b_le_800 / pz6b_ri_800, 800mm wide combat tracks!)
    tb = next(b for b in crm['blocks'] if b['name'] == 'tracks')
    tmpl_tr = copy.deepcopy(next(r for r in tb['rows'] if r[0] == 'pz5d'))
    for tname in ('pz6b_le_800', 'pz6b_ri_800'):
        if not any(r[0] == tname for r in tb['rows']):
            tr = copy.deepcopy(tmpl_tr)
            tr[0] = tname
            tr[1] = 'pz6b_dift'
            tr[2] = 'pz6b_norsp'
            tr[3] = 'tr_pz6b'
            # Track pitch ~0.15m, width 0.80m, thickness 0.058m (matches exact tr_pz6b shoe height so tracks hug wheels & sit flush ON ground!)
            tr[6] = [0.15, 0.80, 0.058, 0.003]
            tb['rows'].append(tr)

    return write_azcf(crm)

def build_full_ostovs() -> bytes:
    doc = parse_azcf(extract_by_name('data/common/shared/packed_data/tabs.flatdata', 'ostovs'))
    if not any(b['name'] == 'pz6b_ostov0' for b in doc['blocks']):
        # Clone pz5d_ostov0 & its col_bounds child
        src = next(b for b in doc['blocks'] if b['name'] == 'pz5d_ostov0')
        src_cb = doc['blocks'][src['children'][0]]
        new_idx = len(doc['blocks'])
        cb_idx = new_idx + 1
        doc['blocks'][0]['children'].append(new_idx)
        new_b = copy.deepcopy(src)
        new_b['idx'] = new_idx
        new_b['name'] = 'pz6b_ostov0'
        new_b['children'] = [cb_idx]
        new_kv = []
        for k, ch, v in new_b['kv']:
            if v == 'pz5d_ostov': v = 'pz6b_ostov'
            new_kv.append((k, ch, v))
        new_b['kv'] = new_kv
        new_cb = copy.deepcopy(src_cb)
        new_cb['idx'] = cb_idx
        doc['blocks'].append(new_b)
        doc['blocks'].append(new_cb)
    return write_azcf(doc)

def build_full_ui_params() -> bytes:
    doc = parse_azcf(extract_by_name('data/common/shared/packed_data/tabs_oprum.flatdata', 'ui_params'))
    tb = next(b for b in doc['blocks'] if b['name'] == 'techns')
    if not any(r[0] == 'pz6b' for r in tb['rows']):
        t = copy.deepcopy(next(r for r in tb['rows'] if r[0] == 'pz6e'))
        t[0] = 'pz6b'
        t[1] = 'ui_pz6_b'
        t[2] = [100.0, 80.0, 80.0, 40.0]
        t[3] = [150.0, 80.0, 80.0, 40.0]
        t[4] = [185.0, 80.0, 80.0, 40.0]
        t[6] = [-50.0, 0.0, -30.0, 0.0]
        t[7] = [50.0, 25.0, -30.0, 0.0]
        t[8] = [9.0, 21.0, 21.0, 0.0]
        t[10] = 'pz6b'
        t[13] = 69.8
        t[14] = [1944, 1945, 1944, 489]
        t[16] = [10286, 3755, 3090, 495]
        t[19] = 'KWK43'
        t[20] = [-8.0, 15.0, -180.0, 180.0]
        t[21] = 'MG34_TANK'
        t[24] = [84, 5850, 0, 0]
        t[25] = 'sight_tzf9d'
        t[27] = 'engine_hl230_p30'
        t[28] = [8, 4, 0, 0]
        t[29] = [700, 170, 120, 860]
        t[30] = [41, 17, 800, 0]
        t[34] = 'pz6b_le_800'
        t[35] = 'pz6b_ri_800'
        t[36] = 'enci_pz6b'
        t[37] = ''
        t[41] = 'tabs\\techn_pz6b.cfgpack'
        t[42] = 'pz6b'
        tb['rows'].append(t)

    mb = next(b for b in doc['blocks'] if b['name'] == 'managed')
    if not any(r[0] == 'pz6b' for r in mb['rows']):
        m = copy.deepcopy(next(r for r in mb['rows'] if r[0] == 'pz6e'))
        m[0] = 'pz6b'
        mb['rows'].append(m)
    return write_azcf(doc)

if __name__ == '__main__':
    out = sys.argv[1] if len(sys.argv) > 1 else None
    main(out)
