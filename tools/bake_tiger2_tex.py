"""3D World-Space Seamless Texture, Ambient Occlusion & Seasonal Camo Baker for Tiger II (Pz.Kpfw. VI Ausf. B).

Solves UV-seam discontinuities (including the 4-corner turret roof cross seam on Tile 3) and
UV-stretch distortion (oval glacis dots) by rasterizing exact 3D tank-space position, normal,
Bunnell disk-element Ambient Occlusion, dihedral edge-wear, and sub-object material masks onto
the 4096x2048 GRAVITECH3 atlas with full island-edge dilation.

Atlas layout (4096x2048, exact match with convert_tiger2.py):
  - Zone 0 (Left half, x=0..2044, y=0..2048):     Tile 0 (Main hull & hull details, preserves Norma.png alignment)
  - Zone 1 (Top-right, x=2068..4076, y=10..1516): Tile 3 (Turret, mantlet, barrel, cupola, skirts, spare tracks)
  - Zone 2 (Bot-right-L, x=2068..2724, y=1546..2038): 800mm combat tracks
  - Zone 3 (Bot-right-M, x=2744..3400, y=1546..2038): Engine-deck louvre grilles
  - Zone 4 (Bot-right-R, x=3420..4076, y=1546..2038): Radial steel-rimmed road wheels, sprockets & idlers

Outputs GRAVITECH3 native camo/seasonal texture suite (auto-resolved by engine via qb_camo_ids / season_tex):
  - reg_pz6b_dift          (Default/Spring: Sep 1944 Factory Hinterhalt-Tarnung "Ambush" Camo)
  - reg_pz6b_dift_wint     (Winter/Early Spring: Ardennes/Hungary worn chalky Winter Whitewash + frost/snow)
  - reg_pz6b_dift_des      (Summer/Desert: Dusty Dunkelgelb RAL 7028 with light field overspray)
  - reg_pz6b_dift_pat1     (Patchy No.1: Normandy / s.Pz.Abt. 503 Soft-Edge 3-Tone Tri-Color)
  - reg_pz6b_dift_pat2     (Patchy No.2 / Stepanovka: Ardennes / KG Peiper Bold Hard-Edge 3-Tone)
  - reg_pz6b_dift_pat3     (Patchy No.3: Spring 1945 Red-Oxide Primer & Olivgrun Factory Scheme)
  - reg_pz6b_dift_aut      (Autumn: Wet 3-Tone with heavy Eastern Front Chernozem mud)
  - reg_pz6b_ostov_dift    (Burned-out scorched & rusted wreck)
  - bump_pz6b_norsp        (Normal + Specular + Roughness/AO DXT5)
  - bump_pz6b_norsp_wint   (Winter matte whitewash Normal + Specular + Roughness/AO DXT5)
"""
import os
import math
import time
from collections import defaultdict
import numpy as np
from PIL import Image
from scipy.spatial import cKDTree
from scipy.ndimage import distance_transform_edt, gaussian_filter

from atf1 import png_to_atf1

# Atlas dimensions (exact match with vanilla reg_pz6h1_dift)
ATLAS_W = 4096
ATLAS_H = 2048
BAKE_CACHE_VER = 2

# Sub-object material classes
MAT_ARMOR   = 0   # Painted rolled/cast armor steel (receives camo & seasonal paint)
MAT_STEEL   = 1   # Dark oxidized bare/forged steel (spare tracks, tow shackles, lifting rings)
MAT_EXHAUST = 2   # Rusted & heat-scorched rear exhaust pipes
MAT_GUNMET  = 3   # Oiled blued gunmetal / tools / cables / MG barrels
MAT_WOOD    = 4   # Weathered wood (shovel/tool handle)
MAT_OPTIC   = 5   # Dark armored optic glass / Bosch headlight

# Explicit object-name material assignments from TIGR_2.obj audit
SPARE_TRACK_OBJS = {'Cube.001_Cube.012', 'Cube.078_Cube.010'}
SHACKLE_OBJS = {
    'Torus.002_Torus.004', 'Torus.004_Torus.005', 'Torus.006',
    'Torus.001', 'Torus.003', 'Torus.005_Torus.002', 'Torus.007',
    'Cylinder.146_Cylinder.151', 'Cylinder.147_Cylinder.152',
    'Cylinder.148_Cylinder.153', 'Cylinder.149_Cylinder.154',
    'Cylinder.024', 'Cylinder.025', 'Cylinder.173_Cylinder.174',
    'Cylinder.174_Cylinder.175', 'Cylinder.175_Cylinder.176',
}
EXHAUST_OBJS = {'Cylinder.013_Cylinder.015', 'Cylinder.011_Cylinder.072'}
GUNMETAL_OBJS = {
    'Cylinder.019', 'Cylinder.129_Cylinder.131',
    'Cylinder.051_Cylinder.189', 'Cylinder.179_Cylinder.192',
    'Cylinder.180_Cylinder.190', 'Cylinder.181_Cylinder.183',
    'Cylinder.185_Cylinder.187', 'Cylinder.187_Cylinder.193',
    'Cylinder.045_Cylinder.181', 'Cube_Cube.086', 'Plane.008_Plane.007',
}
WOOD_OBJS = {'Cylinder.004_Cylinder.149'}
OPTIC_OBJS = {'Sphere', 'Circle.002_Circle', 'Cube.015'}
GRILLE_OBJS = {'Plane.006_Plane.005', 'Plane.004_Plane', 'Plane_Plane.003', 'Plane.002_Plane.010'}


def classify_obj_material(obj_name: str) -> int:
    if obj_name in SPARE_TRACK_OBJS or obj_name in SHACKLE_OBJS:
        return MAT_STEEL
    if obj_name in EXHAUST_OBJS:
        return MAT_EXHAUST
    if obj_name in GUNMETAL_OBJS:
        return MAT_GUNMET
    if obj_name in WOOD_OBJS:
        return MAT_WOOD
    if obj_name in OPTIC_OBJS:
        return MAT_OPTIC
    return MAT_ARMOR


def _build_bake_geometry(V_gt: np.ndarray, VT: np.ndarray, VN_gt: np.ndarray, objs: dict):
    """Gather all Tile 0 & Tile 3 triangles (hull, turret, mantlet, barrel, cupola, skirts, details)
    in neutral tank 3D coordinates with their exact atlas UVs, normals, edge-wear, and material IDs."""
    t0 = time.time()
    pos_tri = []   # (T, 3, 3)
    nrm_tri = []   # (T, 3, 3)
    uv_tri  = []   # (T, 3, 2)
    mat_tri = []   # (T,)
    vidx_tri = []  # (T, 3) original 3D vertex indices for dihedral edge-wear

    has_vn = len(VN_gt) > 1
    for nm, flist in objs.items():
        if 'гусеница' in nm or nm in GRILLE_OBJS:
            continue
        mid = classify_obj_material(nm)
        for (a, b, c) in flist:
            # Winding flipped (a, c, b) to match convert_tiger2.py X-mirror!
            verts = (a, c, b)
            us = [VT[v[1], 0] for v in verts if v[1] >= 0]
            vs = [VT[v[1], 1] for v in verts if v[1] >= 0]
            if len(us) < 3:
                continue
            tile_u = math.floor(min(us) + 1e-5)
            tile_v = math.floor(min(vs) + 1e-5)

            p0, p1, p2 = V_gt[verts[0][0]], V_gt[verts[1][0]], V_gt[verts[2][0]]
            fn = np.cross(p1 - p0, p2 - p0)
            fl = float(np.linalg.norm(fn))
            if fl < 1e-10:
                continue
            fn = fn / fl

            t_uv = np.empty((3, 2), dtype=np.float32)
            t_nrm = np.empty((3, 3), dtype=np.float32)
            for k, (vi, vti, vni) in enumerate(verts):
                u0 = max(0.0, min(1.0, float(VT[vti, 0] - tile_u)))
                v0 = max(0.0, min(1.0, float(1.0 - (VT[vti, 1] - tile_v))))
                if tile_u >= 1:
                    uu = 0.505 + u0 * 0.490
                    vv = 0.005 + v0 * 0.735
                else:
                    uu = u0 * 0.499
                    vv = v0
                t_uv[k, 0] = uu
                t_uv[k, 1] = vv
                if has_vn and vni >= 0:
                    nv = VN_gt[vni]
                    nl = float(np.linalg.norm(nv))
                    t_nrm[k] = nv / nl if nl > 1e-6 else fn
                else:
                    t_nrm[k] = fn

            pos_tri.append((p0, p1, p2))
            nrm_tri.append(t_nrm)
            uv_tri.append(t_uv)
            mat_tri.append(mid)
            vidx_tri.append((verts[0][0], verts[1][0], verts[2][0]))

    pos_tri = np.asarray(pos_tri, dtype=np.float32)
    nrm_tri = np.asarray(nrm_tri, dtype=np.float32)
    uv_tri  = np.asarray(uv_tri,  dtype=np.float32)
    mat_tri = np.asarray(mat_tri, dtype=np.uint8)
    vidx_tri = np.asarray(vidx_tri, dtype=np.int32)
    T = len(pos_tri)

    # Compute face normals and areas
    e1 = pos_tri[:, 1] - pos_tri[:, 0]
    e2 = pos_tri[:, 2] - pos_tri[:, 0]
    fn = np.cross(e1, e2)
    areas = 0.5 * np.linalg.norm(fn, axis=1)
    fn_unit = fn / np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-8)

    # 1. Compute 3D dihedral convex edge-wear per vertex (quantized 3D position welding!)
    qpos = np.round(V_gt * 500.0).astype(np.int64)
    # Map each unique quantized position to canonical id
    _, inv_v = np.unique(qpos, axis=0, return_inverse=True)
    tri_qv = inv_v[vidx_tri]  # (T, 3)
    edge_faces = defaultdict(list)
    for ti in range(T):
        if areas[ti] < 1e-6:
            continue
        q0, q1, q2 = int(tri_qv[ti, 0]), int(tri_qv[ti, 1]), int(tri_qv[ti, 2])
        for a, b in ((q0, q1), (q1, q2), (q2, q0)):
            if a != b:
                ek = (a, b) if a < b else (b, a)
                edge_faces[ek].append(ti)

    n_qv = int(inv_v.max()) + 1
    qv_wear = np.zeros(n_qv, dtype=np.float32)
    centroids = pos_tri.mean(axis=1)
    for (a, b), flist in edge_faces.items():
        if len(flist) == 2:
            t1, t2 = flist[0], flist[1]
            dot = float(np.clip(np.dot(fn_unit[t1], fn_unit[t2]), -1.0, 1.0))
            if dot < 0.80:  # > ~37 deg sharp corner
                # Check convexity: vector from face1 centroid to face2 centroid dot fn1 < 0 => convex!
                dvec = centroids[t2] - centroids[t1]
                if float(np.dot(dvec, fn_unit[t1])) < -1e-4:
                    strength = min(1.0, (0.85 - dot) * 1.1)
                    if strength > qv_wear[a]:
                        qv_wear[a] = strength
                    if strength > qv_wear[b]:
                        qv_wear[b] = strength
    wear_tri = qv_wear[tri_qv]  # (T, 3)

    # 2. Compute Bunnell Disk-Element 3D Ambient Occlusion via scipy.spatial.cKDTree!
    # Sample ~28,000 area-weighted surface disks across all triangles
    rng = np.random.default_rng(1944)
    probs = areas / np.maximum(areas.sum(), 1e-8)
    n_disks = 28000
    d_tidx = rng.choice(T, size=n_disks, p=probs)
    r1 = np.sqrt(rng.random(n_disks, dtype=np.float32))
    r2 = rng.random(n_disks, dtype=np.float32)
    b0 = 1.0 - r1
    b1 = r1 * (1.0 - r2)
    b2 = r1 * r2
    disk_pos = (
        pos_tri[d_tidx, 0] * b0[:, None]
        + pos_tri[d_tidx, 1] * b1[:, None]
        + pos_tri[d_tidx, 2] * b2[:, None]
    )
    disk_nrm = fn_unit[d_tidx]
    disk_area = float(areas.sum() / n_disks)  # uniform area per sample disk

    # Add synthetic ground plane disks at y = -1.20m so underside / lower hull / fenders get realistic ground bounce shadow!
    gx, gz = np.meshgrid(np.linspace(-2.5, 2.5, 25), np.linspace(-4.2, 4.2, 35))
    g_pos = np.stack([gx.ravel(), np.full(gx.size, -1.22), gz.ravel()], axis=-1).astype(np.float32)
    g_nrm = np.tile(np.array([[0.0, 1.0, 0.0]], dtype=np.float32), (len(g_pos), 1))
    all_dpos = np.vstack([disk_pos, g_pos])
    all_dnrm = np.vstack([disk_nrm, g_nrm])
    all_darea = np.concatenate([
        np.full(n_disks, disk_area, dtype=np.float32),
        np.full(len(g_pos), 0.06, dtype=np.float32),
    ])

    tree = cKDTree(all_dpos)

    # Evaluate AO at unique quantized vertices (fast!) with outward-facing average normal
    qv_pos = np.zeros((n_qv, 3), dtype=np.float64)
    qv_nrm = np.zeros((n_qv, 3), dtype=np.float64)
    qv_cnt = np.zeros((n_qv, 1), dtype=np.float64)
    for k in range(3):
        np.add.at(qv_pos, tri_qv[:, k], pos_tri[:, k])
        np.add.at(qv_nrm, tri_qv[:, k], fn_unit * areas[:, None])
        np.add.at(qv_cnt, tri_qv[:, k], 1.0)
    used_qv = np.where(qv_cnt[:, 0] > 0)[0]
    q_p = (qv_pos[used_qv] / qv_cnt[used_qv]).astype(np.float32)
    q_n = qv_nrm[used_qv].astype(np.float32)
    ql = np.linalg.norm(q_n, axis=1, keepdims=True)
    q_n = np.where(ql > 1e-8, q_n / np.maximum(ql, 1e-8), np.array([0.0, 1.0, 0.0], dtype=np.float32))

    # Query k=48 nearest disks in chunks
    K = 48
    ao_used = np.ones(len(used_qv), dtype=np.float32)
    batch = 4096
    for s0 in range(0, len(used_qv), batch):
        s1 = min(len(used_qv), s0 + batch)
        bp = q_p[s0:s1]
        bn = q_n[s0:s1]
        dists, idxs = tree.query(bp, k=K, workers=-1)
        vec = all_dpos[idxs] - bp[:, None, :]  # (B, K, 3)
        d2 = np.sum(vec * vec, axis=-1) + 1e-5
        inv_d = 1.0 / np.sqrt(d2)
        vdir = vec * inv_d[..., None]
        cos_r = np.maximum(0.0, np.sum(vdir * bn[:, None, :], axis=-1))
        # Emitter-facing factor (helps prevent self-shadowing from coplanar disks)
        cos_e = np.clip(-np.sum(vdir * all_dnrm[idxs], axis=-1), 0.15, 1.0)
        # Distance falloff (ignore > 1.25m)
        falloff = np.clip(1.0 - np.sqrt(d2) / 1.25, 0.0, 1.0)
        da = all_darea[idxs]
        occ = np.sum((cos_r * cos_e * falloff * da) / (d2 + da * 1.4 + 0.008), axis=-1)
        ao_used[s0:s1] = np.clip(1.0 - occ * 0.42, 0.36, 1.0)

    qv_ao = np.ones(n_qv, dtype=np.float32)
    qv_ao[used_qv] = ao_used
    ao_tri = qv_ao[tri_qv]  # (T, 3)

    print(f"[bake] Geometry prepared: {T:,} tris, {len(used_qv):,} unique verts, AO range [{ao_used.min():.2f}, {ao_used.max():.2f}] in {time.time()-t0:.2f}s")
    return pos_tri, nrm_tri, uv_tri, ao_tri, wear_tri, mat_tri


def rasterize_bake_maps(V_gt, VT, VN_gt, objs, cache_path: str, H: int = ATLAS_H, W: int = ATLAS_W, force: bool = False):
    """Rasterize 3D pos, normal, AO, edge-wear, and material IDs into (H, W) atlas maps with full seam dilation.
    Caches result to compressed .npz so regenerating camos is fast."""
    if (not force) and os.path.exists(cache_path):
        try:
            z = np.load(cache_path)
            if int(z['ver']) == BAKE_CACHE_VER and z['pos'].shape == (H, W, 3):
                print(f"[bake] Loaded cached 3D bake maps from {cache_path}")
                return {k: z[k] for k in ('pos', 'nrm', 'ao', 'wear', 'mat', 'valid')}
        except Exception:
            pass

    t0 = time.time()
    pos_tri, nrm_tri, uv_tri, ao_tri, wear_tri, mat_tri = _build_bake_geometry(V_gt, VT, VN_gt, objs)

    # Convert UVs to pixel coordinates
    px = uv_tri[:, :, 0] * (W - 1)
    py = uv_tri[:, :, 1] * (H - 1)

    pos_map   = np.zeros((H, W, 3), dtype=np.float32)
    nrm_map   = np.zeros((H, W, 3), dtype=np.float32)
    ao_map    = np.ones((H, W),     dtype=np.float32)
    wear_map  = np.zeros((H, W),    dtype=np.float32)
    mat_map   = np.zeros((H, W),    dtype=np.uint8)
    valid     = np.zeros((H, W),    dtype=bool)

    x_min = np.clip(np.floor(px.min(axis=1)).astype(np.int32), 0, W - 1)
    x_max = np.clip(np.ceil(px.max(axis=1)).astype(np.int32),  0, W - 1)
    y_min = np.clip(np.floor(py.min(axis=1)).astype(np.int32), 0, H - 1)
    y_max = np.clip(np.ceil(py.max(axis=1)).astype(np.int32),  0, H - 1)
    bw = x_max - x_min + 1
    bh = y_max - y_min + 1

    # Fast vectorized pass for tiny triangles (bbox <= 3x3 pixels — ~85% of detail tris!)
    tiny = np.where((bw <= 3) & (bh <= 3))[0]
    large = np.where((bw > 3) | (bh > 3))[0]
    print(f"[bake] Rasterizing {len(tiny):,} tiny tris (vectorized) + {len(large):,} medium/large tris onto {W}x{H}...")

    if len(tiny) > 0:
        cx = np.clip(np.round(px[tiny].mean(axis=1)).astype(np.int32), 0, W - 1)
        cy = np.clip(np.round(py[tiny].mean(axis=1)).astype(np.int32), 0, H - 1)
        p_c = pos_tri[tiny].mean(axis=1)
        n_c = nrm_tri[tiny].mean(axis=1)
        a_c = ao_tri[tiny].mean(axis=1)
        w_c = wear_tri[tiny].mean(axis=1)
        m_c = mat_tri[tiny]
        for dy in (-1, 0, 1):
            yy = np.clip(cy + dy, 0, H - 1)
            for dx in (-1, 0, 1):
                xx = np.clip(cx + dx, 0, W - 1)
                mask = ~valid[yy, xx]
                if np.any(mask):
                    ys, xs, idxs = yy[mask], xx[mask], mask
                    pos_map[ys, xs] = p_c[idxs]
                    nrm_map[ys, xs] = n_c[idxs]
                    ao_map[ys, xs]  = a_c[idxs]
                    wear_map[ys, xs] = w_c[idxs]
                    mat_map[ys, xs] = m_c[idxs]
                    valid[ys, xs]   = True
        # Overwrite exact centroid pixels cleanly
        pos_map[cy, cx] = p_c
        nrm_map[cy, cx] = n_c
        ao_map[cy, cx]  = a_c
        wear_map[cy, cx] = w_c
        mat_map[cy, cx] = m_c
        valid[cy, cx]   = True

    # Exact barycentric rasterizer for medium/large triangles!
    # Sort large->small so smaller details overwrite cleanly? Actually non-overlapping, so paint largest first then details on top
    large_area = bw[large] * bh[large]
    order = large[np.argsort(-large_area)]
    for ti in order:
        x0, x1 = int(x_min[ti]), int(x_max[ti])
        y0, y1 = int(y_min[ti]), int(y_max[ti])
        ax, ay = float(px[ti, 0]), float(py[ti, 0])
        bx, by = float(px[ti, 1]), float(py[ti, 1])
        cx, cy = float(px[ti, 2]), float(py[ti, 2])
        denom = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy)
        if abs(denom) < 1e-6:
            continue
        inv_d = 1.0 / denom
        xs = np.arange(x0, x1 + 1, dtype=np.float32)[None, :]
        ys = np.arange(y0, y1 + 1, dtype=np.float32)[:, None]
        l0 = ((by - cy) * (xs - cx) + (cx - bx) * (ys - cy)) * inv_d
        l1 = ((cy - ay) * (xs - cx) + (ax - cx) * (ys - cy)) * inv_d
        l2 = 1.0 - l0 - l1
        inside = (l0 >= -1e-4) & (l1 >= -1e-4) & (l2 >= -1e-4)
        if not np.any(inside):
            continue
        iy, ix = np.where(inside)
        b0 = l0[iy, ix]
        b1 = l1[iy, ix]
        b2 = l2[iy, ix]
        gy = y0 + iy
        gx = x0 + ix

        p = pos_tri[ti]
        n = nrm_tri[ti]
        a = ao_tri[ti]
        w = wear_tri[ti]
        pos_map[gy, gx]  = b0[:, None] * p[0] + b1[:, None] * p[1] + b2[:, None] * p[2]
        nrm_map[gy, gx]  = b0[:, None] * n[0] + b1[:, None] * n[1] + b2[:, None] * n[2]
        ao_map[gy, gx]   = b0 * a[0] + b1 * a[1] + b2 * a[2]
        wear_map[gy, gx] = b0 * w[0] + b1 * w[1] + b2 * w[2]
        mat_map[gy, gx]  = mat_tri[ti]
        valid[gy, gx]    = True

    # Normalize rasterized normals
    nl = np.linalg.norm(nrm_map, axis=-1, keepdims=True)
    nrm_map = np.where(nl > 1e-6, nrm_map / np.maximum(nl, 1e-6), np.array([0.0, 1.0, 0.0], dtype=np.float32))

    # Full morphological seam dilation separately inside Tile 0 (left) and Tile 3 (top-right)
    # so gutter/seam pixels get exact nearest island values (zero dark seam bleed at any mip level!)
    def dilate_region(y0, y1, x0, x1):
        sub_v = valid[y0:y1, x0:x1]
        if not np.any(sub_v):
            return
        _, (ni, nj) = distance_transform_edt(~sub_v, return_indices=True)
        pos_map[y0:y1, x0:x1]  = pos_map[y0:y1, x0:x1][ni, nj]
        nrm_map[y0:y1, x0:x1]  = nrm_map[y0:y1, x0:x1][ni, nj]
        ao_map[y0:y1, x0:x1]   = ao_map[y0:y1, x0:x1][ni, nj]
        wear_map[y0:y1, x0:x1] = wear_map[y0:y1, x0:x1][ni, nj]
        mat_map[y0:y1, x0:x1]  = mat_map[y0:y1, x0:x1][ni, nj]

    dilate_region(0, H, 0, 2048)
    dilate_region(0, 1536, 2048, W)

    # Gently smooth AO slightly in UV inside valid regions for silky transitions (no triangle facet banding)
    ao_map[:, :2048]      = gaussian_filter(ao_map[:, :2048], sigma=1.2)
    ao_map[:1536, 2048:]  = gaussian_filter(ao_map[:1536, 2048:], sigma=1.2)

    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    np.savez_compressed(
        cache_path,
        ver=np.int32(BAKE_CACHE_VER),
        pos=pos_map.astype(np.float16),
        nrm=nrm_map.astype(np.float16),
        ao=ao_map.astype(np.float16),
        wear=wear_map.astype(np.float16),
        mat=mat_map,
        valid=valid,
    )
    print(f"[bake] Rasterized & dilated 4096x2048 maps ({int(valid.sum()):,} covered px) in {time.time()-t0:.2f}s -> {cache_path}")
    return {'pos': pos_map, 'nrm': nrm_map, 'ao': ao_map, 'wear': wear_map, 'mat': mat_map, 'valid': valid}


# ==============================================================================
# 3D CONTINUOUS NOISE & WORLEY AMBUSH DOTS (100% SEAMLESS IN 3D TANK SPACE!)
# ==============================================================================

def _hash3(ix: np.ndarray, iy: np.ndarray, iz: np.ndarray, seed: int) -> np.ndarray:
    """Fast deterministic uint32 hash -> float32 in [0, 1) (NumPy 2.x overflow-safe)."""
    with np.errstate(over='ignore'):
        h = (ix.astype(np.uint32) * np.uint32(374761393)
             + iy.astype(np.uint32) * np.uint32(668265263)
             + iz.astype(np.uint32) * np.uint32(2147483647)
             + np.uint32(seed & 0xFFFFFFFF) * np.uint32(1274126177))
        h = (h ^ (h >> np.uint32(13))) * np.uint32(1274126177)
        h = (h ^ (h >> np.uint32(16))) & np.uint32(0x7FFFFFFF)
    return h.astype(np.float32) * np.float32(1.0 / 2147483648.0)


def value_noise_3d(x: np.ndarray, y: np.ndarray, z: np.ndarray, freq: float, seed: int) -> np.ndarray:
    """C1-continuous 3D value noise evaluated directly in 3D world meters (zero UV seams!)."""
    fx = x * freq
    fy = y * freq
    fz = z * freq
    ix = np.floor(fx).astype(np.int32)
    iy = np.floor(fy).astype(np.int32)
    iz = np.floor(fz).astype(np.int32)
    tx = fx - ix
    ty = fy - iy
    tz = fz - iz
    # Quintic smoothstep for smooth organic contours
    ux = tx * tx * tx * (tx * (tx * 6.0 - 15.0) + 10.0)
    uy = ty * ty * ty * (ty * (ty * 6.0 - 15.0) + 10.0)
    uz = tz * tz * tz * (tz * (tz * 6.0 - 15.0) + 10.0)

    c000 = _hash3(ix,     iy,     iz,     seed)
    c100 = _hash3(ix + 1, iy,     iz,     seed)
    c010 = _hash3(ix,     iy + 1, iz,     seed)
    c110 = _hash3(ix + 1, iy + 1, iz,     seed)
    c001 = _hash3(ix,     iy,     iz + 1, seed)
    c101 = _hash3(ix + 1, iy,     iz + 1, seed)
    c011 = _hash3(ix,     iy + 1, iz + 1, seed)
    c111 = _hash3(ix + 1, iy + 1, iz + 1, seed)

    x00 = c000 + (c100 - c000) * ux
    x10 = c010 + (c110 - c010) * ux
    x01 = c001 + (c101 - c001) * ux
    x11 = c011 + (c111 - c011) * ux
    y0  = x00 + (x10 - x00) * uy
    y1  = x01 + (x11 - x01) * uy
    return y0 + (y1 - y0) * uz


def fbm_3d(x: np.ndarray, y: np.ndarray, z: np.ndarray, base_freq: float, octaves: int, seed: int, persistence: float = 0.5) -> np.ndarray:
    acc = np.zeros_like(x, dtype=np.float32)
    amp = 1.0
    tot = 0.0
    freq = base_freq
    for o in range(octaves):
        acc += value_noise_3d(x, y, z, freq, seed + o * 101) * amp
        tot += amp
        amp *= persistence
        freq *= 2.03
    return acc / tot


def ambush_dots_3d(x: np.ndarray, y: np.ndarray, z: np.ndarray, cell_size: float = 0.145, dot_radius: float = 0.032, density: float = 0.52, seed: int = 777) -> np.ndarray:
    """3D Worley-sphere Hinterhalt-Tarnung ambush dots!
    Produces perfectly round, non-stretched organic paint dots across EVERY angle & UV seam!"""
    gx = x / cell_size
    gy = y / cell_size
    gz = z / cell_size
    ix = np.floor(gx).astype(np.int32)
    iy = np.floor(gy).astype(np.int32)
    iz = np.floor(gz).astype(np.int32)

    # Check the cell and nearest neighbor offset along each axis (2x2x2 nearest cells -> exact for jitter in [0.18..0.82]!)
    fx = gx - ix
    fy = gy - iy
    fz = gz - iz
    ox = np.where(fx < 0.5, -1, 1).astype(np.int32)
    oy = np.where(fy < 0.5, -1, 1).astype(np.int32)
    oz = np.where(fz < 0.5, -1, 1).astype(np.int32)

    best_mask = np.zeros_like(x, dtype=np.float32)
    for dx_sel in (0, 1):
        cx = ix + (ox if dx_sel else 0)
        for dy_sel in (0, 1):
            cy = iy + (oy if dy_sel else 0)
            for dz_sel in (0, 1):
                cz = iz + (oz if dz_sel else 0)
                keep = _hash3(cx, cy, cz, seed + 19) < density
                px = (cx + 0.22 + 0.56 * _hash3(cx, cy, cz, seed + 1)) * cell_size
                py = (cy + 0.22 + 0.56 * _hash3(cx, cy, cz, seed + 2)) * cell_size
                pz = (cz + 0.22 + 0.56 * _hash3(cx, cy, cz, seed + 3)) * cell_size
                rad = dot_radius * (0.65 + 0.70 * _hash3(cx, cy, cz, seed + 7))
                d = np.sqrt((x - px) ** 2 + (y - py) ** 2 + (z - pz) ** 2)
                # Soft-feathered brush edge (~5mm)
                m = np.where(keep, np.clip((rad - d) / 0.006, 0.0, 1.0), 0.0)
                best_mask = np.maximum(best_mask, m)
    return best_mask


# ==============================================================================
# HISTORICAL TIGER II CAMO & SEASONAL SCHEMES (CALIBRATED TO VANILLA MIUS-FRONT)
# ==============================================================================

# Vanilla Mius-Front calibrated late-war German RAL colors (benchmark: reg_pz6h1_dift_des / pat1 / pat2 / wint)
RAL_DUNKELGELB = np.array([162.0, 141.0,  94.0], dtype=np.float32)  # RAL 7028 Dunkelgelb
RAL_OLIVGRUN   = np.array([ 76.0,  91.0,  64.0], dtype=np.float32)  # RAL 6003 Olivgrun
RAL_ROTBRAUN   = np.array([106.0,  64.0,  50.0], dtype=np.float32)  # RAL 8017 Schokoladenbraun / Rotbraun
RAL_PRIMER     = np.array([104.0,  54.0,  44.0], dtype=np.float32)  # RAL 8012 Red-Oxide Primer (muted late 1945)
RAL_WHITEWASH  = np.array([194.0, 199.0, 203.0], dtype=np.float32)  # Chalky winter whitewash
COL_MUD_WET    = np.array([ 54.0,  44.0,  34.0], dtype=np.float32)  # Wet Ukrainian chernozem mud
COL_DUST_SUM   = np.array([154.0, 138.0, 102.0], dtype=np.float32)  # Dry summer steppe dust
COL_SNOW       = np.array([204.0, 210.0, 216.0], dtype=np.float32)  # Packed frost / snow


def _eval_scheme_3d(scheme: str, x: np.ndarray, y: np.ndarray, z: np.ndarray,
                    nx: np.ndarray, ny: np.ndarray, nz: np.ndarray,
                    n_macro1: np.ndarray, n_macro2: np.ndarray, n_med: np.ndarray,
                    n_fine: np.ndarray, dots_sm: np.ndarray, dots_lg: np.ndarray):
    """Evaluate a historical Tiger II camo & seasonal paint finish in 3D tank space.
    Returns (rgb float32 [H,W,3], wheel_base_rgb [3], wheel_camo2_rgb [3], season_tag str)."""
    # Slight diagonal projection coordinate for authentic German airbrush/hard-edge bands
    u_diag = x * 0.55 + y * 0.85 + z * 0.65
    v_diag = -x * 0.60 + y * 0.65 + z * 0.72

    if scheme == 'ambush':
        # Sep 1944 Factory Hinterhalt-Tarnung ("Ambush" Camo) — Default / Spring
        w1 = fbm_3d(x + 0.35 * n_med, y + 0.35 * n_med, z + 0.35 * n_med, 0.52, 3, 101)
        w2 = fbm_3d(x - 0.30 * n_med, y + 0.25 * n_med, z - 0.30 * n_med, 0.56, 3, 211)
        # Crisp hard-edged factory masks
        m_green = np.clip((w1 - 0.48) * 22.0, 0.0, 1.0)[..., None]
        m_brown = np.clip((w2 - 0.54) * 22.0, 0.0, 1.0)[..., None]
        col = RAL_DUNKELGELB * (1.0 - m_green) + RAL_OLIVGRUN * m_green
        col = col * (1.0 - m_brown) + RAL_ROTBRAUN * m_brown
        # Authentic contrasting Hinterhalt-Tarnung dots in 3D space!
        is_dark = np.maximum(m_green[..., 0], m_brown[..., 0]) > 0.45
        d_light = (dots_sm * is_dark)[..., None]
        d_dark  = (dots_sm * (~is_dark))[..., None]
        col = col * (1.0 - d_light) + (RAL_DUNKELGELB * 1.05) * d_light
        col = col * (1.0 - d_dark)  + (RAL_OLIVGRUN * 0.88) * d_dark
        return col, RAL_DUNKELGELB, RAL_OLIVGRUN, 'spring'

    elif scheme == 'wint':
        # Ardennes / Hungary Winter Whitewash (Dec 1944 - Feb 1945) over 3-tone camo!
        base_col, _, _, _ = _eval_scheme_3d('ambush', x, y, z, nx, ny, nz, n_macro1, n_macro2, n_med, n_fine, dots_sm, dots_lg)
        # Hand-brushed, field-worn chalky whitewash: heavier on tops, visibly rubbed/chipped off on
        # turret cheeks, glacis, side skirts, and lower hull so 25-35% of the 3-tone camo peeks through!
        brush = fbm_3d(x * 1.4, y * 1.0, z * 1.4, 1.45, 3, 909)
        patches = fbm_3d(x * 0.9, y * 1.1, z * 0.9, 0.95, 3, 941)
        streak = fbm_3d(x * 2.8, y * 0.45, z * 2.8, 2.2, 2, 977)
        cov = 0.62 + 0.24 * np.clip(ny, -0.25, 1.0) + (brush - 0.5) * 0.72 + (patches - 0.5) * 0.65 + (streak - 0.5) * 0.32
        # Lower hull sides & rear get whitewash heavily scrubbed off by mud/brush/snow
        cov -= np.clip((0.18 - y) * 0.65, 0.0, 0.48)
        # Sharp worn patches where whitewash flaked/rubbed away cleanly
        cov = np.clip((cov - 0.14) * 1.18, 0.0, 0.95)[..., None]
        # Subtle warm/cool chalk variation
        chalk = RAL_WHITEWASH + (n_fine[..., None] - 0.5) * 20.0
        col = base_col * (1.0 - cov) + chalk * cov
        return col, RAL_WHITEWASH * 0.90, RAL_DUNKELGELB * 0.84, 'wint'

    elif scheme == 'des':
        # Summer Ukraine / Steppe / Desert: Sun-bleached Dunkelgelb RAL 7028 with light soft field overspray
        gelb_sun = np.array([170.0, 149.0, 100.0], dtype=np.float32)
        band1 = np.sin(u_diag * 2.1 + n_macro1 * 5.2) * 0.5 + 0.5
        band2 = np.sin(v_diag * 2.4 + n_macro2 * 5.0 + 1.8) * 0.5 + 0.5
        m_green = np.clip((band1 - 0.72) * 3.8, 0.0, 0.72)[..., None]
        m_brown = np.clip((band2 - 0.78) * 3.6, 0.0, 0.65)[..., None]
        col = gelb_sun * (1.0 - m_green) + (RAL_OLIVGRUN * 1.08) * m_green
        col = col * (1.0 - m_brown) + (RAL_ROTBRAUN * 1.08) * m_brown
        return col, gelb_sun, RAL_OLIVGRUN, 'des'

    elif scheme == 'pat1':
        # Patchy No.1: Normandy / s.Pz.Abt. 503 Classic Soft-Edge Airbrushed 3-Tone Tri-Color (no dots!)
        w1 = fbm_3d(x * 0.85, y * 1.05, z * 0.75, 0.58, 3, 307)
        w2 = fbm_3d(x * 0.80, y * 1.10, z * 0.80, 0.62, 3, 419)
        # Soft feathered airbrush edges!
        m_green = np.clip((w1 - 0.44) * 5.2, 0.0, 1.0)[..., None]
        m_brown = np.clip((w2 - 0.52) * 5.0, 0.0, 1.0)[..., None]
        col = RAL_DUNKELGELB * (1.0 - m_green) + RAL_OLIVGRUN * m_green
        col = col * (1.0 - m_brown) + RAL_ROTBRAUN * m_brown
        return col, RAL_DUNKELGELB, RAL_OLIVGRUN, 'summer'

    elif scheme == 'pat2':
        # Patchy No.2 (Stepanovka What-If & Ardennes KG Peiper / s.SS-Pz.Abt. 501):
        # Bold high-contrast hard-edged diagonal/swirling 3-tone with larger contrasting "octopus" ring spots!
        b1 = np.sin(u_diag * 2.3 + n_macro1 * 6.5) * 0.5 + 0.5
        b2 = np.sin(v_diag * 1.9 - n_macro2 * 6.0 + 1.2) * 0.5 + 0.5
        m_green = np.clip((b1 - 0.46) * 18.0, 0.0, 1.0)[..., None]
        m_brown = np.clip((b2 - 0.55) * 18.0, 0.0, 1.0)[..., None]
        col = (RAL_DUNKELGELB * 0.98) * (1.0 - m_green) + (RAL_OLIVGRUN * 0.92) * m_green
        col = col * (1.0 - m_brown) + (RAL_ROTBRAUN * 0.95) * m_brown
        # Bold contrasting rings/spots (famous KG Peiper / s.Pz.Abt. 501 late-44 octopus/spotted variant)
        is_dark = np.maximum(m_green[..., 0], m_brown[..., 0]) > 0.45
        ring = (dots_lg * is_dark)[..., None]
        col = col * (1.0 - ring * 0.88) + (RAL_DUNKELGELB * 1.04) * (ring * 0.88)
        return col, RAL_OLIVGRUN * 0.95, RAL_DUNKELGELB, 'summer_dirty'

    elif scheme == 'pat3':
        # Patchy No.3: Spring 1945 Late-War Factory Paint-Shortage (RAL 8012 Red-Oxide Primer + Dark Olivgrun + scarce Dunkelgelb)
        w1 = fbm_3d(x * 0.9, y * 1.0, z * 0.8, 0.65, 3, 613)
        w2 = np.sin(u_diag * 2.8 + n_macro1 * 5.8) * 0.5 + 0.5
        # Primer & Dark Olivgrun dominate (~80%), with sharp scarce Dunkelgelb stripes (~20%)
        m_olive = np.clip((w1 - 0.46) * 20.0, 0.0, 1.0)[..., None]
        m_gelb  = np.clip((w2 - 0.72) * 22.0, 0.0, 1.0)[..., None]
        col = RAL_PRIMER * (1.0 - m_olive) + (RAL_OLIVGRUN * 0.88) * m_olive
        col = col * (1.0 - m_gelb) + (RAL_DUNKELGELB * 0.95) * m_gelb
        return col, RAL_OLIVGRUN * 0.88, RAL_PRIMER, 'spring_dirty'

    elif scheme == 'aut':
        # Autumn Ukraine: Rain-darkened 3-tone camo with heavy Eastern Front black-earth mud!
        base_col, _, _, _ = _eval_scheme_3d('pat1', x, y, z, nx, ny, nz, n_macro1, n_macro2, n_med, n_fine, dots_sm, dots_lg)
        # Damp darkened paint tones
        col = base_col * 0.86
        return col, RAL_DUNKELGELB * 0.82, RAL_OLIVGRUN * 0.80, 'aut'

    else:
        raise ValueError(f"Unknown camo scheme: {scheme}")


def _paint_bottom_right_zones(atlas_rgb: np.ndarray, wheel_c1: np.ndarray, wheel_c2: np.ndarray, season_tag: str, seed: int = 88):
    """Paint the 3 dedicated non-overlapping bottom-right zones (y=1536..2048, x=2048..4096):
      - Zone 2 (x=2048..2730): 800mm Combat Tracks (manganese steel + rust + seasonal dirt/mud/snow)
      - Zone 3 (x=2730..3412): Engine Deck Louvres / Grilles (dark metallic slats + seasonal frost/dust)
      - Zone 4 (x=3412..4096): Radial Steel-Rimmed Road Wheels / Sprockets / Idlers
    """
    rng = np.random.default_rng(seed)

    # --- Zone 2: Tracks (x=2048..2730, y=1536..2048 -> 682 x 512) ---
    tw, th = 682, 512
    ty = np.linspace(0, 1, th, dtype=np.float32)[:, None]
    tx = np.linspace(0, 1, tw, dtype=np.float32)[None, :]
    n_tr = np.array(Image.fromarray((rng.random((16, 22)) * 255).astype(np.uint8)).resize((tw, th), Image.BICUBIC), dtype=np.float32) / 255.0
    n_tr2 = np.array(Image.fromarray((rng.random((18, 24)) * 255).astype(np.uint8)).resize((tw, th), Image.BICUBIC), dtype=np.float32) / 255.0
    n_tr2 = 0.65 * n_tr2 + 0.35 * (np.array(Image.fromarray((rng.random((36, 48)) * 255).astype(np.uint8)).resize((tw, th), Image.BICUBIC), dtype=np.float32) / 255.0)
    grouser = (np.sin(ty * math.pi * 16.0) > 0.35).astype(np.float32)
    c_iron = np.array([62.0, 58.0, 54.0], dtype=np.float32)
    c_bright = np.array([104.0, 99.0, 94.0], dtype=np.float32)  # worn contact cleat tips
    c_rust = np.array([86.0, 58.0, 42.0], dtype=np.float32)
    tr = c_iron * (1.0 - n_tr[..., None] * 0.55) + c_rust * (n_tr[..., None] * 0.55)
    tr = tr * (1.0 - grouser[..., None] * 0.35) + c_bright * (grouser[..., None] * 0.35)
    if season_tag == 'wint':
        snow_m = np.clip((1.0 - grouser) * (n_tr2 * 0.95), 0.0, 0.78)[..., None]
        tr = tr * (1.0 - snow_m) + COL_SNOW * snow_m
    elif season_tag == 'aut':
        mud_m = np.clip((1.0 - grouser * 0.6) * (0.35 + 0.65 * n_tr2), 0.0, 0.82)[..., None]
        tr = tr * (1.0 - mud_m) + COL_MUD_WET * mud_m
    elif season_tag == 'des':
        dust_m = np.clip((1.0 - grouser * 0.5) * (0.25 + 0.55 * n_tr2), 0.0, 0.65)[..., None]
        tr = tr * (1.0 - dust_m) + COL_DUST_SUM * dust_m
    else:
        dirt_m = np.clip((1.0 - grouser * 0.7) * (n_tr2 * 0.45), 0.0, 0.45)[..., None]
        tr = tr * (1.0 - dirt_m) + np.array([78.0, 68.0, 54.0], dtype=np.float32) * dirt_m
    tr += rng.normal(0.0, 4.0, (th, tw, 1)).astype(np.float32)
    atlas_rgb[1536:2048, 2048:2730] = np.clip(tr, 18, 225).astype(np.uint8)

    # --- Zone 3a: Interior Swatches (x=2730..2858, y=1536..2048 -> 128 x 512) ---
    #   Top    (y=1536..1792, U=[0.672..0.692], V=[0.760..0.865]): pitch-black matte tank interior (open hatch wells)
    #   Bottom (y=1792..2048, U=[0.672..0.692], V=[0.885..0.990]): weathered German hatch-underside Elfenbein/primer
    atlas_rgb[1536:1792, 2730:2858] = np.array([7, 7, 9], dtype=np.uint8)
    und_noise = rng.normal(0.0, 4.0, (256, 128, 1)).astype(np.float32)
    und_col = np.array([96.0, 91.0, 78.0], dtype=np.float32) + und_noise
    atlas_rgb[1792:2048, 2730:2858] = np.clip(und_col, 68, 122).astype(np.uint8)

    # --- Zone 3b: Engine Grilles (x=2858..3412, y=1536..2048 -> 554 x 512) ---
    gw, gh = 554, 512
    gy = np.arange(gh)[:, None]
    gx = np.arange(gw)[None, :]
    slat = ((gx % 24) < 9).astype(np.float32)
    cross = ((gy % 48) < 5).astype(np.float32)
    # Fine hexagonal/wire mesh detail over louvres
    mesh = (((gx + gy) % 12) < 2).astype(np.float32) * 0.35
    bar = np.clip(np.maximum(slat, cross) + mesh, 0.0, 1.0)[..., None]
    c_bay = np.array([18.0, 17.0, 16.0], dtype=np.float32)
    c_bar = wheel_c1 * 0.42 + np.array([32.0, 30.0, 28.0], dtype=np.float32) * 0.58
    if season_tag == 'wint':
        c_bar = c_bar * 0.55 + COL_SNOW * 0.45
    gr = c_bay * (1.0 - bar) + c_bar * bar
    gr += rng.normal(0.0, 3.0, (gh, gw, 1)).astype(np.float32)
    atlas_rgb[1536:2048, 2858:3412] = np.clip(gr, 10, 220).astype(np.uint8)

    # --- Zone 4: Radial Tiger II Steel-Rimmed Road Wheels (x=3412..4096, y=1536..2048 -> 684 x 512) ---
    ww, wh = 684, 512
    wy = np.linspace(-1.0, 1.0, wh, dtype=np.float32)[:, None]
    wx = np.linspace(-1.0, 1.0, ww, dtype=np.float32)[None, :]
    r = np.sqrt(wx * wx + wy * wy)
    ang = np.arctan2(wy, wx)
    n_wh = np.array(Image.fromarray((rng.random((12, 16)) * 255).astype(np.uint8)).resize((ww, wh), Image.BICUBIC), dtype=np.float32) / 255.0
    n_wh2 = np.array(Image.fromarray((rng.random((14, 18)) * 255).astype(np.uint8)).resize((ww, wh), Image.BICUBIC), dtype=np.float32) / 255.0
    n_wh2 = 0.70 * n_wh2 + 0.30 * (np.array(Image.fromarray((rng.random((32, 42)) * 255).astype(np.uint8)).resize((ww, wh), Image.BICUBIC), dtype=np.float32) / 255.0)

    # Base painted dished wheel face with subtle 2-tone camo blotch
    camo_m = np.clip((n_wh - 0.52) * 6.0, 0.0, 0.65)[..., None]
    wh_col = wheel_c1 * (1.0 - camo_m) + wheel_c2 * camo_m

    # Concentric stamped steel dish shading (darker recessed ring around r=0.58..0.78 and hub collar r=0.22..0.30)
    dish_ao = 1.0 - 0.22 * np.exp(-((r - 0.68) / 0.11) ** 2) - 0.26 * np.exp(-((r - 0.26) / 0.05) ** 2)
    # 8-bolt ring shading around hubcap
    bolts = np.exp(-((r - 0.42) / 0.035) ** 2) * (np.cos(ang * 8.0) * 0.5 + 0.5)
    wh_col = wh_col * dish_ao[..., None] * (1.0 - bolts[..., None] * 0.22)

    # Outer steel tire contact rim (r > 0.84): bare worn steel + rust/grime (historically Tiger II Stahlrollen had bare steel outer rims!)
    rim_m = np.clip((r - 0.82) / 0.05, 0.0, 1.0)[..., None]
    c_rim = np.array([108.0, 104.0, 100.0], dtype=np.float32) * (0.75 + 0.35 * n_wh2[..., None])
    wh_col = wh_col * (1.0 - rim_m) + c_rim * rim_m

    # Dark greased center hubcap
    hub_m = np.clip((0.20 - r) / 0.04, 0.0, 1.0)[..., None]
    wh_col = wh_col * (1.0 - hub_m * 0.35) + np.array([48.0, 44.0, 40.0], dtype=np.float32) * (hub_m * 0.35)

    # Seasonal wheel grime / dust / mud / snow
    if season_tag == 'wint':
        sn = np.clip((r - 0.28) * 1.1 * n_wh2, 0.0, 0.72)[..., None]
        wh_col = wh_col * (1.0 - sn) + COL_SNOW * sn
    elif season_tag == 'aut':
        md = np.clip((0.30 + 0.65 * r) * (0.45 + 0.55 * n_wh2), 0.0, 0.82)[..., None]
        wh_col = wh_col * (1.0 - md) + COL_MUD_WET * md
    elif season_tag == 'des':
        ds = np.clip((0.20 + 0.55 * r) * (0.4 + 0.6 * n_wh2), 0.0, 0.62)[..., None]
        wh_col = wh_col * (1.0 - ds) + COL_DUST_SUM * ds
    else:
        dr = np.clip((0.15 + 0.45 * r) * n_wh2, 0.0, 0.45)[..., None]
        wh_col = wh_col * (1.0 - dr) + np.array([76.0, 66.0, 52.0], dtype=np.float32) * dr

    wh_col += rng.normal(0.0, 3.5, (wh, ww, 1)).astype(np.float32)
    atlas_rgb[1536:2048, 3412:4096] = np.clip(wh_col, 18, 225).astype(np.uint8)


def _build_norsp_maps(bake: dict, tex_src_dir: str) -> tuple:
    """Build calibrated 4096x2048 GRAVITECH3 DXT5 normal/specular/roughness maps:
      - bump_pz6b_norsp       (base rolled armor + cast steel + metallic rims + bevelled grilles & tracks)
      - bump_pz6b_norsp_wint  (winter matte chalky whitewash roughness/specular)
    Calibrated to vanilla bump_pz6h1_norsp stats: R=Nx (~128), G=Ny (~128), B=spec (~22-110), A=rough/AO (~175-235).
    """
    H, W = ATLAS_H, ATLAS_W
    pos = bake['pos'].astype(np.float32)
    wear = bake['wear'].astype(np.float32)
    ao = bake['ao'].astype(np.float32)
    mat = bake['mat']

    # Load Tile 0 original Norma.png & Rough.png (preserving weld seams & hull panel relief!)
    files = os.listdir(tex_src_dir)
    def find_tex(suffix):
        for fn in files:
            if suffix.lower() in fn.lower() and fn.lower().endswith('.png'):
                return os.path.join(tex_src_dir, fn)
        raise FileNotFoundError(suffix)

    norm_t0  = np.array(Image.open(find_tex('Norma')).convert('RGB'), dtype=np.float32)
    rough_t0 = np.array(Image.open(find_tex('Rough')).convert('L'),   dtype=np.float32) / 255.0

    nx = np.full((H, W), 128.0, dtype=np.float32)
    ny = np.full((H, W), 128.0, dtype=np.float32)
    spec = np.full((H, W), 24.0, dtype=np.float32)
    alpha = np.full((H, W), 205.0, dtype=np.float32)

    # 1. Tile 0 (left half): use Norma.png micro-relief gently attenuated so no faceted rainbow artifacts!
    # Keep high-frequency surface detail while dampening extreme baked-wheel circles in bottom-left
    nx[:, :2048] = 128.0 + (norm_t0[:, :, 0] - 128.0) * 0.65
    ny[:, :2048] = 128.0 + ((255.0 - norm_t0[:, :, 1]) - 128.0) * 0.65
    spec[:, :2048] = np.clip((1.0 - rough_t0) * 48.0 + 16.0, 12.0, 95.0)
    alpha[:, :2048] = np.clip(175.0 + rough_t0 * 60.0, 165.0, 240.0)

    # 2. Tile 3 (top-right): 3D seamless rolled-homogeneous-armor (RHA) steel micro-grain + cast mantlet pitting!
    px3 = pos[:1536, 2048:, 0]
    py3 = pos[:1536, 2048:, 1]
    pz3 = pos[:1536, 2048:, 2]
    # Rolled steel fine pitting (3D continuous -> zero seam!)
    rha_x = value_noise_3d(px3, py3, pz3, 38.0, 501) - 0.5
    rha_y = value_noise_3d(px3, py3, pz3, 38.0, 509) - 0.5
    # Coarser cast steel roughness on mantlet & cupola (y > 0.85, z > 1.15 or cupola ring)
    is_cast = ((pz3 > 1.15) & (py3 > 0.72) & (np.abs(px3) < 0.45)) | (py3 > 1.62)
    amp = np.where(is_cast, 24.0, 11.0).astype(np.float32)
    nx[:1536, 2048:] = 128.0 + rha_x * amp
    ny[:1536, 2048:] = 128.0 + rha_y * amp
    spec[:1536, 2048:] = 22.0 + (0.5 - rha_x) * 14.0
    alpha[:1536, 2048:] = 195.0 + ao[:1536, 2048:] * 35.0

    # Boost specular on bare steel, gunmetal, optics, and worn armor edges!
    is_metal = (mat == MAT_STEEL) | (mat == MAT_GUNMET)
    spec = np.where(is_metal, np.clip(spec * 2.2 + 28.0, 35.0, 115.0), spec)
    spec = np.where(mat == MAT_OPTIC, 125.0, spec)
    spec = np.where(mat == MAT_EXHAUST, 14.0, spec)
    spec = np.clip(spec + wear * 46.0, 10.0, 130.0)
    alpha = np.where(is_metal, np.clip(alpha - 28.0, 145.0, 220.0), alpha)

    # 3. Zone 2 (Tracks: x=2048..2730, y=1536..2048): raised grouser bar normal relief!
    ty = np.linspace(0, 1, 512, dtype=np.float32)[:, None]
    dy_gr = np.cos(ty * math.pi * 16.0) * 28.0
    nx[1536:2048, 2048:2730] = 128.0
    ny[1536:2048, 2048:2730] = np.clip(128.0 + dy_gr, 90.0, 166.0)
    spec[1536:2048, 2048:2730] = np.where(np.sin(ty * math.pi * 16.0) > 0.35, 88.0, 26.0)
    alpha[1536:2048, 2048:2730] = 185.0

    # 4a. Zone 3a (Interior swatches: x=2730..2858, y=1536..2048): zero-glare matte black well + matte underside
    nx[1536:2048, 2730:2858] = 128.0
    ny[1536:2048, 2730:2858] = 128.0
    spec[1536:1792, 2730:2858] = 0.0
    alpha[1536:1792, 2730:2858] = 252.0
    spec[1792:2048, 2730:2858] = 14.0
    alpha[1792:2048, 2730:2858] = 228.0

    # 4b. Zone 3b (Grilles: x=2858..3412, y=1536..2048): crisp bevelled louvre slats!
    gx = np.arange(554)[None, :]
    gy = np.arange(512)[:, None]
    slat_phase = gx % 24
    gnx = np.where(slat_phase == 0, 168.0, np.where(slat_phase == 8, 88.0, 128.0))
    cross_phase = gy % 48
    gny = np.where(cross_phase == 0, 168.0, np.where(cross_phase == 4, 88.0, 128.0))
    nx[1536:2048, 2858:3412] = gnx
    ny[1536:2048, 2858:3412] = gny
    spec[1536:2048, 2858:3412] = np.where((slat_phase < 9) | (cross_phase < 5), 55.0, 8.0)
    alpha[1536:2048, 2858:3412] = 200.0

    # 5. Zone 4 (Wheels: x=3412..4096, y=1536..2048): concentric dished normal + bright metallic outer rim!
    wy = np.linspace(-1.0, 1.0, 512, dtype=np.float32)[:, None]
    wx = np.linspace(-1.0, 1.0, 684, dtype=np.float32)[None, :]
    r = np.sqrt(wx * wx + wy * wy) + 1e-5
    slope = -np.sin((r - 0.55) * 9.0) * np.exp(-((r - 0.55) / 0.25) ** 2) * 26.0
    nx[1536:2048, 3412:4096] = np.clip(128.0 + (wx / r) * slope, 96.0, 160.0)
    ny[1536:2048, 3412:4096] = np.clip(128.0 + (wy / r) * slope, 96.0, 160.0)
    spec[1536:2048, 3412:4096] = np.where(r > 0.84, 96.0, 26.0)
    alpha[1536:2048, 3412:4096] = np.where(r > 0.84, 170.0, 210.0)

    norsp_base = np.stack([
        np.clip(nx, 0, 255),
        np.clip(ny, 0, 255),
        np.clip(spec, 0, 255),
        np.clip(alpha, 0, 255),
    ], axis=-1).astype(np.uint8)

    # Winter norsp: matte chalky whitewash (lower metal/paint spec, higher roughness, subtle frost glint on tops)
    nrm_y = bake['nrm'][:, :, 1].astype(np.float32)
    spec_wint = np.clip(spec * 0.52 + np.clip(nrm_y, 0.0, 1.0) * 18.0 + 10.0, 14.0, 82.0)
    alpha_wint = np.clip(alpha + 18.0, 180.0, 248.0)
    norsp_wint = np.stack([
        np.clip(nx, 0, 255),
        np.clip(ny, 0, 255),
        spec_wint,
        alpha_wint,
    ], axis=-1).astype(np.uint8)

    return norsp_base, norsp_wint


def _synthesize_diffuse(scheme: str, bake: dict, shared_noise: dict, detail_t0: np.ndarray) -> np.ndarray:
    """Synthesize a complete 4096x2048 diffuse texture for a given historical camo/season scheme."""
    H, W = ATLAS_H, ATLAS_W
    pos = bake['pos'].astype(np.float32)
    nrm = bake['nrm'].astype(np.float32)
    ao  = bake['ao'].astype(np.float32)
    wear = bake['wear'].astype(np.float32)
    mat = bake['mat']

    x, y, z = pos[:, :, 0], pos[:, :, 1], pos[:, :, 2]
    nx, ny, nz = nrm[:, :, 0], nrm[:, :, 1], nrm[:, :, 2]

    col, wh_c1, wh_c2, season_tag = _eval_scheme_3d(
        scheme, x, y, z, nx, ny, nz,
        shared_noise['macro1'], shared_noise['macro2'], shared_noise['med'],
        shared_noise['fine'], shared_noise['dots_sm'], shared_noise['dots_lg'],
    )

    n_med = shared_noise['med']
    n_fine = shared_noise['fine']
    n_streak = shared_noise['streak']

    # 1. Apply non-paint sub-object materials (spare tracks, shackles, exhausts, gunmetal tools/MGs, wood, optics)
    # Spare tracks & forged tow shackles: dark oxidized manganese steel + light rust
    c_steel = np.array([58.0, 54.0, 50.0], dtype=np.float32) * (0.78 + 0.44 * n_fine[..., None]) + np.array([22.0, 10.0, 4.0], dtype=np.float32) * (n_med[..., None] * 0.55)
    # Rear exhaust pipes: heavily rusted & heat-oxidized iron
    c_exh = np.array([94.0, 54.0, 36.0], dtype=np.float32) * (0.65 + 0.55 * n_fine[..., None]) + np.array([34.0, 28.0, 26.0], dtype=np.float32) * 0.25
    # Gunmetal / tools / cables / MG34 barrels: dark oiled blued steel
    c_gun = np.array([44.0, 46.0, 48.0], dtype=np.float32) * (0.75 + 0.45 * n_fine[..., None])
    # Shovel / tool wood handle
    c_wood = np.array([112.0, 84.0, 56.0], dtype=np.float32) * (0.80 + 0.35 * n_fine[..., None])
    # Dark armored optic / headlight lens
    c_opt = np.array([24.0, 28.0, 32.0], dtype=np.float32)

    col = np.where((mat == MAT_STEEL)[..., None],   c_steel, col)
    col = np.where((mat == MAT_EXHAUST)[..., None], c_exh,   col)
    col = np.where((mat == MAT_GUNMET)[..., None],  c_gun,   col)
    col = np.where((mat == MAT_WOOD)[..., None],    c_wood,  col)
    col = np.where((mat == MAT_OPTIC)[..., None],   c_opt,   col)

    # 2. Chipped paint & worn dark gunmetal steel along sharp convex armor edges!
    edge_chip = np.clip(wear * (0.45 + 0.85 * n_fine) - 0.15, 0.0, 0.72)
    # Stronger chipping on winter whitewash edges (revealing dark undercoat/steel)
    if season_tag == 'wint':
        edge_chip = np.clip(edge_chip * 1.25, 0.0, 0.82)
    c_chip = np.array([58.0, 55.0, 52.0], dtype=np.float32)
    col = col * (1.0 - edge_chip[..., None] * 0.65) + c_chip * (edge_chip[..., None] * 0.65)

    # 3. Realistic vertical rain/grime streaks & mottled field patina on armor plates
    vert_fac = np.clip(1.0 - np.abs(ny) * 1.10, 0.0, 1.0)
    streak_dark = vert_fac * np.clip((n_streak - 0.50) * 1.9, 0.0, 0.30)
    col *= (1.0 - streak_dark[..., None])

    # Mottled field paint fade / oil / grime variation (breaks up smooth CG look on flat armor!)
    n_micro = shared_noise['micro']
    patina = (0.86 + 0.24 * n_med) * (0.88 + 0.22 * n_fine) * (0.93 + 0.14 * n_micro)
    # Subtle dark oil/boot-scuffing around engine deck & turret roof hatches
    deck_grime = np.clip((ny - 0.55) * 1.8, 0.0, 1.0) * np.clip((n_fine - 0.52) * 1.6, 0.0, 0.24)
    col *= (patina * (1.0 - deck_grime))[..., None]

    # 4. Subtle Tile 0 high-frequency weld/panel shading from Norma.png gradient (left half only)
    col[:, :2048] *= detail_t0[:, :, None]

    # 5. Realistic gun-muzzle propellant soot (front of KwK 43 L/71 barrel z > 5.30m) & rear exhaust soot
    muzzle_soot = np.clip((z - 5.25) / 0.75, 0.0, 1.0) * (np.abs(x) < 0.35) * (y > 0.75) * (y < 1.35)
    muzzle_soot = np.clip(muzzle_soot * (0.72 + 0.28 * n_fine), 0.0, 0.85)
    col = col * (1.0 - muzzle_soot[..., None]) + np.array([22.0, 21.0, 20.0], dtype=np.float32) * muzzle_soot[..., None]

    exh_soot = np.clip((-3.30 - z) / 0.48, 0.0, 1.0) * np.clip(1.0 - np.abs(x) / 0.75, 0.0, 1.0) * np.clip((y + 0.15) / 0.75, 0.0, 1.0)
    exh_soot = np.clip(exh_soot * 0.55, 0.0, 0.55)
    col = col * (1.0 - exh_soot[..., None]) + np.array([26.0, 23.0, 21.0], dtype=np.float32) * exh_soot[..., None]

    # 6. Seasonal environmental accumulation (Mud / Dust / Snow!)
    low_h = np.clip((0.35 - y) / 1.10, 0.0, 1.0)
    if season_tag == 'wint':
        # Packed snow & frost settling in horizontal recesses & upward faces (ny > 0.50) + lower icy slush
        snow_top = np.clip((ny - 0.45) * 1.8, 0.0, 1.0) * np.clip((n_med - 0.36) * 2.1, 0.0, 1.0)
        # Extra snow tucked into turret-ring/hull-roof/fender crevices (where ao < 0.85 and ny > 0.4)
        snow_crev = np.clip((ny - 0.40) * 1.5, 0.0, 1.0) * np.clip((0.88 - ao) * 2.5, 0.0, 0.85)
        snow_m = np.clip(np.maximum(snow_top * 0.55, snow_crev * 0.75), 0.0, 0.85)[..., None]
        col = col * (1.0 - snow_m) + COL_SNOW * snow_m
        # Slushy grey-brown lower-hull splash
        slush_m = np.clip(low_h * (0.35 + 0.65 * n_fine) * 0.55, 0.0, 0.55)[..., None]
        col = col * (1.0 - slush_m) + np.array([86.0, 82.0, 76.0], dtype=np.float32) * slush_m
    elif season_tag == 'aut':
        # Heavy dark Eastern Front chernozem mud climbing up lower glacis, side skirts, rear plate & fenders!
        mud_h = np.clip((0.55 - y) / 1.15, 0.0, 1.0)
        splatter = np.clip((n_fine - 0.30) * 1.7 + (n_med - 0.40) * 0.8, 0.0, 1.0)
        mud_m = np.clip(mud_h * splatter * 0.92, 0.0, 0.86)[..., None]
        col = col * (1.0 - mud_m) + COL_MUD_WET * mud_m
    elif season_tag == 'des':
        # Warm dry steppe dust settling on lower hull, fenders, and horizontal shelves
        dust_low = low_h * (0.45 + 0.55 * n_med) * 0.58
        dust_top = np.clip(ny, 0.0, 1.0) * (0.3 + 0.5 * n_med) * 0.22
        dust_m = np.clip(np.maximum(dust_low, dust_top), 0.0, 0.60)[..., None]
        col = col * (1.0 - dust_m) + COL_DUST_SUM * dust_m
    else:
        # Spring / Summer field dust & light lower-hull dirt
        dirty_k = 0.62 if 'dirty' in season_tag else 0.42
        dirt_m = np.clip(low_h * (0.35 + 0.65 * n_med) * dirty_k, 0.0, 0.55)[..., None]
        col = col * (1.0 - dirt_m) + np.array([92.0, 80.0, 60.0], dtype=np.float32) * dirt_m

    # 7. Apply baked 3D Ambient Occlusion (rich shadows without crushing detail)
    ao_shade = (0.32 + 0.68 * ao)
    col = col * ao_shade[..., None]

    out_rgb = np.clip(col, 14.0, 232.0).astype(np.uint8)

    # 8. Paint bottom-right dedicated Zones 2, 3, 4 (Tracks, Engine Grilles, Radial Road Wheels)
    _paint_bottom_right_zones(out_rgb, wh_c1, wh_c2, season_tag, seed=88 + abs(hash(scheme)) % 997)
    return out_rgb


def _synthesize_ostov_wreck(base_ambush_rgb: np.ndarray, bake: dict, shared_noise: dict) -> np.ndarray:
    """Build a realistic burned-out & fire-oxidized Tiger II wreck diffuse texture (reg_pz6b_ostov_dift)."""
    pos = bake['pos'].astype(np.float32)
    ao  = bake['ao'].astype(np.float32)
    n_med = shared_noise['med']
    n_fine = shared_noise['fine']
    y, z = pos[:, :, 1], pos[:, :, 2]

    # Charred black hull/turret + oxidized orange-brown burned steel + pale fire-ash patches around hatches & engine deck
    char = base_ambush_rgb.astype(np.float32) * 0.20 + np.array([22.0, 19.0, 17.0], dtype=np.float32)
    rust_ox = np.array([88.0, 48.0, 30.0], dtype=np.float32) * (0.7 + 0.5 * n_fine[..., None])
    ash = np.array([112.0, 106.0, 98.0], dtype=np.float32) * (0.75 + 0.35 * n_fine[..., None])

    m_rust = np.clip((n_med - 0.38) * 2.2, 0.0, 0.72)[..., None]
    # Heavy fire-ash near engine deck (z < -0.5, y > 0.3) and turret hatches (y > 1.2)
    hot_zone = np.clip((y - 0.35) * 0.8, 0.0, 1.0) * np.clip((n_fine - 0.56) * 3.0, 0.0, 0.65)
    m_ash = hot_zone[..., None]

    col = char * (1.0 - m_rust) + rust_ox * m_rust
    col = col * (1.0 - m_ash) + ash * m_ash
    col *= (0.40 + 0.60 * ao)[..., None]

    out = np.clip(col, 12.0, 165.0).astype(np.uint8)
    # Keep bottom-right tracks/grilles/wheels scorched & rusted
    out[1536:2048, 2048:4096] = np.clip(
        base_ambush_rgb[1536:2048, 2048:4096].astype(np.float32) * 0.24 + np.array([26.0, 18.0, 14.0]),
        12.0, 130.0
    ).astype(np.uint8)
    return out


def build_all_tiger2_textures(V_gt, VT, VN_gt, objs, tex_src_dir: str, work_dir: str, force_bake: bool = False) -> dict:
    """Bake 3D geometry maps (cached) and compile the complete seasonal & historical Tiger II texture suite
    into GRAVITECH3 ATF1 DXT1/DXT5 blobs ready for tex_tiger2.flatdata."""
    t_all = time.time()
    os.makedirs(work_dir, exist_ok=True)
    cache_path = os.path.join(work_dir, 'tiger2_bake_4k.npz')
    bake = rasterize_bake_maps(V_gt, VT, VN_gt, objs, cache_path, force=force_bake)

    # Precompute shared 3D noise fields ONCE across the 4096x2048 atlas (massive speedup for 7 camos!)
    t_n = time.time()
    pos = bake['pos'].astype(np.float32)
    x, y, z = pos[:, :, 0], pos[:, :, 1], pos[:, :, 2]
    shared_noise = {
        'macro1':  fbm_3d(x, y, z, 0.55, 3, 42),
        'macro2':  fbm_3d(x, y, z, 0.60, 3, 137),
        'med':     fbm_3d(x, y, z, 1.40, 3, 251),
        'fine':    fbm_3d(x, y, z, 6.50, 2, 389),
        'micro':   value_noise_3d(x, y, z, 22.0, 617),
        'streak':  fbm_3d(x * 3.8, y * 0.55, z * 3.8, 1.60, 2, 521),
        'dots_sm': ambush_dots_3d(x, y, z, cell_size=0.145, dot_radius=0.041, density=0.62, seed=777),
        'dots_lg': ambush_dots_3d(x, y, z, cell_size=0.225, dot_radius=0.056, density=0.42, seed=888),
    }
    print(f"[bake] Precomputed 7 shared 3D continuous noise/dot fields in {time.time()-t_n:.2f}s")

    # Extract subtle panel/weld luminance detail from Tile 0 Norma.png (high-pass curvature shading)
    files = os.listdir(tex_src_dir)
    norm_path = next(os.path.join(tex_src_dir, fn) for fn in files if 'norma' in fn.lower() and fn.lower().endswith('.png'))
    norm_t0 = np.array(Image.open(norm_path).convert('RGB'), dtype=np.float32)
    # Deviation from flat normal (128,128) highlights weld seams & bolts gently (0.86..1.04)
    ndev = np.sqrt(((norm_t0[:, :, 0] - 128.0) / 128.0) ** 2 + ((norm_t0[:, :, 1] - 128.0) / 128.0) ** 2)
    detail_t0 = np.clip(1.02 - ndev * 0.22, 0.84, 1.04).astype(np.float32)

    # 1. Build normal/specular maps (base + winter)
    norsp_base, norsp_wint = _build_norsp_maps(bake, tex_src_dir)
    norsp_base_png = os.path.join(work_dir, 'bump_pz6b_norsp.png')
    norsp_wint_png = os.path.join(work_dir, 'bump_pz6b_norsp_wint.png')
    Image.fromarray(norsp_base, mode='RGBA').save(norsp_base_png)
    Image.fromarray(norsp_wint, mode='RGBA').save(norsp_wint_png)

    res = {
        'bump_pz6b_norsp':      png_to_atf1(norsp_base_png, work_dir, b'DXT5'),
        'bump_pz6b_norsp_wint': png_to_atf1(norsp_wint_png, work_dir, b'DXT5'),
    }

    # 2. Build all 7 historical/seasonal diffuse camos + ostov wreck!
    schemes = [
        ('ambush', 'reg_pz6b_dift'),
        ('wint',   'reg_pz6b_dift_wint'),
        ('des',    'reg_pz6b_dift_des'),
        ('pat1',   'reg_pz6b_dift_pat1'),
        ('pat2',   'reg_pz6b_dift_pat2'),
        ('pat3',   'reg_pz6b_dift_pat3'),
        ('aut',    'reg_pz6b_dift_aut'),
    ]
    ambush_rgb = None
    for scheme, tex_name in schemes:
        ts = time.time()
        rgb = _synthesize_diffuse(scheme, bake, shared_noise, detail_t0)
        if scheme == 'ambush':
            ambush_rgb = rgb
        png_path = os.path.join(work_dir, f'{tex_name}.png')
        Image.fromarray(rgb, mode='RGB').save(png_path)
        res[tex_name] = png_to_atf1(png_path, work_dir, b'DXT1')
        print(f"  Built {tex_name:24s} ({len(res[tex_name]):,} B DXT1) in {time.time()-ts:.2f}s")

    # 3. Burned-out wreck diffuse
    ostov_rgb = _synthesize_ostov_wreck(ambush_rgb, bake, shared_noise)
    ostov_png = os.path.join(work_dir, 'reg_pz6b_ostov_dift.png')
    Image.fromarray(ostov_rgb, mode='RGB').save(ostov_png)
    res['reg_pz6b_ostov_dift'] = png_to_atf1(ostov_png, work_dir, b'DXT1')
    print(f"  Built {'reg_pz6b_ostov_dift':24s} ({len(res['reg_pz6b_ostov_dift']):,} B DXT1)")
    print(f"[bake] All {len(res)} ATF1 textures built in {time.time()-t_all:.2f}s!")
    return res
