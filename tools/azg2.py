"""AZG2 (.go2) binary mesh compiler for GRAVITECH3 v6.02 (Mius-Front).
Supports:
  - Hierarchical chunk tree (320-byte chunk entries + 4x4 row-major matrices + Sedgewick chunk hash table)
  - Materials (96-byte entries: diffuse + normal/spec texture names)
  - Optional LOD 0 PNTl ballistic/collision mesh (uint32 indices, SoA float4 pos/norm/uv)
  - 3 visual GXT2 LODs (uint16 indices, 32-byte interleaved D3D9 vertices: float3 pos, short2n uv, ubyte4 col, ubyte4n N/T/B)
  - ITABS (visible chunk index lists per visual LOD)
"""
import struct
import numpy as np
from azp3 import grav_hash_str, build_hash_table, next_pow2

def align(n: int, a: int) -> int:
    return (n + a - 1) & ~(a - 1)

def compute_tangents_and_normals(pos: np.ndarray, uvs: np.ndarray, tris: np.ndarray, normals: np.ndarray = None):
    """Compute smooth/area-weighted vertex normals (if missing), tangents, and bitangents."""
    nverts = len(pos)
    v0 = pos[tris[:, 0]]
    v1 = pos[tris[:, 1]]
    v2 = pos[tris[:, 2]]
    e1 = v1 - v0
    e2 = v2 - v0

    if normals is None:
        fn = np.cross(e1, e2)
        normals = np.zeros((nverts, 3), dtype=np.float64)
        np.add.at(normals, tris[:, 0], fn)
        np.add.at(normals, tris[:, 1], fn)
        np.add.at(normals, tris[:, 2], fn)
        lens = np.linalg.norm(normals, axis=1, keepdims=True)
        normals = np.where(lens > 1e-8, normals / np.maximum(lens, 1e-8), np.array([0.0, 1.0, 0.0]))

    uv0 = uvs[tris[:, 0]]
    uv1 = uvs[tris[:, 1]]
    uv2 = uvs[tris[:, 2]]
    duv1 = uv1 - uv0
    duv2 = uv2 - uv0
    det = duv1[:, 0] * duv2[:, 1] - duv2[:, 0] * duv1[:, 1]
    inv_det = np.where(np.abs(det) > 1e-8, 1.0 / np.where(np.abs(det) > 1e-8, det, 1.0), 0.0)[:, None]
    ft = (e1 * duv2[:, 1:2] - e2 * duv1[:, 1:2]) * inv_det
    fb = (e2 * duv1[:, 0:1] - e1 * duv2[:, 0:1]) * inv_det

    T = np.zeros((nverts, 3), dtype=np.float64)
    B = np.zeros((nverts, 3), dtype=np.float64)
    np.add.at(T, tris[:, 0], ft); np.add.at(T, tris[:, 1], ft); np.add.at(T, tris[:, 2], ft)
    np.add.at(B, tris[:, 0], fb); np.add.at(B, tris[:, 1], fb); np.add.at(B, tris[:, 2], fb)

    # Orthonormalize T against N
    T = T - normals * np.sum(normals * T, axis=1, keepdims=True)
    tl = np.linalg.norm(T, axis=1, keepdims=True)
    # Fallback tangent when UV degenerate
    fallback = np.where(np.abs(normals[:, 1:2]) < 0.9, np.array([0.0, 1.0, 0.0]), np.array([1.0, 0.0, 0.0]))
    fb_t = np.cross(fallback, normals)
    fb_tl = np.linalg.norm(fb_t, axis=1, keepdims=True)
    fb_t = fb_t / np.maximum(fb_tl, 1e-8)
    T = np.where(tl > 1e-6, T / np.maximum(tl, 1e-6), fb_t)

    # Compute B orthogonal to N and T
    B_ortho = np.cross(normals, T)
    sign = np.where(np.sum(B_ortho * B, axis=1, keepdims=True) < 0.0, -1.0, 1.0)
    B = B_ortho * sign
    bl = np.linalg.norm(B, axis=1, keepdims=True)
    B = B / np.maximum(bl, 1e-8)
    return normals.astype(np.float32), T.astype(np.float32), B.astype(np.float32)

def pack_gxt2_vertices(pos: np.ndarray, uvs: np.ndarray, nrm: np.ndarray, tan: np.ndarray, binrm: np.ndarray, blend_idx: int = 0) -> bytes:
    """Pack vertices into 32-byte GXT2 interleaved format (verified against pz6_wheel1 & pz6h1)."""
    n = len(pos)
    dt = np.dtype([
        ('pos', '<3f4'),
        ('uv', '<2i2'),
        ('col', '4u1'),
        ('nrm', '4u1'),
        ('tan', '4u1'),
        ('bin', '4u1'),
    ])
    assert dt.itemsize == 32
    buf = np.zeros(n, dtype=dt)
    buf['pos'] = pos.astype(np.float32)
    # SHORT2N: clamp/wrap UV to [0, 1] -> [0, 32767]
    uv_c = np.clip(uvs, -1.0, 1.0)
    buf['uv'] = np.round(uv_c * 32767.0).astype(np.int16)
    buf['col'] = 0
    buf['col'][:, 0] = blend_idx & 0xff

    def enc_vec(v):
        out = np.zeros((n, 4), dtype=np.uint8)
        out[:, :3] = np.clip(np.round(v * 127.0 + 128.0), 0, 255).astype(np.uint8)
        out[:, 3] = 0
        return out

    buf['nrm'] = enc_vec(nrm)
    buf['tan'] = enc_vec(tan)
    buf['bin'] = enc_vec(binrm)
    return buf.tobytes()

def pack_pntl_vertices(pos: np.ndarray, nrm: np.ndarray, uvs: np.ndarray) -> bytes:
    """Pack vertices into PNTl SoA format: pos[N] float4, nrm[N] float4, uv[N] float4."""
    n = len(pos)
    p4 = np.zeros((n, 4), dtype=np.float32); p4[:, :3] = pos
    n4 = np.zeros((n, 4), dtype=np.float32); n4[:, :3] = nrm
    u4 = np.zeros((n, 4), dtype=np.float32); u4[:, :2] = uvs
    return p4.tobytes() + n4.tobytes() + u4.tobytes()

def make_d3d_decl_gxt2() -> bytes:
    elems = [
        (0, 0,  2, 0, 0, 0),  # FLOAT3 POSITION
        (0, 12, 9, 0, 5, 0),  # SHORT2N TEXCOORD0
        (0, 16, 4, 0, 2, 0),  # D3DCOLOR BLENDINDICES
        (0, 20, 8, 0, 3, 0),  # UBYTE4N NORMAL
        (0, 24, 8, 0, 6, 0),  # UBYTE4N TANGENT
        (0, 28, 8, 0, 7, 0),  # UBYTE4N BINORMAL
        (0xff, 0, 17, 0, 0, 0),  # D3DDECL_END
    ]
    return b''.join(struct.pack('<HHBBBB', *e) for e in elems)

def make_d3d_decl_pntl() -> bytes:
    elems = [
        (0, 0,  3, 0, 0, 0),  # FLOAT4 POSITION
        (0, 16, 3, 0, 3, 0),  # FLOAT4 NORMAL
        (0, 32, 3, 0, 5, 0),  # FLOAT4 TEXCOORD0
        (0xff, 0, 17, 0, 0, 0),
    ]
    return b''.join(struct.pack('<HHBBBB', *e) for e in elems)

def build_azg2(chunks_spec: list, materials: list, has_pntl: bool = True) -> bytes:
    """Compile an AZG2 (.go2) binary mesh.

    chunks_spec: list of dicts in BFS/tree order (children of same parent MUST be contiguous!):
      {
        'name': str,
        'parent': int (-1 for s_root),
        'matrix': None or 4x4 float array (row-major, translation in row 3: m[12..14]),
        'lods': list of None or {'pos': (V,3), 'uv': (V,2), 'tris': (T,3), 'nrm': optional (V,3)}
                Length is 4 if has_pntl (L0=PNTl, L1..L3=GXT2), or 3 if not has_pntl (L0..L2=GXT2).
      }
    materials: list of (diffuse_name: str, normal_name: str)
    """
    ch_cnt = len(chunks_spec)
    num_geo = 4 if has_pntl else 3
    num_vis_lods = 3

    # Verify/compute parent -> (first_child, num_children)
    first_child = [0] * ch_cnt
    num_children = [0] * ch_cnt
    for i, ch in enumerate(chunks_spec):
        p = ch['parent']
        if p >= 0:
            if num_children[p] == 0:
                first_child[p] = i
            else:
                assert i == first_child[p] + num_children[p], (
                    f"Children of parent {p} ({chunks_spec[p]['name']}) must be contiguous! Got {i}"
                )
            num_children[p] += 1

    # Collect matrices (only chunks with non-None matrix get an index).
    # Verified against vanilla pz6h1.go2 & pz5dl.go2:
    #   bit 31 (0x80000000 | idx) = translation-only (upper-left 3x3 is identity)
    #   bit 31 clear (idx)        = full 3x3 rotation + translation matrix
    matrices = []
    mtx_tags = []
    world_mats = []
    for ci, ch in enumerate(chunks_spec):
        m = ch.get('matrix')
        if m is None:
            mtx_tags.append(-1)
            lm = np.eye(4, dtype=np.float32)
        else:
            idx = len(matrices)
            m4 = np.asarray(m, dtype=np.float32).reshape(4, 4)
            matrices.append(m4.reshape(16))
            is_trans_only = bool(np.allclose(m4[:3, :3], np.eye(3, dtype=np.float32), atol=1e-5))
            mtx_tags.append((0x80000000 | idx) if is_trans_only else idx)
            lm = m4
        p = ch['parent']
        wm = (lm @ world_mats[p]) if p >= 0 else lm
        world_mats.append(wm)
    mtx_cnt = len(matrices)

    # Assemble per-geo-level concatenated vertex & index buffers and record per-chunk slices
    geo_ib = [bytearray() for _ in range(num_geo)]
    geo_vb_pos = [[] for _ in range(num_geo)]
    geo_vb_nrm = [[] for _ in range(num_geo)]
    geo_vb_uv  = [[] for _ in range(num_geo)]
    geo_vb_gxt = [bytearray() for _ in range(num_geo)]
    geo_vcnt = [0] * num_geo
    geo_icnt = [0] * num_geo
    geo_all_pos = [[] for _ in range(num_geo)]

    chunk_lod_descs = [[None] * 4 for _ in range(ch_cnt)]
    itab_lists = [[] for _ in range(num_vis_lods)]

    for ci, ch in enumerate(chunks_spec):
        lods = ch.get('lods') or []
        for g in range(min(len(lods), num_geo)):
            ld = lods[g]
            if ld is None or len(ld['tris']) == 0:
                continue
            pos = np.asarray(ld['pos'], dtype=np.float32)
            uv  = np.asarray(ld['uv'], dtype=np.float32)
            tris = np.asarray(ld['tris'], dtype=np.int32)
            nrm = ld.get('nrm')
            if nrm is not None:
                nrm = np.asarray(nrm, dtype=np.float32)

            vc = len(pos)
            ic = len(tris) * 3
            vo = geo_vcnt[g]
            io = geo_icnt[g]
            is_pntl = (has_pntl and g == 0)

            if is_pntl:
                if nrm is None:
                    nrm, _, _ = compute_tangents_and_normals(pos, uv, tris, None)
                geo_ib[g] += (tris.ravel().astype(np.uint32) + vo).tobytes()
                geo_vb_pos[g].append(pos)
                geo_vb_nrm[g].append(nrm)
                geo_vb_uv[g].append(uv)
            else:
                assert vo + vc <= 65535, f"GXT2 LOD {g} exceeded 65535 vertices ({vo + vc})!"
                nrm, tan, binrm = compute_tangents_and_normals(pos, uv, tris, nrm)
                vis_idx = (g - 1) if has_pntl else g
                itab_slot = len(itab_lists[vis_idx])
                itab_lists[vis_idx].append(ci)
                geo_ib[g] += (tris.ravel().astype(np.uint32) + vo).astype(np.uint16).tobytes()
                geo_vb_gxt[g] += pack_gxt2_vertices(pos, uv, nrm, tan, binrm, blend_idx=itab_slot)

            geo_vcnt[g] += vc
            geo_icnt[g] += ic
            # Transform chunk vertices into world/root space for accurate [GEOMETRY] global bounding box!
            # (Encyclopedia ground lift, camera framing, and frustum culling all rely on world-space geo bounds.)
            wm = world_mats[ci]
            wpos = pos @ wm[:3, :3] + wm[3, :3]
            geo_all_pos[g].append(wpos)

            mn = pos.min(axis=0)
            mx = pos.max(axis=0)
            ctr = (mn + mx) * 0.5
            hlf = (mx - mn) * 0.5
            chunk_lod_descs[ci][g] = (vc, ic, vo, io, g, -1, ctr, hlf)

    # Finalize vertex buffers
    geo_vb = []
    for g in range(num_geo):
        if has_pntl and g == 0:
            if geo_vcnt[g] > 0:
                p_all = np.concatenate(geo_vb_pos[g], axis=0)
                n_all = np.concatenate(geo_vb_nrm[g], axis=0)
                u_all = np.concatenate(geo_vb_uv[g], axis=0)
                geo_vb.append(pack_pntl_vertices(p_all, n_all, u_all))
            else:
                geo_vb.append(b'')
        else:
            geo_vb.append(bytes(geo_vb_gxt[g]))

    # Compute exact section offsets (every section preceded by 16-byte ASCII marker!)
    def marker(tag: str) -> bytes:
        return tag.encode('ascii').ljust(16, b'\0')

    ch_off = 0x90  # [CHUNKS] at 0x80
    mat_marker_off = ch_off + ch_cnt * 320
    mat_off = mat_marker_off + 16
    mtx_marker_off = mat_off + len(materials) * 96
    mtx_off = mtx_marker_off + 16 if mtx_cnt > 0 else 0
    after_mtx = (mtx_off + mtx_cnt * 64) if mtx_cnt > 0 else mtx_marker_off

    hash_cap = next_pow2(max(ch_cnt, 1), min_cap=8)
    hash_marker_off = align(after_mtx, 16)
    hash_off = hash_marker_off + 16

    itab_marker_off = align(hash_off + hash_cap * 8, 16)
    itab_off = itab_marker_off + 16
    # ITABS: 4 x 32-byte headers (3 visual LODs + 1 zero terminator) = 128 bytes, followed by uint32 chunk lists
    itab_lists_start = itab_off + 128
    itab_list_offs = []
    cur = itab_lists_start
    for lst in itab_lists:
        itab_list_offs.append(cur)
        cur += len(lst) * 4

    geo_marker_off = align(cur, 16)
    geo_off = geo_marker_off + 16
    geo_end = geo_off + num_geo * 192

    # Geometry data blocks aligned to 0x10000 (64KB) just like vanilla AZG2!
    cur_data = max(0x10000, align(geo_end, 0x10000))
    geo_data_offs = []
    for g in range(num_geo):
        ib_off = cur_data
        vb_off = align(ib_off + len(geo_ib[g]), 16)
        geo_data_offs.append((ib_off, vb_off))
        cur_data = align(vb_off + len(geo_vb[g]), 0x10000)
    total_sz = cur_data

    # Assemble file!
    out = bytearray(total_sz)
    # Header (0x80)
    out[0:4] = b'AZG2'
    struct.pack_into('<I', out, 4, total_sz)
    struct.pack_into('<II', out, 0x08, ch_off, ch_cnt)
    struct.pack_into('<II', out, 0x10, mat_off, len(materials))
    struct.pack_into('<II', out, 0x18, mtx_off, mtx_cnt)
    struct.pack_into('<II', out, 0x28, geo_off, num_geo)
    struct.pack_into('<II', out, 0x30, itab_off, num_vis_lods)
    struct.pack_into('<II', out, 0x40, hash_off, hash_cap)

    # [CHUNKS]
    out[0x80:0x90] = marker('[CHUNKS]')
    for ci, ch in enumerate(chunks_spec):
        co = ch_off + ci * 320
        out[co:co+32] = ch['name'].encode('ascii')[:31].ljust(32, b'\0')
        # nlods: count non-None LODs (0 for empty helper, 1 for L0-only, 3 or 4 for full mesh)
        nlods = sum(1 for d in chunk_lod_descs[ci] if d is not None)
        struct.pack_into('<5i', out, co + 0x20,
            mtx_tags[ci] if mtx_tags[ci] < 0x80000000 else mtx_tags[ci] - 0x100000000,
            nlods, ch['parent'], first_child[ci], num_children[ci])
        slot = 0
        for g in range(4):
            desc = chunk_lod_descs[ci][g]
            if desc is not None:
                vc, ic, vo, io, gidx, gflg, ctr, hlf = desc
                lo = co + 0x40 + slot * 64
                struct.pack_into('<8i', out, lo, vc, ic, vo, io, gidx, gflg, 0, 0)
                struct.pack_into('<8f', out, lo + 32,
                    float(ctr[0]), float(ctr[1]), float(ctr[2]), 0.0,
                    float(hlf[0]), float(hlf[1]), float(hlf[2]), 0.0)
                slot += 1

    # [MATERIALS]
    out[mat_marker_off:mat_off] = marker('[MATERIALS]')
    for mi, (dift, norsp) in enumerate(materials):
        mo = mat_off + mi * 96
        out[mo:mo+32] = dift.encode('ascii')[:31].ljust(32, b'\0')
        out[mo+32:mo+64] = norsp.encode('ascii')[:31].ljust(32, b'\0')
        struct.pack_into('<8f', out, mo + 64, 1.0, 1.0, 1.0, 1.0, 100.0, 128.0, 100.0, 0.0)

    # [MATRICES]
    if mtx_cnt > 0:
        out[mtx_marker_off:mtx_off] = marker('[MATRICES]')
        for mi, mat in enumerate(matrices):
            mo = mtx_off + mi * 64
            out[mo:mo+64] = mat.tobytes()

    # [CHUNKS_HASH]
    out[hash_marker_off:hash_off] = marker('[CHUNKS_HASH]')
    kh = [(ci, grav_hash_str(ch['name'], hash_cap)) for ci, ch in enumerate(chunks_spec)]
    ht = build_hash_table(kh, hash_cap)
    out[hash_off:hash_off + len(ht)] = ht

    # [ITABS]
    out[itab_marker_off:itab_off] = marker('[ITABS]')
    vis_mat_idx = 1 if (has_pntl and len(materials) > 1) else 0
    for vi in range(num_vis_lods):
        io = itab_off + vi * 32
        struct.pack_into('<4I', out, io, itab_list_offs[vi], len(itab_lists[vi]), 0x40, vis_mat_idx)
        lo = itab_list_offs[vi]
        for k, ci in enumerate(itab_lists[vi]):
            struct.pack_into('<I', out, lo + k * 4, ci)

    # [GEOMETRY]
    out[geo_marker_off:geo_off] = marker('[GEOMETRY]')
    for g in range(num_geo):
        go = geo_off + g * 192
        is_pntl = (has_pntl and g == 0)
        fourcc = b'PNTl' if is_pntl else b'GXT2'
        u1 = 5 if is_pntl else 4
        mat_idx = 0 if is_pntl else vis_mat_idx
        lod_id = 0xffffffff if is_pntl else ((g - 1) if has_pntl else g)
        ib_off, vb_off = geo_data_offs[g]
        out[go:go+4] = fourcc
        struct.pack_into('<7I', out, go + 4, u1, mat_idx, ib_off, vb_off, geo_icnt[g], geo_vcnt[g], lod_id)
        if geo_all_pos[g]:
            ap = np.concatenate(geo_all_pos[g], axis=0)
            mn, mx = ap.min(axis=0), ap.max(axis=0)
            ctr = (mn + mx) * 0.5
            hlf = (mx - mn) * 0.5
        else:
            ctr = np.zeros(3); hlf = np.zeros(3)
        struct.pack_into('<8f', out, go + 32,
            float(ctr[0]), float(ctr[1]), float(ctr[2]), 1.0,
            float(hlf[0]), float(hlf[1]), float(hlf[2]), 0.0)
        decl = make_d3d_decl_pntl() if is_pntl else make_d3d_decl_gxt2()
        out[go + 64 : go + 64 + len(decl)] = decl

        # Copy IB and VB
        out[ib_off : ib_off + len(geo_ib[g])] = geo_ib[g]
        out[vb_off : vb_off + len(geo_vb[g])] = geo_vb[g]

    return bytes(out)
