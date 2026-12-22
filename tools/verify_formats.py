"""Verify AZP3 hash, AZG2 chunk hash, AZG2 vertex/index/itab encoding on pz6_wheel1 and pz6h1."""
import struct, os
from azp3 import crc_azp3_check, extract_entry

# 1. Verify AZP3 hash against ALL entries in programs.flatdata, tabs.flatdata, phys_maps.flatdata, gos_techn.flatdata!
def azp3_hash(name: str, typ: str, loc: str, cap: int) -> int:
    h = 0
    for s in (name.encode('cp1251'), typ.encode('cp1251'), loc.encode('cp1251')):
        a = 0x7e9f
        for ch in s:
            c = ch if ch < 128 else ch - 256
            h = ((a * h + c) & 0xffffffff) % cap
            a = ((a * 0x6a2f) & 0xffffffff) % (cap - 1)
    return h

def azp3_str_hash(name: str, cap: int) -> int:
    h = 0
    a = 0x7e9f
    for ch in name.encode('cp1251'):
        c = ch if ch < 128 else ch - 256
        h = ((a * h + c) & 0xffffffff) % cap
        a = ((a * 0x6a2f) & 0xffffffff) % (cap - 1)
    return h

for fp in ['root/programs.flatdata', 'data/common/shared/packed_data/tabs.flatdata', 'data/common/shared/packed_data/phys_maps.flatdata']:
    info = crc_azp3_check(fp)
    cap = info['cap']
    ht = info['ht']
    ok = 0
    for i in range(cap):
        a, b = ht[2*i], ht[2*i+1]
        if a != 0:
            e = info['entries'][b]
            expected = azp3_hash(e['name'], e['type'], e['loc'], cap)
            actual = a & 0x7fffffff
            assert expected == actual, f"Mismatch in {fp}: {e['name']} expected={expected} actual={actual}"
            ok += 1
    print(f"AZP3 hash 100% VERIFIED on {fp} ({ok} buckets)")

# Check what entry['hash'] is (is it sum of bytes / CRC of payload?)
prog = crc_azp3_check('root/programs.flatdata')
e0 = prog['entries'][0]
d0 = extract_entry('root/programs.flatdata', e0)
print(f"pack_default: sz={len(d0)} stored_hash={e0['hash']} sum(bytes)={sum(d0)}")

# 2. Verify AZG2 chunk hash on pz6_wheel1 and pz6h1!
gos = crc_azp3_check('data/common/shared/packed_data/gos_techn.flatdata')
def get_mesh(mname):
    for e in gos['entries']:
        if e['name'] == mname:
            return extract_entry('data/common/shared/packed_data/gos_techn.flatdata', e)

for mname in ('pz6_wheel1', 'pz6h1'):
    m = get_mesh(mname)
    u = struct.unpack_from('<20I', m, 0)
    ch_off, ch_cnt = u[2], u[3]
    hash_off, hash_cnt = u[16], u[17]
    chunks = []
    for i in range(ch_cnt):
        nm = m[ch_off + i*320 : ch_off + i*320 + 32].split(b'\0',1)[0].decode('ascii','ignore')
        chunks.append(nm)
    ok = 0
    mism = 0
    for i in range(hash_cnt):
        a, b = struct.unpack_from('<2i', m, hash_off + i*8)
        if a != 0:
            expected = azp3_str_hash(chunks[b], hash_cnt)
            actual = a & 0x7fffffff
            if expected == actual:
                ok += 1
            else:
                if mism < 3:
                    print(f"  AZG2 hash diff on {mname} chunk {chunks[b]!r}: expected={expected} actual={actual}")
                mism += 1
    print(f"AZG2 hash on {mname} (cap={hash_cnt}): ok={ok} mism={mism}")

# 3. Decode actual vertices of pz6_wheel1 LOD0 (GXT2) and pz6h1 LOD0 (PNTl)
w = get_mesh('pz6_wheel1')
u = struct.unpack_from('<20I', w, 0)
geo_off = u[10]
# LOD0: offA=0x10000 (indices), offB=0x10200 (verts), cntA=252, cntB=220
offA, offB, cntA, cntB = struct.unpack_from('<4I', w, geo_off + 12)
print(f"\n=== pz6_wheel1 LOD0 GXT2 vertices (first 8 of {cntB}) ===")
for i in range(8):
    vo = offB + i * 32
    x, y, z = struct.unpack_from('<3f', w, vo)
    u16, v16 = struct.unpack_from('<2h', w, vo + 12)
    c0, c1, c2, c3 = struct.unpack_from('<4B', w, vo + 16)
    nx, ny, nz, nw = struct.unpack_from('<4B', w, vo + 20)
    tx, ty, tz, tw = struct.unpack_from('<4B', w, vo + 24)
    bx, by, bz, bw = struct.unpack_from('<4B', w, vo + 28)
    print(f"  v[{i}]: pos=({x:6.3f},{y:6.3f},{z:6.3f}) uv_s16=({u16/32767:.3f},{v16/32767:.3f}) col=({c0},{c1},{c2},{c3}) N=({(nx-128)/127:.2f},{(ny-128)/127:.2f},{(nz-128)/127:.2f},{nw}) T=({(tx-128)/127:.2f},{(ty-128)/127:.2f},{(tz-128)/127:.2f},{tw})")

# Also check pz6h1 LOD0 PNTl vertices
t = get_mesh('pz6h1')
u = struct.unpack_from('<20I', t, 0)
geo_off = u[10]
offA, offB, cntA, cntB = struct.unpack_from('<4I', t, geo_off + 12)
print(f"\n=== pz6h1 LOD0 PNTl vertices (first 6 of {cntB}) ===")
for i in range(6):
    vo = offB + i * 48
    p = struct.unpack_from('<4f', t, vo)
    n = struct.unpack_from('<4f', t, vo + 16)
    uv = struct.unpack_from('<4f', t, vo + 32)
    print(f"  v[{i}]: pos={[round(x,3) for x in p]} N={[round(x,3) for x in n]} uv={[round(x,3) for x in uv]}")
print("  first 12 PNTl uint32 indices:", struct.unpack_from('<12I', t, offA))
