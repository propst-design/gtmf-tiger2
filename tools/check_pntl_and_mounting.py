"""Verify PNTl SoA layout, AZG2 ITABS, and check loc_eng + addon mounting behavior."""
import struct, os
from azp3 import crc_azp3_check, extract_entry

# 1. Verify PNTl SoA layout on pz6h1
gos = crc_azp3_check('data/common/shared/packed_data/gos_techn.flatdata')
t = next(extract_entry('data/common/shared/packed_data/gos_techn.flatdata', e) for e in gos['entries'] if e['name'] == 'pz6h1')
u = struct.unpack_from('<20I', t, 0)
geo_off = u[10]
offA, offB, cntA, cntB = struct.unpack_from('<4I', t, geo_off + 12)
print(f"pz6h1 PNTl: offA={hex(offA)} offB={hex(offB)} cntA={cntA} cntB={cntB}")
# Test SoA: pos @ offB, norm @ offB + cntB*16, uv @ offB + cntB*32
pos_off = offB
nrm_off = offB + cntB * 16
uv_off  = offB + cntB * 32
print("Checking SoA layout (pos[N], norm[N], uv[N]):")
for i in range(4):
    p = struct.unpack_from('<4f', t, pos_off + i*16)
    n = struct.unpack_from('<4f', t, nrm_off + i*16)
    uv = struct.unpack_from('<4f', t, uv_off + i*16)
    print(f"  v[{i}]: pos={[round(x,3) for x in p]}  N={[round(x,3) for x in n]}  UV={[round(x,3) for x in uv]}")

# Also check padding alignment between pos/norm/uv!
print("Check if nrm_off is aligned to 16:", hex(nrm_off), hex(uv_off), "end:", hex(offB + cntB*48))

# 2. Check ITABS on pz6h1 (itab_off = u[12], itab_cnt = u[13])
itab_off, itab_cnt = u[12], u[13]
print(f"\npz6h1 ITABS: off={hex(itab_off)} cnt={itab_cnt} geo_off={hex(geo_off)} stride={(geo_off - 16 - itab_off)/itab_cnt}")
# Wait! Earlier on pz6_wheel1: itabs@0x3e0(3), geo@0x480 -> 0x470 - 0x3e0 = 0x90 = 144 bytes!
# 144 / 3 = 48 bytes? Let's check pz6h1!
for i in range(itab_cnt):
    o = itab_off + i * 32
    vals = struct.unpack_from('<8I', t, o)
    print(f"  itab[{i}] @{hex(o)}: {[hex(x) for x in vals]}")
# Check what's right after itab_cnt*32 up to geo_off-16!
after_itabs = itab_off + itab_cnt * 32
print(f"  bytes from {hex(after_itabs)} to {hex(geo_off-16)} ({geo_off-16-after_itabs} B):")
print("   ", [hex(x) for x in struct.unpack_from(f'<{(geo_off-16-after_itabs)//4}I', t, after_itabs)[:24]])

# 3. Check data/common/loc_eng/packed_data!
print("\n=== data/common/loc_eng/packed_data ===")
for fn in os.listdir('data/common/loc_eng/packed_data'):
    fp = os.path.join('data/common/loc_eng/packed_data', fn)
    info = crc_azp3_check(fp)
    print(f"  {fn}: {info['cnt']} entries -> {[e['name'] for e in info['entries'][:15]]}")

# 4. Check what format textpack / text entries in loc_eng use!
fp0 = 'data/common/loc_eng/packed_data/' + os.listdir('data/common/loc_eng/packed_data')[0]
info0 = crc_azp3_check(fp0)
for e in info0['entries']:
    if 'unit' in e['name'] or 'weap' in e['name'] or 'ency' in e['name']:
        d = extract_entry(fp0, e)
        print(f"  {e['name']} ({e['type']}/{e['loc']}, {len(d)} B): magic={d[:16]!r}")
        idx = d.find(b'pz6')
        if idx != -1:
            print("    around pz6:", d[max(0,idx-40):idx+120])
