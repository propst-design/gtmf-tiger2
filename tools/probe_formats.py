import struct, os, re

def probe_atf1():
    print("=== PROBE ATF1 ===")
    with open('data/common/shared/packed_data/tex_techn.flatdata', 'rb') as f:
        f.seek(0x21e8f000)
        d = f.read(0x2100)
    # Find first nonzero after mip table (0x88 + 13*8 = 0xf0)
    nz = next(i for i in range(0xf0, len(d)) if d[i] != 0)
    print(f"DXT1: total_sz=0x557568, last_mip_off=0x155568, last_mip_sz=4096*2048//2=0x400000 -> data_end=0x555568 -> header_sz={hex(0x557568-0x555568)}, first_nz_after_table={hex(nz)}")

    with open('data/common/shared/packed_data/phys_maps.flatdata', 'rb') as f:
        f.seek(0x256000)
        a = f.read(0x6000)
    nz_a = next(i for i in range(0x90, len(a)) if a[i] != 0)
    print(f"ART8 arm_pz6h1_dift: total_sz={hex(len(a))}, first_nz_after_table={hex(nz_a)}")
    print("  bytes @0x2000..0x2040:", a[0x2000:0x2040].hex())
    print("  bytes @first_nz..+64:", a[nz_a:nz_a+64].hex())
    # Check arm_pz5d_dift too!
    with open('data/common/shared/packed_data/phys_maps.flatdata', 'rb') as f:
        toc = f.read(0x5040)
        idx = toc.find(b'arm_pz5d_dift\0')
        flags, crc, off, sz, unk = struct.unpack_from('<IIQQQ', toc, idx-32)
        f.seek(off)
        a5 = f.read(sz)
    nz5 = next(i for i in range(0x90, len(a5)) if a5[i] != 0)
    print(f"ART8 arm_pz5d_dift: total_sz={hex(len(a5))}, first_nz_after_table={hex(nz5)}, tail_nz={hex(max(i for i,b in enumerate(a5) if b!=0))}")
    print("  a5 header @0x80..0xb0:", a5[0x80:0xb0].hex())
    print("  a5 @0x2000..0x2040:", a5[0x2000:0x2040].hex())

def probe_azg2():
    print("\n=== PROBE AZG2 (pz6_wheel1 & pz6h1) ===")
    with open('data/common/shared/packed_data/gos_techn.flatdata', 'rb') as f:
        toc = f.read(0xca40)
        idx = toc.find(b'pz6_wheel1\0')
        flags, crc, off, sz, unk = struct.unpack_from('<IIQQQ', toc, idx-32)
        f.seek(off)
        w = f.read(sz)

    u = struct.unpack_from('<20I', w, 0)
    ch_off, ch_cnt = u[2], u[3]
    mat_off, mat_cnt = u[4], u[5]
    mtx_off, mtx_cnt = u[6], u[7]
    geo_off, geo_cnt = u[10], u[11]
    itab_off, itab_cnt = u[12], u[13]
    hash_off, hash_cnt = u[16], u[17]
    print(f"pz6_wheel1: sz={hex(sz)} chunks@{hex(ch_off)}({ch_cnt}) mats@{hex(mat_off)}({mat_cnt}) mtx@{hex(mtx_off)}({mtx_cnt}) hash@{hex(hash_off)}({hash_cnt}) itabs@{hex(itab_off)}({itab_cnt}) geo@{hex(geo_off)}({geo_cnt})")

    for i in range(ch_cnt):
        c = w[ch_off + i*320 : ch_off + (i+1)*320]
        name = c[:32].split(b'\0',1)[0].decode('ascii','ignore')
        print(f"  chunk[{i}] {name!r}:")
        # Dump 32..320 in 16-byte rows as both int32 and float
        for o in range(32, 320, 16):
            row = c[o:o+16]
            if any(row):
                iv = struct.unpack('<4i', row)
                fv = struct.unpack('<4f', row)
                print(f"    +{o:3d} (0x{o:02x}): i={iv} f={[round(x,3) for x in fv]}")

    print("\n--- Matrices ---")
    for i in range(min(mtx_cnt, 4)):
        m = struct.unpack_from('<16f', w, mtx_off + i*64)
        print(f"  mtx[{i}]: {[round(x,3) for x in m]}")

    print("\n--- Hash buckets (non-empty) ---")
    for i in range(hash_cnt):
        a, b = struct.unpack_from('<2i', w, hash_off + i*8)
        if a != -1 or b != 0:
            print(f"  bucket[{i}] (0x{i:x}): a={a} b={b}")

    print("\n--- ITABS ---")
    for i in range(itab_cnt):
        it = w[itab_off + i*240 : itab_off + (i+1)*240]
        nz_rows = [(o, struct.unpack_from('<4I', it, o)) for o in range(0, 240, 16) if any(it[o:o+16])]
        print(f"  itab[{i}]: {[(hex(o), [hex(x) for x in v]) for o,v in nz_rows[:6]]}")

    print("\n--- GEOMETRY LODs ---")
    for g in range(geo_cnt):
        o = geo_off + g*128
        fourcc = w[o:o+4]
        vals = struct.unpack_from('<8I', w, o)
        flts = struct.unpack_from('<8f', w, o+32)
        u16 = struct.unpack_from('<16I', w, o+64)
        print(f"  LOD {g} @{hex(o)}: fourcc={fourcc} u0..7={[hex(x) for x in vals]}")
        print(f"    flts={[round(x,4) for x in flts]}")
        print(f"    u16..31={[hex(x) for x in u16]}")

    # Check actual vertex/index buffer data at LOD 0 offset!
    # Look at vals[3], vals[4], vals[5], vals[6]: earlier on pz6h1: 0x20000, 0x2e270, 0x389a, 0x2e85
    # Wait: 0x2e270 - 0x20000 = 0xe270? No, 0x389a = 14490 verts, 0x2e85 = 11909 tris -> 11909*3*2 = 71454 bytes = 0x1171e!
    # Let's print the first 64 bytes at vals[3] and vals[4] of pz6_wheel1 LOD 0!
    v_off = struct.unpack_from('<I', w, geo_off + 12)[0]
    i_off = struct.unpack_from('<I', w, geo_off + 16)[0]
    v_cnt = struct.unpack_from('<I', w, geo_off + 20)[0]
    t_cnt = struct.unpack_from('<I', w, geo_off + 24)[0]
    print(f"\n  LOD0 v_off={hex(v_off)} i_off={hex(i_off)} v_cnt={v_cnt} t_cnt={t_cnt}")
    if v_cnt > 0 and i_off > v_off:
        print(f"  bytes per vert = {(i_off - v_off) / v_cnt:.2f}")
    print("  first 64B @ v_off:", w[v_off:v_off+64].hex())
    print("  first 16 floats @ v_off:", [round(x,4) for x in struct.unpack_from('<16f', w, v_off)])
    print("  first 24 uint16 @ i_off:", struct.unpack_from('<24H', w, i_off))

probe_atf1()
probe_azg2()
