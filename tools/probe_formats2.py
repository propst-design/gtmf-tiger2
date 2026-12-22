import struct, re, os

# 1. Inspect AZCF structure completely using paths.cfgpack, desc.addpack, and tabs.flatdata/materials
def dump_azcf_header(data, label):
    print(f"=== AZCF: {label} ({len(data)} bytes) ===")
    magic, nblocks, blk_off, unk1, data_sz = struct.unpack_from('<4sIIII', data, 0)
    name = data[32:64].split(b'\0',1)[0].decode('ascii','ignore')
    print(f"  magic={magic} nblocks={nblocks} blk_off={hex(blk_off)} unk1={hex(unk1)} data_sz={hex(data_sz)} name={name!r}")
    # Each block header seems to be 0x80 (128) bytes starting at blk_off (0x40)!
    # Let's check! In paths.cfgpack: nblocks=2, blk_off=0x40 -> 0x40 + 2*0x80 = 0x140!! And data started at 0x140!
    # In desc.addpack: nblocks=4, blk_off=0x40 -> 0x40 + 4*0x80 = 0x240!! And offset in blk 0 was 0x240!
    for i in range(min(nblocks, 15)):
        bo = blk_off + i * 0x80
        b = data[bo:bo+0x80]
        bname = b[:32].split(b'\0',1)[0].decode('ascii','ignore')
        u = struct.unpack_from('<16I', b, 32)
        # Wait: let's print non-zero fields in b[32:128]
        # In paths.cfgpack blk[0] @ 0x40:
        #   0x6c = 0x184, 0x70 = 0x140, 0x74 = 0x180, 0x78 = 0x1
        # In paths.cfgpack blk[1] @ 0xc0:
        #   name = 'i_objman:objman'
        #   0xe0 = 2, 0xe4 = 2, 0xe8 = 1, 0xec = 0x185, 0xf0 = 0x140, 0xf4 = 0x180, 0xf8 = 0
        # Wait! At +0x20 (32):
        #   u[0..15] = b[32:96] (0x60..0x9f for blk0, 0xe0..0x11f for blk1)
        # Wait: 0x40 + 0x20 = 0x60!
        # Let's print u[0..8] cleanly:
        print(f"  blk[{i}] name={bname!r} u0..8={[hex(x) for x in u[:9]]} u9..15={[hex(x) for x in u[9:16]]}")
        # Check the string at offset u[3] (0x184/0x185 in paths.cfgpack)
        fmt_off = u[3]
        if 0 < fmt_off < len(data):
            end = data.find(b'\0', fmt_off)
            fmt_str = data[fmt_off:end].decode('ascii','ignore')
            print(f"    fmt@{hex(fmt_off)}={fmt_str!r} rec_off={hex(u[4])} extra_off={hex(u[5])}")

dump_azcf_header(open('data/common/shared/config/paths.cfgpack', 'rb').read(), 'common/paths.cfgpack')
dump_azcf_header(open('data/addons/op_victory/desc.addpack', 'rb').read(), 'op_victory/desc.addpack')
dump_azcf_header(open('data/paths.cfgpack', 'rb').read(), 'data/paths.cfgpack')

# Extract materials & common_res_mod headers from tabs.flatdata
with open('data/common/shared/packed_data/tabs.flatdata', 'rb') as f:
    toc = f.read(0x2140)
    for cname in [b'materials', b'common_res_mod', b'common_res', b'ammo']:
        i = toc.find(cname + b'\0')
        flags, crc, off, sz, unk = struct.unpack_from('<IIQQQ', toc, i-32)
        f.seek(off)
        cd = f.read(sz)
        dump_azcf_header(cd, f'tabs/{cname.decode()}')

# 2. Inspect pz6_wheel1 exact vertex & index buffers and pz6h1 LOD headers
print("\n=== AZG2 LOD DETAILS (pz6h1 & pz6_wheel1) ===")
with open('data/common/shared/packed_data/gos_techn.flatdata', 'rb') as f:
    toc = f.read(0xca40)
    for mname in [b'pz6_wheel1', b'pz6h1', b'pz5de']:
        i = toc.find(mname + b'\0')
        flags, crc, off, sz, unk = struct.unpack_from('<IIQQQ', toc, i-32)
        f.seek(off)
        m = f.read(sz)
        u = struct.unpack_from('<20I', m, 0)
        geo_off, geo_cnt = u[10], u[11]
        print(f"Mesh {mname.decode()} (sz={hex(sz)}, geo_cnt={geo_cnt}, ch_cnt={u[3]}, mat_cnt={u[5]}, mtx_cnt={u[7]}, itab_cnt={u[13]}):")
        for g in range(geo_cnt):
            o = geo_off + g*192
            fourcc = m[o:o+4]
            vals = struct.unpack_from('<8I', m, o)
            # Parse D3DVERTEXELEMENT9 starting at o+64
            elems = []
            eo = o + 64
            while True:
                st, voff, vtype, vmeth, vuse, vuidx = struct.unpack_from('<HHBBBB', m, eo)
                if st == 0xff: break
                elems.append((st, voff, vtype, vmeth, vuse, vuidx))
                eo += 8
            # vals[3]=idx_off, vals[4]=vtx_off, vals[5]=idx_or_tri_cnt?, vals[6]=vtx_cnt?, vals[7]=lod
            print(f"  LOD {g}: {fourcc} u1={vals[1]} u2={vals[2]} offA={hex(vals[3])} offB={hex(vals[4])} cntA={vals[5]} cntB={vals[6]} lod={vals[7]:#x}")
            print(f"    elems: {elems}")
            if vals[4] > vals[3] and vals[5] > 0:
                print(f"    (offB-offA)={vals[4]-vals[3]} bytes, /cntA={(vals[4]-vals[3])/vals[5]:.2f}")

# 3. Search adv_physic.codelib for ART8 and vehicle cfgpack loading strings!
print("\n=== ENGINE STRINGS FOR ART8 & VEHICLE CFGPACK ===")
for lib in ['bin/rel/x64/basic_physic.codelib', 'bin/rel/x64/adv_physic.codelib', 'bin/rel/x64/basic_render.codelib', 'bin/rel/x64/base_encycl.codelib']:
    b = open(lib, 'rb').read()
    for pat in [b'ART8', b'ATF1', b'GO2_AU', b'GXT2', b'PNTl', b'techn_list', b'vehicles', b'div_units', b'qb_', b'pz6h1']:
        idx = b.find(pat)
        if idx != -1:
            chunk = b[max(0,idx-100):min(len(b),idx+180)]
            ss = [m.decode('ascii','ignore') for m in re.findall(rb'[\x20-\x7e]{4,}', chunk)]
            print(f"  {os.path.basename(lib)} [{pat.decode()}@{hex(idx)}]: {ss[:12]}")
