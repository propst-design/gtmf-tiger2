import struct, re, os

# 1. Decode AZCF completely! Let's write a general AZCF dumper and test it on paths.cfgpack, desc.addpack, and tabs/materials + tabs/common_res_mod!
def read_cstr(data, off):
    if off < 0 or off >= len(data): return f"<OOB:{hex(off)}>"
    end = data.find(b'\0', off)
    if end == -1: end = len(data)
    return data[off:end].decode('cp1251', errors='replace')

def inspect_azcf_records(data, label):
    magic, nblocks, blk_off, unk1, data_sz = struct.unpack_from('<4sIIII', data, 0)
    print(f"\n=== AZCF FULL: {label} (nblocks={nblocks}, blk_off={hex(blk_off)}, unk1={hex(unk1)}, data_sz={hex(data_sz)}) ===")
    for i in range(nblocks):
        bo = blk_off + i * 0x80
        b = data[bo:bo+0x80]
        bname = b[:32].split(b'\0',1)[0].decode('ascii','ignore')
        u = struct.unpack_from('<16I', b, 32)
        btype, ncols, nrows, fmt_off, rec_off, pool_off, nsub, sub_off, extra = u[:9]
        fmt = read_cstr(data, fmt_off)
        print(f"  [{i}] {bname!r} type={btype} cols={ncols} rows={nrows} fmt={fmt!r} rec={hex(rec_off)} pool={hex(pool_off)} nsub={nsub} sub={hex(sub_off)} extra={hex(extra)}")
        if i == 1 and label in ('common/paths.cfgpack', 'op_victory/desc.addpack', 'tabs/materials'):
            # Dump first 40 bytes at rec_off and pool_off
            print(f"      rec@{hex(rec_off)}:", data[rec_off:rec_off+64].hex())
            print(f"      pool@{hex(pool_off)}:", data[pool_off:pool_off+64].hex())
            print(f"      pool_str:", repr(data[pool_off:pool_off+80]))

inspect_azcf_records(open('data/common/shared/config/paths.cfgpack', 'rb').read(), 'common/paths.cfgpack')
inspect_azcf_records(open('data/addons/op_victory/desc.addpack', 'rb').read(), 'op_victory/desc.addpack')

# Extract tabs.flatdata entries helper
def read_flatdata_toc(path):
    with open(path, 'rb') as f:
        hdr = f.read(64)
        cnt, cap, _, toc_end = struct.unpack_from('<4I', hdr, 4)
        f.seek(0)
        toc = f.read(toc_end)
    entries = {}
    pos = 0
    while True:
        # entries are 128 bytes each! Let's find them by scanning 128-byte slots or 'loc_'
        i = toc.find(b'loc_', pos)
        if i == -1: break
        # Verify aligned to 0x20
        name = toc[i-64:i-32].split(b'\0',1)[0].decode('ascii','ignore')
        typ  = toc[i-32:i].split(b'\0',1)[0].decode('ascii','ignore')
        loc  = toc[i:i+32].split(b'\0',1)[0].decode('ascii','ignore')
        flags, crc, off, sz, unk = struct.unpack_from('<IIQQQ', toc, i-96)
        entries[(name, typ, loc)] = (flags, crc, off, sz, unk)
        pos = i + 4
    return entries

tabs_toc = read_flatdata_toc('data/common/shared/packed_data/tabs.flatdata')
with open('data/common/shared/packed_data/tabs.flatdata', 'rb') as f:
    for cname in ['materials', 'common_res', 'common_res_mod', 'ammo', 'sides', 'ostovs', 'ip_base']:
        flags, crc, off, sz, unk = tabs_toc[(cname, 'config', 'loc_def')]
        f.seek(off)
        cd = f.read(sz)
        inspect_azcf_records(cd, f'tabs/{cname}')
        # Search for pz6h1 or pz5d inside this cfgpack!
        hits = [m.start() for m in re.finditer(rb'pz6h1|pz6_h|pz5d|KWK36|KWK42', cd)]
        print(f"    -> pz6/pz5/KWK hits in tabs/{cname}: {len(hits)}")
        if hits:
            for h in hits[:5]:
                s = cd[max(0,h-20):min(len(cd),h+60)]
                print("       sample:", [x.decode('ascii','ignore') for x in re.findall(rb'[\x20-\x7e]{3,}', s)])

# Also check data/common/ma_op_moduler/shared/packed_data/data_loc.flatdata TOC!
mod_toc = read_flatdata_toc('data/common/ma_op_moduler/shared/packed_data/data_loc.flatdata')
print(f"\n=== ma_op_moduler/data_loc.flatdata ({len(mod_toc)} entries) ===")
for k, v in list(mod_toc.items())[:30]:
    print(f"  {k[0]:28s} {k[1]:12s} {k[2]:8s} sz={v[3]}")
