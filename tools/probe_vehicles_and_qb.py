import struct, re, os, glob

def read_flatdata_toc(path):
    with open(path, 'rb') as f:
        hdr = f.read(64)
        if hdr[:4] != b'AZP3': return {}
        cnt, cap, _, toc_end = struct.unpack_from('<4I', hdr, 4)
        f.seek(0)
        toc = f.read(toc_end)
    entries = {}
    pos = 0
    while True:
        i = toc.find(b'loc_', pos)
        if i == -1: break
        name = toc[i-64:i-32].split(b'\0',1)[0].decode('ascii','ignore')
        typ  = toc[i-32:i].split(b'\0',1)[0].decode('ascii','ignore')
        loc  = toc[i:i+32].split(b'\0',1)[0].decode('ascii','ignore')
        flags, crc, off, sz, unk = struct.unpack_from('<IIQQQ', toc, i-96)
        entries[(name, typ, loc)] = (flags, crc, off, sz, unk)
        pos = i + 4
    return entries

def read_cstr(data, off):
    if off < 0 or off >= len(data): return ""
    end = data.find(b'\0', off)
    return data[off:end].decode('cp1251', errors='replace')

def dump_azcf_blocks(data, label):
    magic, nblocks, blk_off, unk1, data_sz = struct.unpack_from('<4sIIII', data, 0)
    print(f"=== {label} (nblocks={nblocks}) ===")
    for i in range(nblocks):
        bo = blk_off + i * 0x80
        b = data[bo:bo+0x80]
        bname = b[:32].split(b'\0',1)[0].decode('ascii','ignore')
        btype, ncols, nrows, fmt_off, rec_off, pool_off, nsub, sub_off, extra = struct.unpack_from('<9I', b, 32)
        fmt = read_cstr(data, fmt_off)
        print(f"  [{i:2d}] {bname:24s} type={btype} cols={ncols:2d} rows={nrows:4d} nsub={nsub:2d} fmt={fmt}")

# 1. Dump all blocks of common_res_mod, sides, ammo, int_qbattle
tabs = read_flatdata_toc('data/common/shared/packed_data/tabs.flatdata')
with open('data/common/shared/packed_data/tabs.flatdata', 'rb') as f:
    for cname in ['common_res_mod', 'sides', 'ammo', 'int_qbattle', 'base_params', 'parts', 'sfx']:
        flags, crc, off, sz, unk = tabs[(cname, 'config', 'loc_def')]
        f.seek(off)
        dump_azcf_blocks(f.read(sz), f'tabs/{cname}')

# 2. List entries in tabs_oprum.flatdata and text_langs.flatdata
for fp in ['data/common/shared/packed_data/tabs_oprum.flatdata', 'data/common/shared/packed_data/text_langs.flatdata', 'data/mlc/shared/packed_data/data_loc.flatdata']:
    if os.path.exists(fp):
        toc = read_flatdata_toc(fp)
        print(f"\n=== {fp} ({len(toc)} entries) ===")
        for k, v in list(toc.items())[:40]:
            print(f"  {k[0]:30s} {k[1]:12s} {k[2]:8s} sz={v[3]}")

# 3. Search ALL flatdata files in data/common/shared/packed_data/tabs*.flatdata and text_langs.flatdata for 'pz6h1' or 'pz6_h'
print("\n=== Searching for pz6h1 / pz6_h / pz6e across tabs & text_langs ===")
for fp in ['data/common/shared/packed_data/tabs.flatdata', 'data/common/shared/packed_data/tabs_oprum.flatdata', 'data/common/shared/packed_data/text_langs.flatdata']:
    toc = read_flatdata_toc(fp)
    with open(fp, 'rb') as f:
        for (name, typ, loc), (flags, crc, off, sz, unk) in toc.items():
            f.seek(off)
            d = f.read(sz)
            c = len(re.findall(rb'pz6h1|pz6_h|pz6e|KWK36|KWK42', d))
            if c:
                print(f"  {os.path.basename(fp)} -> {name} ({typ}/{loc}): {c} matches")
