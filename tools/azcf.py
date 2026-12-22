"""AZCF (.cfgpack / .addpack) lossless reader & writer for GRAVITECH3 v6.02."""
import struct
from azp3 import grav_hash_str, build_hash_table, next_pow2

# Verified cell type codes (offset +16 of each 32-byte cell) from adv_physic.codelib:
#   0 = 'f' (float32)
#   1 = 'v' (vec4: 4 x float32)
#   2 = 's' (string: u32 strlen, u32 file_offset)
#   3 = 'i' (int32)
#   4 = 'u' (uint32)
#   5 = 'b' (bool: u32 0/1)
#   6 = 'a' (uvec4: 4 x uint32 inline!)

FMT_TO_CTYPE = {'f': 0, 'v': 1, 's': 2, 'i': 3, 'u': 4, 'b': 5, 'a': 6}

def read_cstr(data: bytes, off: int) -> str:
    if off <= 0 or off >= len(data):
        return ""
    end = data.find(b'\0', off)
    if end == -1:
        end = len(data)
    return data[off:end].decode('cp1251', errors='replace')

def decode_cell(data: bytes, off: int, fmt_ch: str):
    c = data[off:off+32]
    v0, v1, v2, v3, ctype = struct.unpack_from('<5I', c, 0)
    if fmt_ch == 's':
        return read_cstr(data, v1)
    elif fmt_ch == 'u':
        return v0
    elif fmt_ch == 'i':
        return struct.unpack('<i', c[0:4])[0]
    elif fmt_ch == 'b':
        return bool(v0)
    elif fmt_ch == 'f':
        return struct.unpack('<f', c[0:4])[0]
    elif fmt_ch == 'v':
        return list(struct.unpack('<4f', c[0:16]))
    elif fmt_ch == 'a':
        return [v0, v1, v2, v3]
    else:
        raise ValueError(f"Unknown AZCF fmt char {fmt_ch!r} (ctype={ctype})")

def parse_azcf(data: bytes) -> dict:
    magic, nblocks, blk_off, root_hcap, root_hoff = struct.unpack_from('<4sIIII', data, 0)
    assert magic == b'AZCF', f"Not AZCF: {magic!r}"
    doc_name = data[32:64].split(b'\0', 1)[0].decode('cp1251', errors='replace')
    blocks = []
    for i in range(nblocks):
        bo = blk_off + i * 0x80
        b = data[bo:bo+0x80]
        bname = b[:32].split(b'\0', 1)[0].decode('cp1251', errors='replace')
        btype, ncols, nrows, fmt_off, rec_off, pool_off, nsub, kv_hcap, kv_hoff, ch_hcap, ch_hoff = struct.unpack_from('<11I', b, 32)
        fmt = read_cstr(data, fmt_off) if fmt_off else ""
        children = list(struct.unpack_from(f'<{nsub}I', data, pool_off)) if nsub > 0 else []
        blk = {
            'idx': i, 'name': bname, 'type': btype,
            'ncols': ncols, 'nrows': nrows, 'fmt': fmt,
            'children': children,
        }
        if btype == 1 and nrows > 0:
            kv = []
            for r in range(nrows):
                ro = rec_off + r * 64
                key = data[ro+32:ro+64].split(b'\0', 1)[0].decode('cp1251', errors='replace')
                ch = fmt[r]
                kv.append((key, ch, decode_cell(data, ro, ch)))
            blk['kv'] = kv
        elif btype == 2 and nrows > 0:
            rows = []
            for r in range(nrows):
                row = []
                for col in range(ncols):
                    co = rec_off + (r * ncols + col) * 32
                    row.append(decode_cell(data, co, fmt[col]))
                rows.append(row)
            blk['rows'] = rows
        blocks.append(blk)
    return {'name': doc_name, 'blocks': blocks}

def align16(n: int) -> int:
    return (n + 15) & ~15

def write_azcf(doc: dict) -> bytes:
    """Serialize a parsed/constructed AZCF dict back into exact GRAVITECH3 binary format."""
    blocks = doc['blocks']
    nblocks = len(blocks)
    blk_off = 0x40

    # Layout plan:
    # 1. File header (0x40)
    # 2. Block headers (nblocks * 0x80)
    # 3. Record arrays for every block (aligned to 16)
    # 4. Hash tables (child-name hash tables for blocks with >= 2 children, KV-key hash tables for type=1 with >= 2 keys)
    # 5. Children uint32 lists (aligned to 16)
    # 6. String pool (format strings + cell strings)

    # First pass: assign record offsets and collect strings
    str_pool = bytearray()
    str_cache = {}
    def alloc_str(s: str) -> tuple:
        b = s.encode('cp1251', errors='replace')
        if b in str_cache:
            return len(b), str_cache[b]
        off = len(str_pool)
        str_pool.extend(b + b'\0')
        str_cache[b] = off
        return len(b), off

    # Reserve empty string at offset 0 of string pool
    alloc_str("")

    cur = blk_off + nblocks * 0x80
    rec_offs = []
    for blk in blocks:
        cur = align16(cur)
        rec_offs.append(cur)
        btype = blk['type']
        if btype == 1:
            kv = blk.get('kv', [])
            blk['nrows'] = len(kv)
            blk['ncols'] = 1 if kv else 0
            blk['fmt'] = ''.join(ch for _, ch, _ in kv)
            cur += len(kv) * 64
        elif btype == 2:
            rows = blk.get('rows', [])
            blk['nrows'] = len(rows)
            blk['ncols'] = len(blk['fmt'])
            cur += len(rows) * blk['ncols'] * 32

    # Hash tables region
    hash_buf = bytearray()
    hash_base = align16(cur)
    cur = hash_base

    kv_hash_info = [(0, 0)] * nblocks
    ch_hash_info = [(0, 0)] * nblocks

    for i, blk in enumerate(blocks):
        if blk['type'] == 1 and len(blk.get('kv', [])) >= 4:
            keys = [k for k, _, _ in blk['kv']]
            cap = next_pow2(len(keys), min_cap=16)
            kh = [(idx, grav_hash_str(k, cap)) for idx, k in enumerate(keys)]
            ht = build_hash_table(kh, cap)
            kv_hash_info[i] = (cap, hash_base + len(hash_buf))
            hash_buf += ht
        children = blk.get('children', [])
        if len(children) >= 4:
            cap = next_pow2(len(children), min_cap=16)
            kh = [(ci, grav_hash_str(blocks[ci]['name'], cap)) for ci in children]
            ht = build_hash_table(kh, cap)
            ch_hash_info[i] = (cap, hash_base + len(hash_buf))
            hash_buf += ht

    # Children lists region (pool_off for each block)
    children_base = align16(hash_base + len(hash_buf))
    children_buf = bytearray()
    pool_offs = []
    for i, blk in enumerate(blocks):
        ch = blk.get('children', [])
        if ch:
            pool_offs.append(children_base + len(children_buf))
            for ci in ch:
                children_buf += struct.pack('<I', ci)
        else:
            pool_offs.append(children_base)

    # Pre-allocate all strings (fmt strings + cell strings) so we know final string offsets
    str_base = align16(children_base + len(children_buf))
    fmt_rel_offs = []
    for blk in blocks:
        _, roff = alloc_str(blk.get('fmt', ''))
        fmt_rel_offs.append(roff)

    def encode_cell(val, ch: str) -> bytes:
        ctype = FMT_TO_CTYPE[ch]
        if ch == 's':
            slen, roff = alloc_str(val or "")
            return struct.pack('<8I', slen, str_base + roff, 0, 0, ctype, 0, 0, 0)
        elif ch == 'u':
            return struct.pack('<8I', int(val) & 0xffffffff, 0, 0, 0, ctype, 0, 0, 0)
        elif ch == 'i':
            return struct.pack('<i7I', int(val), 0, 0, 0, ctype, 0, 0, 0)
        elif ch == 'b':
            return struct.pack('<8I', 1 if val else 0, 0, 0, 0, ctype, 0, 0, 0)
        elif ch == 'f':
            return struct.pack('<f7I', float(val), 0, 0, 0, ctype, 0, 0, 0)
        elif ch == 'v':
            v = list(val) + [0.0] * (4 - len(val))
            return struct.pack('<4f4I', float(v[0]), float(v[1]), float(v[2]), float(v[3]), ctype, 0, 0, 0)
        elif ch == 'a':
            a = list(val) + [0] * (4 - len(val))
            return struct.pack('<8I', int(a[0])&0xffffffff, int(a[1])&0xffffffff, int(a[2])&0xffffffff, int(a[3])&0xffffffff, ctype, 0, 0, 0)
        raise ValueError(ch)

    # Encode all records
    rec_blobs = []
    for blk in blocks:
        btype = blk['type']
        buf = bytearray()
        if btype == 1:
            for k, ch, val in blk.get('kv', []):
                buf += encode_cell(val, ch)
                buf += k.encode('cp1251')[:31].ljust(32, b'\0')
        elif btype == 2:
            fmt = blk['fmt']
            for row in blk.get('rows', []):
                for col, ch in enumerate(fmt):
                    buf += encode_cell(row[col], ch)
        rec_blobs.append(bytes(buf))

    # Assemble final file!
    out = bytearray()
    # Header (0x40)
    root_ch_cap, root_ch_off = ch_hash_info[0]
    hdr = bytearray(0x40)
    hdr[0:4] = b'AZCF'
    struct.pack_into('<4I', hdr, 4, nblocks, blk_off, root_ch_cap, root_ch_off)
    name_b = doc['name'].encode('cp1251')[:31].ljust(32, b'\0')
    hdr[32:64] = name_b
    out += hdr

    # Block headers (nblocks * 0x80)
    for i, blk in enumerate(blocks):
        bh = bytearray(0x80)
        bh[0:32] = blk['name'].encode('cp1251')[:31].ljust(32, b'\0')
        kv_cap, kv_off = kv_hash_info[i]
        ch_cap, ch_off = ch_hash_info[i]
        struct.pack_into('<11I', bh, 32,
            blk['type'], blk['ncols'], blk['nrows'],
            str_base + fmt_rel_offs[i],
            rec_offs[i],
            pool_offs[i],
            len(blk.get('children', [])),
            kv_cap, kv_off,
            ch_cap, ch_off,
        )
        out += bh

    # Records
    for i, blob in enumerate(rec_blobs):
        pad = rec_offs[i] - len(out)
        if pad > 0:
            out += b'\0' * pad
        out += blob

    # Hash tables
    if hash_base > len(out):
        out += b'\0' * (hash_base - len(out))
    out += hash_buf

    # Children lists
    if children_base > len(out):
        out += b'\0' * (children_base - len(out))
    out += children_buf

    # String pool
    if str_base > len(out):
        out += b'\0' * (str_base - len(out))
    out += str_pool

    return bytes(out)

if __name__ == '__main__':
    from azp3 import extract_by_name
    # Round-trip test on paths.cfgpack, desc.addpack, common_res_mod, ui_params, div_units_ger, qbattle, ammo!
    tests = [
        ('data/paths.cfgpack', open('data/paths.cfgpack', 'rb').read()),
        ('data/addons/op_victory/desc.addpack', open('data/addons/op_victory/desc.addpack', 'rb').read()),
        ('tabs/common_res_mod', extract_by_name('data/common/shared/packed_data/tabs.flatdata', 'common_res_mod')),
        ('tabs/ammo', extract_by_name('data/common/shared/packed_data/tabs.flatdata', 'ammo')),
        ('tabs_oprum/div_units_ger', extract_by_name('data/common/shared/packed_data/tabs_oprum.flatdata', 'div_units_ger')),
        ('tabs_oprum/qbattle', extract_by_name('data/common/shared/packed_data/tabs_oprum.flatdata', 'qbattle')),
        ('tabs_oprum/ui_params', extract_by_name('data/common/shared/packed_data/tabs_oprum.flatdata', 'ui_params')),
    ]
    for label, raw in tests:
        d1 = parse_azcf(raw)
        rebuilt = write_azcf(d1)
        d2 = parse_azcf(rebuilt)
        assert d1['name'] == d2['name'] and len(d1['blocks']) == len(d2['blocks'])
        for b1, b2 in zip(d1['blocks'], d2['blocks']):
            assert b1['name'] == b2['name'] and b1['type'] == b2['type'] and b1['fmt'] == b2['fmt']
            assert b1['children'] == b2['children']
            assert b1.get('kv') == b2.get('kv')
            assert b1.get('rows') == b2.get('rows')
        print(f"ROUND-TRIP 100% PASS: {label} (orig={len(raw)} B -> rebuilt={len(rebuilt)} B, blocks={len(d1['blocks'])})")
