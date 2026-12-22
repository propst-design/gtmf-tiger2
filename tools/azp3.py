"""AZP3 (.flatdata) reader & writer for GRAVITECH3 v6.02 (Mius-Front)."""
import struct
import os

ENTRY_SIZE = 128

def grav_hash_str(s: str, cap: int) -> int:
    h = 0
    a = 0x7e9f
    for ch in s.encode('cp1251', errors='replace'):
        c = ch if ch < 128 else ch - 256
        h = ((a * h + c) & 0xffffffff) % cap
        a = ((a * 0x6a2f) & 0xffffffff) % (cap - 1)
    return h

def azp3_hash(name: str, typ: str, loc: str, cap: int) -> int:
    h = 0
    for s in (name, typ, loc):
        a = 0x7e9f
        for ch in s.encode('cp1251', errors='replace'):
            c = ch if ch < 128 else ch - 256
            h = ((a * h + c) & 0xffffffff) % cap
            a = ((a * 0x6a2f) & 0xffffffff) % (cap - 1)
    return h

def build_hash_table(keys_and_hashes, cap: int) -> bytes:
    """Build Graviteam open-addressed hash table of `cap` 8-byte (u32 tag, u32 idx) buckets."""
    buckets = [(0, 0)] * cap
    for idx, h in keys_and_hashes:
        slot = h % cap
        for _ in range(cap):
            if buckets[slot][0] == 0:
                buckets[slot] = (0x80000000 | h, idx)
                break
            slot = (slot + 1) % cap
        else:
            raise RuntimeError("Hash table full")
    out = bytearray()
    for a, b in buckets:
        out += struct.pack('<II', a, b)
    return bytes(out)

def next_pow2(n: int, min_cap: int = 16) -> int:
    c = min_cap
    while c < n * 2:
        c *= 2
    return c

def crc_azp3_check(path: str) -> dict:
    with open(path, 'rb') as f:
        hdr = f.read(64)
        assert hdr[:4] == b'AZP3', f"Not AZP3: {hdr[:4]!r}"
        cnt, cap, unk0, toc_end = struct.unpack_from('<4I', hdr, 4)
        hash_off = 0x40
        entries_off = 0x40 + cap * 8
        assert entries_off + cnt * ENTRY_SIZE == toc_end
        f.seek(hash_off)
        ht = struct.unpack(f'<{cap*2}i', f.read(cap * 8))
        f.seek(entries_off)
        raw_entries = f.read(cnt * ENTRY_SIZE)
    entries = []
    for idx in range(cnt):
        e = raw_entries[idx*ENTRY_SIZE:(idx+1)*ENTRY_SIZE]
        flags, hval, off, sz, unk = struct.unpack_from('<IIQQQ', e, 0)
        name = e[32:64].split(b'\0', 1)[0].decode('cp1251', errors='replace')
        typ  = e[64:96].split(b'\0', 1)[0].decode('cp1251', errors='replace')
        loc  = e[96:128].split(b'\0', 1)[0].decode('cp1251', errors='replace')
        entries.append({
            'idx': idx, 'flags': flags, 'hash': hval,
            'off': off, 'sz': sz, 'unk': unk,
            'name': name, 'type': typ, 'loc': loc,
        })
    return {'cnt': cnt, 'cap': cap, 'toc_end': toc_end, 'ht': ht, 'entries': entries}

def extract_entry(path: str, entry: dict) -> bytes:
    with open(path, 'rb') as f:
        f.seek(entry['off'])
        return f.read(entry['sz'])

def extract_by_name(path: str, name: str, typ: str = None, loc: str = 'loc_def') -> bytes:
    info = crc_azp3_check(path)
    for e in info['entries']:
        if e['name'] == name and (typ is None or e['type'] == typ) and (loc is None or e['loc'] == loc):
            return extract_entry(path, e)
    raise KeyError((path, name, typ, loc))

def write_azp3(out_path: str, items: list, align: int = 0x1000):
    """Write an AZP3 .flatdata archive.
    items: list of (name: str, typ: str, loc: str, payload: bytes)
    """
    cnt = len(items)
    cap = next_pow2(max(cnt, 1), min_cap=16)
    toc_end = 0x40 + cap * 8 + cnt * ENTRY_SIZE

    # Data starts aligned to 0x10000 (64KB) just like vanilla archives
    data_start = max(0x10000, (toc_end + align - 1) & ~(align - 1))

    # Build hash table
    kh = [(i, azp3_hash(nm, tp, lc, cap)) for i, (nm, tp, lc, _) in enumerate(items)]
    ht_bytes = build_hash_table(kh, cap)

    # Lay out payloads aligned to `align` (4KB)
    cur_off = data_start
    entries_buf = bytearray()
    payload_offsets = []
    for nm, tp, lc, payload in items:
        payload_offsets.append(cur_off)
        checksum = sum(payload) & 0xffffffff
        nm_b = nm.encode('cp1251')[:31].ljust(32, b'\0')
        tp_b = tp.encode('cp1251')[:31].ljust(32, b'\0')
        lc_b = lc.encode('cp1251')[:31].ljust(32, b'\0')
        entries_buf += struct.pack('<IIQQQ', 9, checksum, cur_off, len(payload), 0)
        entries_buf += nm_b + tp_b + lc_b
        cur_off = (cur_off + len(payload) + align - 1) & ~(align - 1)

    hdr = bytearray(64)
    hdr[0:4] = b'AZP3'
    struct.pack_into('<4I', hdr, 4, cnt, cap, 0, toc_end)
    hdr[32:59] = b'GRAVITECH3 pack system v3.0'

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, 'wb') as f:
        f.write(hdr)
        f.write(ht_bytes)
        f.write(entries_buf)
        assert f.tell() == toc_end
        for (nm, tp, lc, payload), off in zip(items, payload_offsets):
            pad = off - f.tell()
            if pad > 0:
                f.write(b'\0' * pad)
            f.write(payload)
        # Align final file size to 4KB
        end_pad = (align - (f.tell() % align)) % align
        if end_pad:
            f.write(b'\0' * end_pad)
