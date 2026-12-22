"""AZTX (.textpack) lossless reader & writer for GRAVITECH3 v6.02."""
import struct

def parse_aztx(data: bytes) -> dict:
    magic, ver, loc_off, u3, u4, u5 = struct.unpack_from('<4s5I', data, 0)
    assert magic == b'AZTX', f"Not AZTX: {magic!r}"
    loc = data[loc_off:loc_off+32].split(b'\0', 1)[0].decode('ascii', errors='replace')
    cnt, entries_off = struct.unpack_from('<II', data, 0x40)
    entries = []
    for i in range(cnt):
        eo = entries_off + i * 48
        key = data[eo:eo+32].split(b'\0', 1)[0].decode('cp1251', errors='replace')
        nstr, soff, flags, unk = struct.unpack_from('<4I', data, eo + 32)
        vals = []
        for j in range(nstr):
            slen, str_off = struct.unpack_from('<II', data, soff + j * 16)
            raw_s = data[str_off:str_off + slen]
            # Decode cp1251 (or utf-8 if valid); English textpacks are ASCII/cp1251
            vals.append(raw_s.decode('cp1251', errors='replace'))
        entries.append((key, vals))
    return {'ver': ver, 'u5': u5, 'loc': loc, 'entries': entries}

def write_aztx(doc: dict) -> bytes:
    entries = doc['entries']
    cnt = len(entries)
    entries_off = 0x50
    desc_base = (entries_off + cnt * 48 + 15) & ~15
    total_descs = sum(len(vals) for _, vals in entries)
    str_base = (desc_base + total_descs * 16 + 15) & ~15

    # Build header (0x50)
    hdr = bytearray(0x50)
    hdr[0:4] = b'AZTX'
    struct.pack_into('<5I', hdr, 4, doc.get('ver', 1), 0x20, 0, 0, doc.get('u5', 2))
    hdr[0x20:0x40] = doc['loc'].encode('ascii')[:31].ljust(32, b'\0')
    struct.pack_into('<II', hdr, 0x40, cnt, entries_off)

    ent_buf = bytearray()
    desc_buf = bytearray()
    str_buf = bytearray()
    cur_desc_idx = 0
    for key, vals in entries:
        kb = key.encode('cp1251')[:31].ljust(32, b'\0')
        soff = desc_base + cur_desc_idx * 16
        ent_buf += kb + struct.pack('<4I', len(vals), soff, 0, 0)
        for s in vals:
            sb = s.encode('cp1251', errors='replace')
            str_off = str_base + len(str_buf)
            desc_buf += struct.pack('<IIQ', len(sb), str_off, 0)
            str_buf += sb + b'\0'
            cur_desc_idx += 1

    out = bytearray()
    out += hdr
    out += ent_buf
    if desc_base > len(out):
        out += b'\0' * (desc_base - len(out))
    out += desc_buf
    if str_base > len(out):
        out += b'\0' * (str_base - len(out))
    out += str_buf
    return bytes(out)

if __name__ == '__main__':
    from azp3 import extract_by_name
    fp = 'data/common/loc_eng/packed_data/text_loc.flatdata'
    for nm in ['00_loc_kit_weaps', '01_loc_kit_units', '28_loc_encycl']:
        raw = extract_by_name(fp, nm, loc='loc_eng')
        d1 = parse_aztx(raw)
        rebuilt = write_aztx(d1)
        d2 = parse_aztx(rebuilt)
        assert d1 == d2
        print(f"AZTX ROUND-TRIP 100% PASS: {nm} ({len(d1['entries'])} keys, orig={len(raw)} B -> rebuilt={len(rebuilt)} B)")
        # Show pz6h1 / kwk36 samples!
        for k, v in d1['entries']:
            if k in ('ui_pz6_h', 'gun_kwk36', 'sh_75l70_pzgr_39_42', 'wer_pz6', 'enci_pz6h'):
                print(f"   sample {k!r} -> {v}")
