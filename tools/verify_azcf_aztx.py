"""Verify AZCF hash/extra table and AZTX textpack exact structure."""
import struct
from azp3 import crc_azp3_check, extract_entry

# 1. Inspect AZCF extra table in op_victory/desc.addpack (blk 1: nsub=2, sub=0x40, extra=0x580)
d = open('data/addons/op_victory/desc.addpack', 'rb').read()
print("=== desc.addpack extra @0x580..0x780 (0x40 * 8 = 0x200 bytes!) ===")
# 0x40 buckets * 8 bytes = 0x200 bytes -> 0x580 + 0x200 = 0x780!!
# Same Sedgewick hash table (u32 0x80000000|h, u32 field_idx)!!
def azp3_str_hash(name: str, cap: int) -> int:
    h = 0
    a = 0x7e9f
    for ch in name.encode('cp1251'):
        c = ch if ch < 128 else ch - 256
        h = ((a * h + c) & 0xffffffff) % cap
        a = ((a * 0x6a2f) & 0xffffffff) % (cap - 1)
    return h

# Get blk 1 KV keys (rec_off = 0x240, nrows = 11, stride = 64)
keys = []
for r in range(11):
    k = d[0x240 + r*64 + 32 : 0x240 + r*64 + 64].split(b'\0',1)[0].decode('ascii','ignore')
    keys.append(k)
print("blk 1 keys:", keys)
for i in range(0x40):
    a, b = struct.unpack_from('<2I', d, 0x580 + i*8)
    if a != 0:
        exp = azp3_str_hash(keys[b], 0x40)
        print(f"  bucket[{i:2d}]: a={a:#010x} (low={a&0x7fffffff}, exp={exp}) idx={b} -> {keys[b]!r}")

# Also check data/paths.cfgpack header unk1=0x20, data_sz=0xd00 (root block hash table for child block names?!)
p = open('data/paths.cfgpack', 'rb').read()
print("\n=== data/paths.cfgpack root hash @0xd00..0xe00 (0x20 * 8 = 0x100 bytes!) ===")
bnames = [p[0x40 + i*0x80 : 0x40 + i*0x80 + 32].split(b'\0',1)[0].decode('ascii','ignore') for i in range(8)]
for i in range(0x20):
    a, b = struct.unpack_from('<2I', p, 0xd00 + i*8)
    if a != 0:
        exp = azp3_str_hash(bnames[b], 0x20)
        print(f"  root bucket[{i:2d}]: a={a:#010x} (low={a&0x7fffffff}, exp={exp}) idx={b} -> {bnames[b]!r}")

# 2. Inspect AZTX (00_loc_kit_weaps) exact layout
fp = 'data/common/loc_eng/packed_data/text_loc.flatdata'
info = crc_azp3_check(fp)
e = next(x for x in info['entries'] if x['name'] == '00_loc_kit_weaps')
tx = extract_entry(fp, e)
print(f"\n=== AZTX 00_loc_kit_weaps ({len(tx)} bytes) ===")
print("hdr u32[0..16]:", [hex(x) for x in struct.unpack_from('<16I', tx, 0)])
loc_name = tx[32:64].split(b'\0',1)[0]
cnt, entries_off = struct.unpack_from('<II', tx, 64)
print(f"loc={loc_name!r} cnt={cnt} entries_off={hex(entries_off)}")
# Dump first 3 entries (48 bytes each at 0x50!) and the entry for ui_pz6_h!
for idx in [0, 1, 2]:
    eo = entries_off + idx * 48
    k = tx[eo:eo+32].split(b'\0',1)[0].decode('ascii','ignore')
    nstr, soff, u2, u3 = struct.unpack_from('<4I', tx, eo + 32)
    # Check what's at soff
    sraw = tx[soff:soff+64]
    print(f"  entry[{idx}]: key={k!r} nstr={nstr} soff={hex(soff)} u2={u2} u3={u3} raw={sraw[:40]!r}")

# Find ui_pz6_h entry
for idx in range(cnt):
    eo = entries_off + idx * 48
    k = tx[eo:eo+32].split(b'\0',1)[0].decode('ascii','ignore')
    if k in ('ui_pz6_h', 'ui_pz6_e', 'gun_kwk36', 'gun_kwk42', 'sh_75l70_pzgr_39_42'):
        nstr, soff, u2, u3 = struct.unpack_from('<4I', tx, eo + 32)
        # Read nstr null-terminated strings? Or string table?
        sraw = tx[soff:soff+96]
        print(f"  [{k}]: nstr={nstr} soff={hex(soff)} raw={sraw[:80]!r}")
