"""Inspect TechnData() vehicle layout for pz6h1, AZP3/AZG2 hash funcs, and ART8 decode."""
import struct, ctypes, os, re

# 1. Inspect TechnData() table in techn_data.codelib!
dll = ctypes.CDLL(os.path.abspath('bin/rel/x64/techn_data.codelib'))
fn = dll.TechnData
fn.restype = ctypes.c_void_p
base_ptr = fn()

# Read header: magic(u32), hdr_size?(u32), count(u32), pad(u32), followed by...
hdr = ctypes.string_at(base_ptr, 64)
abi, unk_sz, count, pad = struct.unpack_from('<4I', hdr, 0)
print(f"TechnData: abi={hex(abi)} unk_sz={hex(unk_sz)} count={count}")

# Look at pointers starting at base_ptr + 16:
# Earlier: u64[2]=0x1800021a0, u64[3]=0x3f80000000000000 (1.0f!), u64[4]=0x1800028c0, u64[5]=0x180003760...
# Wait! base_ptr + 0x20 = 0x1800021a0! Wait: base_ptr is 0x180002180, so 0x1800021a0 is base_ptr + 0x20!
# Let's dump pointers from base_ptr + 0x10..base_ptr + 0x10 + 16*8
ptrs_raw = ctypes.string_at(base_ptr + 0x10, 32 * 8)
ptrs = struct.unpack('<32Q', ptrs_raw)
print("First 12 qwords @ base+0x10:", [hex(p) for p in ptrs[:12]])

# Check what's at 0x1800021a0 vs 0x1800028c0!
for idx, p in enumerate([ptrs[0], ptrs[2], ptrs[3], ptrs[4]]):
    if 0x180000000 <= p < 0x180400000:
        d = ctypes.string_at(p, 128)
        # First 8 bytes might be a pointer to name string!
        q0, q1, q2, q3 = struct.unpack_from('<4Q', d, 0)
        s0 = ctypes.c_char_p(q0).value if 0x180000000 <= q0 < 0x180400000 else None
        s1 = ctypes.c_char_p(q1).value if 0x180000000 <= q1 < 0x180400000 else None
        print(f"  ptr[{idx}]={hex(p)}: q0={hex(q0)}({s0}) q1={hex(q1)}({s1}) q2={hex(q2)} q3={hex(q3)}")

# Scan ptr table starting at base_ptr + 0x20 (count pointers)
table = struct.unpack(f'<{count}Q', ctypes.string_at(base_ptr + 0x20, count * 8))
# Wait: ptrs[0] was at base+0x10, ptrs[1] was 0x3f80000000000000 (at base+0x18), ptrs[2] at base+0x20!
# Let's check if base+0x20 is the array of `count` vehicle pointers!
names = []
pz6_ptr = None
for i in range(count):
    p = table[i]
    if 0x180000000 <= p < 0x180400000:
        q0 = struct.unpack_from('<Q', ctypes.string_at(p, 8), 0)[0]
        if 0x180000000 <= q0 < 0x180400000:
            nm = ctypes.c_char_p(q0).value.decode('ascii', errors='ignore')
            names.append((i, nm, p))
            if nm in ('pz6h1', 'pz6e', 'pz5dl', 'pz5de'):
                print(f"  FOUND vehicle[{i}] {nm} @ {hex(p)}")
                if nm == 'pz6h1':
                    pz6_ptr = p
print(f"Total valid vehicle ptrs found from base+0x20: {len(names)} (first 10: {[n[1] for n in names[:10]]})")

# 2. Check the exact hash function used by AZP3!
# From programs.flatdata:
#   'pack_default' -> hash 62963  (0xf5f3)
#   'tacgame'      -> hash 1066186 (0x1044ca)
#   'opgame'       -> hash 503129 (0x7ad59)
#   'updater'      -> hash 34900  (0x8854)
#   'encycl'       -> hash 354857 (0x56a29)
# Let's test common simple hashes AND check tabs.flatdata entries!
from azp3 import crc_azp3_check
prog = crc_azp3_check('root/programs.flatdata')
tabs = crc_azp3_check('data/common/shared/packed_data/tabs.flatdata')
print("\n=== Testing AZP3 hash candidates ===")
samples = [(e['name'], e['type'], e['loc'], e['hash']) for e in prog['entries']]
samples += [(e['name'], e['type'], e['loc'], e['hash']) for e in tabs['entries'][:6]]
for s in samples:
    print(f"  name={s[0]:16s} type={s[1]:10s} loc={s[2]:8s} hash={s[3]:10d} ({s[3]:#010x}) mod_cap={s[3]%16 if s[1] in ('program','progdesc') else s[3]%256}")

# Also inspect how tabs.flatdata hash buckets map to entries!
print("\ntabs.flatdata first 15 non-zero hash buckets:")
shown = 0
for i in range(tabs['cap']):
    a, b = tabs['ht'][2*i], tabs['ht'][2*i+1]
    if a != 0 or b != 0:
        e = tabs['entries'][b] if 0 <= b < tabs['cnt'] else None
        print(f"  bucket[{i:3d}]: a={a:#010x} (low={a&0x7fffffff}) b={b:2d} -> {e['name'] if e else '?'} (hash={e['hash']:#x} hash%256={e['hash']%256})")
        shown += 1
        if shown >= 15: break
