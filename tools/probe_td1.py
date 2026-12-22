"""Inspect TD1 vehicle loading, TechnData() ABI, and AZP3/AZCF details."""
import struct, re, ctypes, os
from azp3 import crc_azp3_check, extract_entry

# 1. Inspect TechnData() in techn_data.codelib & find how adv_physic calls it + fallback cfgpack path!
print("=== Inspecting adv_physic.codelib around TD1 ===")
ap = open('bin/rel/x64/adv_physic.codelib', 'rb').read()
# Find all strings near TD1 or cfgpack or techn
for kw in [b'TD1:', b'techn_data.codelib', b'tabs\\', b'.cfgpack']:
    pos = 0
    hits = []
    while True:
        idx = ap.find(kw, pos)
        if idx == -1: break
        # grab full null-terminated string around idx
        s = ap.rfind(b'\0', 0, idx) + 1
        e = ap.find(b'\0', idx)
        st = ap[s:e].decode('ascii', errors='ignore')
        if st and st not in hits:
            hits.append(st)
        pos = idx + len(kw)
    print(f"  [{kw.decode()}] ({len(hits)}): {hits[:30]}")

# 2. Check strings in adv_physic.codelib right BEFORE 'TD1: library' to see every cfgpack block/field name TD1 expects!
idx_td1 = ap.find(b'TD1: library')
chunk = ap[idx_td1 - 2400 : idx_td1 + 300]
strs = [m.decode('ascii','ignore') for m in re.findall(rb'[\x20-\x7e]{3,}', chunk)]
print("\n=== Strings immediately preceding TD1: library in adv_physic.codelib ===")
print(strs)

# 3. Check base_encycl.codelib strings around vehicle list / encyclopedia loading!
be = open('bin/rel/x64/base_encycl.codelib', 'rb').read()
idx_be = be.find(b'TD1: library')
chunk_be = be[idx_be - 1800 : idx_be + 300]
print("\n=== Strings preceding TD1: library in base_encycl.codelib ===")
print([m.decode('ascii','ignore') for m in re.findall(rb'[\x20-\x7e]{3,}', chunk_be)])

# 4. Check all *.cfgpack paths referenced in adv_opgame.codelib and adv_qbattle.codelib
for lib in ['bin/rel/x64/adv_opgame.codelib', 'bin/rel/x64/adv_qbattle.codelib', 'bin/rel/x64/base_encycl.codelib']:
    b = open(lib, 'rb').read()
    cfgs = sorted(set(m.decode('ascii','ignore') for m in re.findall(rb'[A-Za-z0-9_\\/%*.-]+\.cfgpack', b)))
    print(f"\n=== .cfgpack refs in {os.path.basename(lib)} ===")
    print(" ", cfgs)
