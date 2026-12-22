"""Get exact AZP3 hash/lookup, AZG2 chunk hash, and TD1 cfgpack parser header."""
import struct, capstone
from disasm_4_funcs import parse_pe, dis

print("=== 1. AZP3 hash function (base_shell 0x18000b2a0) ===")
d, ib, s, o2v, v2o = parse_pe('bin/rel/x64/base_shell.codelib')
dis(d, v2o, 0x18000b2a0, 0x120)

print("\n=== 2. AZP3 bucket probe loop (base_shell 0x18000bea0..0x18000bfb0) ===")
dis(d, v2o, 0x18000bea0, 0x110)

print("\n=== 3. TD1 cfgpack loader (adv_physic 0x18000e360..0x18000e550) ===")
d2, ib2, s2, o2v2, v2o2 = parse_pe('bin/rel/x64/adv_physic.codelib')
dis(d2, v2o2, 0x18000e360, 0x1b0)

# 4. Also check AZG2 hash table buckets on pz6_wheel1 vs pz6h1!
# Remember pz6_wheel1 had ONLY 2 chunks: 's_root' -> bucket[0], 'd_wheel_02' -> bucket[6] (cap=8)!
# Wait: earlier in programs.flatdata (cap=16): all entries had bucket[6] = 0x80000006!
# Let's check what 0x18000b2a0 does!
