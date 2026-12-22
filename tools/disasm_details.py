"""Disassemble AZP3 lookup, AZG2 chunk hash, ART8 sampler, and TD1 cfgpack parser entry."""
import struct, capstone
from disasm_formats import parse_pe, find_xrefs_rip, disasm_around

# 1. AZP3 hash & lookup in base_shell.codelib (check functions right after 0x18000bda5)
print("=== 1. AZP3 lookup in base_shell.codelib (0x18000be00..0x18000c200) ===")
data, img_base, secs, off2va, va2off = parse_pe('bin/rel/x64/base_shell.codelib')
# Find functions near 0x18000bd1e that index the hash table (look for 0x80000000 or 0x7fffffff)
text = [s for s in secs if s[0] == '.text'][0]
code = data[text[3]:text[3]+text[4]]
# Scan around 0x18000b500..0x18000cc00 for 0x7fffffff or 0x80000000
for off in range(va2off(0x18000b400), va2off(0x18000d200)):
    val = struct.unpack_from('<I', data, off)[0]
    if val in (0x7fffffff, 0x80000000):
        va = off2va(off)
        print(f"  found {hex(val)} @ {hex(va)}:")
        disasm_around(data, off - 48, va - 48, 130)
        break

# 2. AZG2 chunk hash in basic_render.codelib (find 0x80000000 or 0x7fffffff near GO2)
print("\n=== 2. AZG2 chunk hash in basic_render.codelib ===")
data, img_base, secs, off2va, va2off = parse_pe('bin/rel/x64/basic_render.codelib')
idx_go2 = data.find(b'GO2_AU')
va_go2 = off2va(idx_go2)
print("GO2_AU va:", hex(va_go2))
# Find 0x7fffffff in .text of basic_render
text = [s for s in secs if s[0] == '.text'][0]
hits = 0
for off in range(text[3], text[3]+text[4]-4):
    val = struct.unpack_from('<I', data, off)[0]
    if val == 0x7fffffff:
        va = off2va(off)
        # Check if nearby code references +0x40 (hash_off in AZG2 header!)
        window = data[off-80:off+80]
        if b'\x40' in window:
            print(f"  0x7fffffff @ {hex(va)}:")
            disasm_around(data, off - 64, va - 64, 150)
            hits += 1
            if hits >= 2: break

# 3. ART8 sampler in basic_physic.codelib (around i_armor_maps / 0x180028e0f)
print("\n=== 3. ART8 sampler in basic_physic.codelib ===")
data, img_base, secs, off2va, va2off = parse_pe('bin/rel/x64/basic_physic.codelib')
# Disassemble from 0x180028e20..0x180029300 to find the pixel sampling function!
# Actually let's find functions in 0x180028500..0x180029600 that have 'shr' by 2 (4x4 block!)
text = [s for s in secs if s[0] == '.text'][0]
md = capstone.Cs(capstone.CS_ARCH_X86, capstone.CS_MODE_64)
# Look for function prologues near 0x180028e0f (within +/- 0x1000)
for va in range(0x180028a00, 0x180029600, 0x100):
    off = va2off(va)
    insns = list(md.disasm(data[off:off+0x100], va))
    # check if any instruction uses 0x38545241 or shr ..., 2 and shl ..., 2
    txt = ' '.join(f"{i.mnemonic} {i.op_str}" for i in insns)
    if 'shr' in txt and ', 2' in txt:
        print(f"  candidate block @ {hex(va)}:")
        for ins in insns[:35]:
            print(f"    {ins.address:#x}: {ins.mnemonic:8s} {ins.op_str}")
        break

# 4. TD1 cfgpack loader in adv_physic.codelib (before 0x18000f3b5)
print("\n=== 4. TD1 cfgpack loader in adv_physic.codelib (0x18000f200..0x18000f3d0) ===")
data, img_base, secs, off2va, va2off = parse_pe('bin/rel/x64/adv_physic.codelib')
disasm_around(data, va2off(0x18000f230), 0x18000f230, 390)
