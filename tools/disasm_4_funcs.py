"""Focused disassembly of: ART8 bit check, AZP3 hash/lookup, AZG2 chunk hash, TD1 cfgpack parser."""
import struct, capstone

def parse_pe(path):
    data = open(path, 'rb').read()
    pe = struct.unpack_from('<I', data, 0x3c)[0]
    nsec = struct.unpack_from('<H', data, pe + 6)[0]
    opt_sz = struct.unpack_from('<H', data, pe + 20)[0]
    img_base = struct.unpack_from('<Q', data, pe + 24 + 24)[0]
    secs = []
    soff = pe + 24 + opt_sz
    for i in range(nsec):
        name, vsz, va, rsz, rptr = struct.unpack_from('<8sIIII', data, soff + i*40)
        secs.append((name.rstrip(b'\0').decode('ascii','ignore'), va, vsz, rptr, rsz))
    def va2off(va_abs):
        rva = va_abs - img_base
        for n, va, vsz, rptr, rsz in secs:
            if va <= rva < va + max(vsz, rsz):
                return rptr + (rva - va)
        return None
    def off2va(off):
        for n, va, vsz, rptr, rsz in secs:
            if rptr <= off < rptr + rsz:
                return img_base + va + (off - rptr)
        return None
    return data, img_base, secs, off2va, va2off

md = capstone.Cs(capstone.CS_ARCH_X86, capstone.CS_MODE_64)

def dis(data, va2off, va, nbytes):
    off = va2off(va)
    for ins in md.disasm(data[off:off+nbytes], va):
        print(f"  {ins.address:#x}: {ins.mnemonic:8s} {ins.op_str}")

# 1. ART8 bit check in basic_physic.codelib
print("=== 1. ART8 pixel decode (basic_physic 0x18002931d..0x180029360) ===")
d, ib, s, o2v, v2o = parse_pe('bin/rel/x64/basic_physic.codelib')
dis(d, v2o, 0x18002931d, 0x45)

# 2. AZP3 lookup in base_shell.codelib (check callers/neighbors of 0x18000bcc4)
print("\n=== 2. AZP3 hash/lookup in base_shell.codelib (0x18000bc50..0x18000bd20) ===")
d, ib, s, o2v, v2o = parse_pe('bin/rel/x64/base_shell.codelib')
dis(d, v2o, 0x18000bc50, 0xd0)
print("\n=== 2b. base_shell 0x18000be00..0x18000c000 ===")
dis(d, v2o, 0x18000be00, 0x1a0)

# 3. TD1 cfgpack parser entry in adv_physic.codelib (0x18000e360)
print("\n=== 3. TD1 cfgpack parser (adv_physic 0x18000e360) ===")
d, ib, s, o2v, v2o = parse_pe('bin/rel/x64/adv_physic.codelib')
dis(d, v2o, 0x18000e360, 0x180)
# Also print where TD1 loader is called (callers of 0x18000f100..0x18000f230)
print("\n=== 3b. TD1 entry before 0x18000f230 (0x18000f0c0..0x18000f245) ===")
dis(d, v2o, 0x18000f0c0, 0x185)
