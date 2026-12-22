"""Dump the static TD1 reflection table from adv_physic.codelib + sub-block table!"""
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
    return data, img_base, secs, va2off

data, ib, secs, v2o = parse_pe('bin/rel/x64/adv_physic.codelib')

def read_str_va(va):
    off = v2o(va)
    if off is None: return None
    end = data.find(b'\0', off)
    return data[off:end].decode('ascii', errors='replace')

# In 0x18000e4c6: rbx = 0x18000e4cd + 0x189afb = 0x180197fc8 (and loop accesses [rbx - 8] -> table starts at 0x180197fc0!)
# r13 = 0x18000e4d4 + 0x18a26c = 0x180198740
# Let's dump 0x180197fc0..0x180198740 in 16-byte or 24-byte entries!
start_va = 0x180197fc0
end_va   = 0x180198740
print(f"Props table size = {end_va - start_va} bytes ({hex(end_va - start_va)})")
off0 = v2o(start_va)
# Inspect first 64 bytes to see stride
for i in range(8):
    q = struct.unpack_from('<Q', data, off0 + i*8)[0]
    s = read_str_va(q) if ib <= q < ib + 0x300000 else None
    print(f"  +{i*8:2d}: {hex(q)} -> {s!r}")

# Also disassemble 0x18000e50c..0x18000e7c0 to see the prop stride AND the sub-block table!
md = capstone.Cs(capstone.CS_ARCH_X86, capstone.CS_MODE_64)
print("\n=== adv_physic 0x18000e50c..0x18000e7b0 ===")
for ins in md.disasm(data[v2o(0x18000e50c):v2o(0x18000e7b0)], 0x18000e50c):
    print(f"  {ins.address:#x}: {ins.mnemonic:8s} {ins.op_str}")
