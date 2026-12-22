"""Extract exact algorithms for:
1) AZP3 hash & lookup (base_shell.codelib)
2) AZG2 chunk hash & GXT2/PNTl vertex layout (basic_render.codelib)
3) ATF1ART8 decode (basic_physic.codelib / basic_render.codelib)
4) TD1 vehicle cfgpack loader & TechnData struct layout (adv_physic.codelib)
"""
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
    def off2va(off):
        for n, va, vsz, rptr, rsz in secs:
            if rptr <= off < rptr + rsz:
                return img_base + va + (off - rptr)
        return None
    def va2off(va_abs):
        rva = va_abs - img_base
        for n, va, vsz, rptr, rsz in secs:
            if va <= rva < va + max(vsz, rsz):
                return rptr + (rva - va)
        return None
    return data, img_base, secs, off2va, va2off

def find_xrefs_rip(data, img_base, secs, target_va):
    """Find RIP-relative LEA/MOV references to target_va in .text."""
    text = [s for s in secs if s[0] == '.text'][0]
    _, va, vsz, rptr, rsz = text
    code = data[rptr:rptr+rsz]
    hits = []
    # Check 32-bit signed displacement at every byte after typical RIP-rel opcodes (48 8d, 4c 8d, 8d, 48 8b, etc.)
    # Fast scan: unpack every 4-byte disp and check if instr_end + disp == target_va
    # Actually let's check common RIP-rel instructions: modrm with (mod==0, rm==5) -> byte & 0xc7 == 0x05
    base_va = img_base + va
    for i in range(len(code) - 5):
        if (code[i] & 0xc7) == 0x05:
            disp = struct.unpack_from('<i', code, i+1)[0]
            if base_va + i + 5 + disp == target_va:
                # verify preceding opcode looks like lea/mov/cmp (8d, 8b, 89, 3b, 39, 80, etc.)
                if i > 0 and code[i-1] in (0x8d, 0x8b, 0x89, 0x3b, 0x39, 0x0f, 0x10, 0x11, 0x2e, 0x2f):
                    hits.append((rptr + max(0, i-2), base_va + max(0, i-2)))
    return hits

def disasm_around(data, off, va, size=180):
    md = capstone.Cs(capstone.CS_ARCH_X86, capstone.CS_MODE_64)
    for ins in md.disasm(data[off:off+size], va):
        print(f"  {ins.address:#x}: {ins.mnemonic:8s} {ins.op_str}")

# 1. Check ART8 in basic_physic.codelib and basic_render.codelib
for lib, pat in [
    ('bin/rel/x64/basic_physic.codelib', b'ART8'),
    ('bin/rel/x64/basic_render.codelib', b'ART8'),
    ('bin/rel/x64/base_shell.codelib', b'AZP3'),
]:
    data, img_base, secs, off2va, va2off = parse_pe(lib)
    print(f"=== {lib} immediate matches for {pat!r} ===")
    pos = 0
    cnt = 0
    while cnt < 3:
        idx = data.find(pat, pos)
        if idx == -1: break
        va = off2va(idx)
        print(f"  found @ off={hex(idx)} va={hex(va) if va else None}")
        if va:
            # Disassemble around it if inside .text
            text = [s for s in secs if s[0] == '.text'][0]
            if text[3] <= idx < text[3] + text[4]:
                disasm_around(data, max(text[3], idx - 32), off2va(max(text[3], idx - 32)), 140)
        pos = idx + 4
        cnt += 1

# 2. Check string xrefs for "Unable to find armor map" in basic_physic and "TD1: vehicle" in adv_physic
for lib, s in [
    ('bin/rel/x64/basic_physic.codelib', b"Unable to find armor map"),
    ('bin/rel/x64/adv_physic.codelib', b"TD1: vehicle '%C' is not in the library"),
]:
    data, img_base, secs, off2va, va2off = parse_pe(lib)
    idx = data.find(s)
    va = off2va(idx)
    print(f"\n=== XREFs to {s!r} (va={hex(va)}) in {lib} ===")
    xrefs = find_xrefs_rip(data, img_base, secs, va)
    for off, xva in xrefs[:2]:
        print(f"  xref @ va={hex(xva)}:")
        disasm_around(data, off - 96, xva - 96, 220)
