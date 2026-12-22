"""1) Disassemble AZP3 hash @ base_shell 0x18000b2a0
2) Read TD1 reflection tables from adv_physic.codelib
3) Export pz6h1 (Tiger I) and pz5dl (Panther) from techn_data.codelib to JSON!
"""
import struct, ctypes, json, os, capstone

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

md = capstone.Cs(capstone.CS_ARCH_X86, capstone.CS_MODE_64)

# 1. Disassemble base_shell 0x18000b2a0 (AZP3 hash!)
bs_data, bs_ib, bs_secs, bs_v2o = parse_pe('bin/rel/x64/base_shell.codelib')
print("=== AZP3 hash function (base_shell 0x18000b2a0) ===")
for ins in md.disasm(bs_data[bs_v2o(0x18000b2a0):bs_v2o(0x18000b3b0)], 0x18000b2a0):
    print(f"  {ins.address:#x}: {ins.mnemonic:8s} {ins.op_str}")
    if ins.mnemonic == 'ret':
        break

# 2. Read TD1 reflection tables from adv_physic.codelib!
ap_data, ap_ib, ap_secs, ap_v2o = parse_pe('bin/rel/x64/adv_physic.codelib')

def ap_str(va):
    off = ap_v2o(va)
    if off is None: return None
    end = ap_data.find(b'\0', off)
    return ap_data[off:end].decode('cp1251', errors='replace')

# Props table: 0x180197fc0..0x180198740 (stride 0x10)
props_schema = []
for va in range(0x180197fc0, 0x180198740, 0x10):
    off = ap_v2o(va)
    name_va, typ, pad, field_off, flag_off, pad2 = struct.unpack_from('<QBBHHH', ap_data, off)
    props_schema.append({
        'name': ap_str(name_va),
        'type': chr(typ),
        'off': field_off,       # relative to veh + 8
        'flag_off': flag_off,   # relative to veh + 8
    })

# Sub-tables table: 0x180197960..0x180197dc0 (stride 0x20)
tables_schema = []
for va in range(0x180197960, 0x180197dc0, 0x20):
    off = ap_v2o(va)
    tname_va, row_stride, vec_off, pad0, cols_va, ncols, pad1, pad2 = struct.unpack_from('<QHHIQHHI', ap_data, off)
    cols = []
    coff0 = ap_v2o(cols_va)
    for c in range(ncols):
        ctyp, cpad, coff = struct.unpack_from('<BBH', ap_data, coff0 + c*4)
        cols.append({'type': chr(ctyp), 'off': coff})
    tables_schema.append({
        'name': ap_str(tname_va),
        'row_stride': row_stride,
        'vec_off': vec_off,  # relative to veh + 0
        'cols': cols,
    })

print(f"\nLoaded TD1 schema: {len(props_schema)} props, {len(tables_schema)} sub-tables")
for t in tables_schema:
    print(f"  table {t['name']:18s} stride={t['row_stride']:3d} vec_off={hex(t['vec_off']):>6s} fmt={''.join(c['type'] for c in t['cols'])}")

# 3. Load techn_data.codelib and decompile pz6h1 & pz5dl!
dll = ctypes.CDLL(os.path.abspath('bin/rel/x64/techn_data.codelib'))
fn = dll.TechnData
fn.restype = ctypes.c_void_p
td_base = fn()
abi, struct_sz, count, pad = struct.unpack_from('<4I', ctypes.string_at(td_base, 16), 0)
veh_ptrs = struct.unpack(f'<{count}Q', ctypes.string_at(td_base + 0x20, count * 8))

def read_mem_cstr(ptr):
    if not ptr: return ""
    return ctypes.c_char_p(ptr).value.decode('cp1251', errors='replace')

def read_typed(base_addr, off, typ):
    addr = base_addr + off
    if typ == 's':
        p = struct.unpack('<Q', ctypes.string_at(addr, 8))[0]
        return read_mem_cstr(p)
    elif typ == 'u':
        return struct.unpack('<I', ctypes.string_at(addr, 4))[0]
    elif typ == 'i':
        return struct.unpack('<i', ctypes.string_at(addr, 4))[0]
    elif typ == 'f':
        return round(struct.unpack('<f', ctypes.string_at(addr, 4))[0], 6)
    elif typ == 'b':
        return bool(struct.unpack('<B', ctypes.string_at(addr, 1))[0])
    elif typ == 'v':
        return [round(x, 6) for x in struct.unpack('<4f', ctypes.string_at(addr, 16))]
    elif typ == 'a':
        return list(struct.unpack('<4I', ctypes.string_at(addr, 16)))
    else:
        raise ValueError(f"Unknown type {typ!r}")

def decompile_vehicle(vptr):
    vname = read_mem_cstr(struct.unpack('<Q', ctypes.string_at(vptr, 8))[0])
    props = {}
    for ps in props_schema:
        has_flag = struct.unpack('<B', ctypes.string_at(vptr + 8 + ps['flag_off'], 1))[0]
        if has_flag:
            props[ps['name']] = read_typed(vptr + 8, ps['off'], ps['type'])
    tables = {}
    for ts in tables_schema:
        arr_ptr, nrows = struct.unpack('<QI', ctypes.string_at(vptr + ts['vec_off'], 12))
        if nrows > 0 and arr_ptr:
            rows = []
            for r in range(nrows):
                rbase = arr_ptr + r * ts['row_stride']
                row = [read_typed(rbase, c['off'], c['type']) for c in ts['cols']]
                rows.append(row)
            tables[ts['name']] = {
                'fmt': ''.join(c['type'] for c in ts['cols']),
                'rows': rows,
            }
    return {'id': vname, 'props': props, 'tables': tables}

schema_out = {'props': props_schema, 'tables': tables_schema}
with open('tiger2_mod/work/td1_schema.json', 'w', encoding='utf-8') as f:
    json.dump(schema_out, f, indent=2)

for p in veh_ptrs:
    nm = read_mem_cstr(struct.unpack('<Q', ctypes.string_at(p, 8))[0])
    if nm in ('pz6h1', 'pz5dl', 'pz6e'):
        veh = decompile_vehicle(p)
        out_p = f'tiger2_mod/work/{nm}_td1.json'
        with open(out_p, 'w', encoding='utf-8') as f:
            json.dump(veh, f, indent=2, ensure_ascii=False)
        print(f"Exported {nm} -> {out_p} ({len(veh['props'])} props, {len(veh['tables'])} tables)")
