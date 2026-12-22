"""Inspect pz6h1 / pz5d entries across div_units_ger, qbattle, ui_params, common_res_mod, ammo, and TechnData()."""
import struct, ctypes, os
from azp3 import crc_azp3_check, extract_entry
from azcf import parse_azcf

def get_entry(flat_path, name, typ='config', loc='loc_def'):
    info = crc_azp3_check(flat_path)
    for e in info['entries']:
        if e['name'] == name and e['type'] == typ and e['loc'] == loc:
            return extract_entry(flat_path, e)
    raise KeyError((flat_path, name, typ, loc))

# 1. Inspect common_res_mod: weapons (KWK36, KWK42), shells (88mm/75mm), tracks (pz6h1, pz5d), sights (tzf9b, tzf12)
crm = parse_azcf(get_entry('data/common/shared/packed_data/tabs.flatdata', 'common_res_mod'))
print("=== common_res_mod ===")
for blk in crm['blocks']:
    if blk['name'] in ('weapons', 'shells', 'tracks', 'sights'):
        print(f"\n--- {blk['name']} ({blk['nrows']}x{blk['ncols']} fmt={blk['fmt']}) ---")
        for r in blk.get('rows', []):
            if any(isinstance(x, str) and any(k in x.lower() for k in ['kwk36', 'kwk42', 'pz6h1', 'pz5d', 'tzf9', 'tzf12', '88l56', '75l70']) for x in r):
                print(" ", r)

# 2. Inspect tabs_oprum: div_units_ger, qbattle, ui_params
for name in ['div_units_ger', 'qbattle', 'ui_params']:
    doc = parse_azcf(get_entry('data/common/shared/packed_data/tabs_oprum.flatdata', name))
    print(f"\n=== tabs_oprum/{name} (blocks={len(doc['blocks'])}) ===")
    for blk in doc['blocks']:
        if blk['type'] == 2:
            hits = [r for r in blk.get('rows', []) if any(isinstance(x, str) and any(k in x.lower() for k in ['pz6h1', 'pz6_h', 'pz6e', 'pz5de', 'pz5dl']) for x in r)]
            if hits:
                print(f"  blk[{blk['idx']}] {blk['name']} ({blk['nrows']}x{blk['ncols']} fmt={blk['fmt']}) -> {len(hits)} hits:")
                for h in hits[:4]:
                    print("   ", h)
        elif blk['type'] == 1:
            kv = blk.get('kv', {})
            if any(isinstance(v, str) and any(k in v.lower() for k in ['pz6h1', 'pz6_h', 'pz6e']) for v in kv.values()) or 'pz6' in blk['name'].lower():
                print(f"  blk[{blk['idx']}] {blk['name']} (KV): {kv}")

# 3. Call TechnData() in techn_data.codelib via ctypes!
print("\n=== Probing techn_data.codelib TechnData() ===")
dll_path = os.path.abspath('bin/rel/x64/techn_data.codelib')
dll = ctypes.CDLL(dll_path)
fn = dll.TechnData
fn.restype = ctypes.c_void_p
ptr = fn()
print(f"TechnData() returned ptr = {hex(ptr)}")
if ptr:
    raw = ctypes.string_at(ptr, 128)
    print("first 128 bytes:", raw.hex())
    u = struct.unpack_from('<16Q', raw, 0)
    u32 = struct.unpack_from('<32I', raw, 0)
    print("u32[0..15]:", [hex(x) for x in u32[:16]])
    print("u64[0..7]:", [hex(x) for x in u[:8]])
