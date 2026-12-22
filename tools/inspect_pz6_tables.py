import re
from azp3 import crc_azp3_check, extract_entry
from azcf import parse_azcf

bs = open('bin/rel/x64/base_shell.codelib', 'rb').read()
for kw in [b'packed_data', b'flatdata', b'paths.cfgpack', b'i_objman']:
    pos = 0
    hits = []
    while True:
        i = bs.find(kw, pos)
        if i == -1: break
        s = bs.rfind(b'\0', 0, i) + 1
        e = bs.find(b'\0', i)
        hits.append(bs[s:e].decode('ascii','ignore'))
        pos = i + len(kw)
    print(f"base_shell [{kw.decode()}]: {sorted(set(hits))[:15]}")

def get_e(fp, nm):
    info = crc_azp3_check(fp)
    return extract_entry(fp, next(e for e in info['entries'] if e['name'] == nm and e['loc'] == 'loc_def'))

for fp, nm in [
    ('data/common/shared/packed_data/tabs_oprum.flatdata', 'div_units_ger'),
    ('data/common/shared/packed_data/tabs_oprum.flatdata', 'qbattle'),
    ('data/common/shared/packed_data/tabs_oprum.flatdata', 'ui_params'),
    ('data/common/shared/packed_data/tabs.flatdata', 'ammo'),
]:
    doc = parse_azcf(get_e(fp, nm))
    print(f"\n=== {nm} ===")
    for b in doc['blocks']:
        idx, name, fmt = b['idx'], b['name'], b['fmt']
        if b['type'] == 2:
            for r in b.get('rows', []):
                if any(isinstance(x, str) and ('pz6h1' in x or 'pz6e' in x or 'pz6_h' in x) for x in r):
                    print(f"  blk[{idx}] {name} ({fmt}): {r}")
        elif b['type'] == 1 and ('pz6' in name.lower()):
            print(f"  blk[{idx}] {name} (KV, children={b['children']}): {b.get('kv')}")
            for ci in b['children']:
                cb = doc['blocks'][ci]
                print(f"    child[{ci}] {cb['name']} ({cb['fmt']}): {cb.get('rows', [])}")
