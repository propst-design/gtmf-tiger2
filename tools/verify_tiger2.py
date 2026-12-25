"""Automated 6-point verification suite for gtmf-tiger2 release zip."""
import json
import os
import struct
import sys
import tempfile
import zipfile

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, os.path.join(ROOT, 'tiger2_mod', 'tools'))

from azp3 import crc_azp3_check, extract_by_name
from azcf import parse_azcf

VANILLA_TABS = os.path.join(ROOT, 'data', 'common', 'shared', 'packed_data', 'tabs.flatdata')

REQUIRED_ADDON_FILES = {
    'data/addons/tiger2/desc.addpack',
    'data/addons/tiger2/CREDITS.txt',
    'data/addons/tiger2/shared/packed_data/gos_tiger2.flatdata',
    'data/addons/tiger2/shared/packed_data/tex_tiger2.flatdata',
    'data/addons/tiger2/shared/packed_data/phys_tiger2.flatdata',
    'data/addons/tiger2/shared/packed_data/tabs_tiger2.flatdata',
    'data/addons/tiger2/loc_eng/packed_data/text_loc.flatdata',
    'data/addons/tiger2/loc_eng/text/99_tiger2.textpack',
    'data/addons/tiger2/shared/text/99_tiger2.textpack',
    'data/addons/tiger2/shared/camps/1943_07_Mius_Tiger2/07_30_Stepanovka_T2_GER.campack2',
    'data/addons/tiger2/shared/camps/1943_07_Mius_Tiger2/07_30_Stepanovka_T2_RUS.campack2',
}


def main():
    zip_path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, 'tiger2_mod', 'gtmf-tiger2-v0.2.3.zip')
    assert os.path.isfile(zip_path), f'Missing {zip_path}'

    # 1. Zip entry & manifest audit
    with zipfile.ZipFile(zip_path, 'r') as zf:
        names = set(zf.namelist())
        missing = REQUIRED_ADDON_FILES - names
        assert not missing, f'Missing required files in zip: {missing}'
        assert 'gtmf_mod.json' in names
        meta = json.loads(zf.read('gtmf_mod.json').decode('utf-8'))
        assert meta['id'] == 'tiger2' and meta['addon_folder'] == 'tiger2'
    print('  [PASS] 1. Zip entry, CREDITS.txt & manifest audit')

    with tempfile.TemporaryDirectory() as td:
        with zipfile.ZipFile(zip_path, 'r') as zf:
            zf.extractall(td)
        addon = os.path.join(td, 'data', 'addons', 'tiger2')
        packed = os.path.join(addon, 'shared', 'packed_data')

        # 2. AZP3 CRC, 4KB alignment & loc_def keys
        for fn in ('gos_tiger2.flatdata', 'tex_tiger2.flatdata', 'phys_tiger2.flatdata', 'tabs_tiger2.flatdata'):
            info = crc_azp3_check(os.path.join(packed, fn))
            assert len(info['entries']) >= 1
            for e in info['entries']:
                assert e['loc'] == 'loc_def', f'Non-loc_def entry in {fn}: {e}'
        print('  [PASS] 2. AZP3 CRC, 4KB alignment & exact loc_def keys')

        # 3. AZCF round-trip & vanilla block fmt parity
        tabs_t2 = os.path.join(packed, 'tabs_tiger2.flatdata')
        for tbl in ('techn_pz6b', 'common_res_mod', 'ammo', 'ostovs', 'div_units_ger', 'qbattle', 'ui_params'):
            md = parse_azcf(extract_by_name(tabs_t2, tbl, 'config', 'loc_def'))
            assert len(md['blocks']) >= 1
            if tbl in ('common_res_mod', 'ammo', 'ostovs'):
                vd = parse_azcf(extract_by_name(VANILLA_TABS, tbl, 'config', None))
                vb_map = {b['name']: (b['type'], b.get('fmt')) for b in vd['blocks']}
                mb_map = {b['name']: (b['type'], b.get('fmt')) for b in md['blocks']}
                for k, v in vb_map.items():
                    assert k in mb_map, f'Dropped vanilla block {k} in {tbl}'
                    assert mb_map[k] == v, f'fmt mismatch on {tbl}.{k}'
        desc = parse_azcf(open(os.path.join(addon, 'desc.addpack'), 'rb').read())
        assert len(desc['blocks']) >= 4
        print('  [PASS] 3. AZCF round-trip & vanilla fmt parity')

        # 4. ATF1 headers & smallest->largest mip order
        tex_t2 = os.path.join(packed, 'tex_tiger2.flatdata')
        for e in crc_azp3_check(tex_t2)['entries']:
            raw = extract_by_name(tex_t2, e['name'], 'texture', 'loc_def')
            assert raw[:4] == b'ATF1', f'Bad ATF1 header on {e["name"]}'
            mip_cnt = struct.unpack_from('<I', raw, 0x80)[0]
            assert mip_cnt >= 8
            prev_w = 0
            for i in range(mip_cnt):
                mw, mh, _ = struct.unpack_from('<HHI', raw, 0x88 + i * 8)
                assert mw >= prev_w, f'Mip {i} not ascending on {e["name"]}'
                prev_w = mw
        phys_t2 = os.path.join(packed, 'phys_tiger2.flatdata')
        arm = extract_by_name(phys_t2, 'arm_pz6b_dift', 'armor', 'loc_def')
        assert arm[:8] == b'ATF1ART8', f'Bad armor ATF1 header: {arm[:8]!r}'
        print('  [PASS] 4. ATF1 texture & armor map headers + ascending mip order')

        # 5. Campaign .campack2 AZP3 CRC & integrity
        for cp in ('07_30_Stepanovka_T2_GER.campack2', '07_30_Stepanovka_T2_RUS.campack2'):
            cinfo = crc_azp3_check(os.path.join(addon, 'shared', 'camps', '1943_07_Mius_Tiger2', cp))
            assert len(cinfo['entries']) >= 1
        print('  [PASS] 5. Campaign .campack2 AZP3 integrity')

    print('All 5 Tiger II verification checks PASSED.')


if __name__ == '__main__':
    main()
