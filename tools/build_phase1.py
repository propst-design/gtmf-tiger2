"""Phase 1 builder: Register standalone Tiger II (pz6b) + 8.8cm KwK 43 L/71 in data/addons/tiger2/
Uses vanilla pz6h1 mesh & armor map temporarily to verify 100% clean TD1 cfgpack fallback,
Encyclopedia entry, and Quick Battle unit registration before swapping in custom TIGR_2.obj geometry.
"""
import os, sys, json, copy, shutil, struct
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from azp3 import crc_azp3_check, extract_by_name, write_azp3
from azcf import parse_azcf, write_azcf
from aztx import parse_aztx, write_aztx

MOD_DIR = 'data/addons/tiger2'
BACKUP_PATHS = 'tiger2_mod/backup/paths.cfgpack.orig'

def td1_json_to_azcf(veh_id: str, veh_data: dict, schema: dict) -> bytes:
    """Convert a decompiled/edited TD1 vehicle JSON into an AZCF cfgpack readable by TD1 fallback."""
    prop_types = {p['name']: p['type'] for p in schema['props']}
    blocks = []

    # Block 0: root
    blocks.append({'idx': 0, 'name': '', 'type': 0, 'ncols': 0, 'nrows': 0, 'fmt': '', 'children': [1]})

    # Block 1: vehicle root (<veh_id>)
    veh_children = []
    blocks.append({'idx': 1, 'name': veh_id, 'type': 1, 'ncols': 0, 'nrows': 0, 'fmt': '', 'children': veh_children, 'kv': []})

    # Block 2: props (type=1 KV)
    kv = []
    for k, v in veh_data['props'].items():
        t = prop_types[k]
        kv.append((k, t, v))
    props_idx = len(blocks)
    veh_children.append(props_idx)
    blocks.append({'idx': props_idx, 'name': 'props', 'type': 1, 'ncols': 1, 'nrows': len(kv), 'fmt': ''.join(c for _, c, _ in kv), 'children': [], 'kv': kv})

    # Sub-tables (type=2 tables)
    for tname, tinfo in veh_data['tables'].items():
        tidx = len(blocks)
        veh_children.append(tidx)
        rows = tinfo['rows']
        fmt = tinfo['fmt']
        blocks.append({
            'idx': tidx, 'name': tname, 'type': 2,
            'ncols': len(fmt), 'nrows': len(rows), 'fmt': fmt,
            'children': [], 'rows': rows,
        })

    return write_azcf({'name': f'techn_{veh_id}', 'blocks': blocks})

def build_desc_addpack() -> bytes:
    orig = parse_azcf(open('data/addons/op_victory/desc.addpack', 'rb').read())
    # Update KV in blk 1, 2, 3
    b1 = orig['blocks'][1]
    kv1 = []
    for k, ch, v in b1['kv']:
        if k == 'path': v = 'tiger2'
        elif k == 'authors': v = 'Custom Mod'
        elif k == 'version': v = 100
        kv1.append((k, ch, v))
    b1['kv'] = kv1
    orig['name'] = 'tiger2_desc'
    orig['blocks'][2]['kv'] = [('desc', 's', 'Tiger II (Pz.Kpfw. VI Ausf. B) Mod')]
    orig['blocks'][3]['kv'] = [('desc', 's', 'Tiger II (Pz.Kpfw. VI Ausf. B) Mod')]
    return write_azcf(orig)

def build_techn_pz6b(use_custom_assets=False) -> bytes:
    schema = json.load(open('tiger2_mod/work/td1_schema.json', 'r', encoding='utf-8'))
    veh = json.load(open('tiger2_mod/work/pz6h1_td1.json', 'r', encoding='utf-8'))
    veh['id'] = 'pz6b'
    p = veh['props']
    p['name'] = 'ui_pz6_b'
    p['mesh'] = 'pz6b' if use_custom_assets else 'pz6h1'
    p['ostov_type'] = 'tabs\\ostovs.cfgpack, pz6_ostov*'
    p['mass'] = 69800.0
    p['j'] = [210000.0, 210000.0, 140000.0, 0.0]
    p['engine_pow'] = 700.0
    p['max_w'] = 3000.0
    p['fuel_tank'] = 300.0
    p['fuel_rash'] = 275.0
    p['pill_rep_time'] = 35.0
    p['arm'] = [185.0, 80.0, 80.0, 40.0]
    p['arm_week'] = [100.0, 80.0, 80.0, 40.0]
    p['armor_thick'] = 185.0 if use_custom_assets else 150.0
    p['armor_map'] = 'arm_pz6b_dift' if use_custom_assets else 'arm_pz6h1_dift'
    p['armor_qual'] = 0.90  # Late-war German rolled steel
    p['armor_frail'] = 0.55
    p['armor_str'] = 2400.0

    # Replace KWK36 -> KWK43 and 88L56 shells -> 88L71 shells and tzf9b -> tzf9d
    for r in veh['tables']['weapons']['rows']:
        if r[1] == 'KWK36':
            r[1] = 'KWK43'
    shell_map = {
        '88L56_PZGR_39': ('88L71_PZGR_39_43', 42),
        '88L56_PZGR_40': ('88L71_PZGR_40_43', 4),
        '88L56_SPRGR_34': ('88L71_SPRGR_43', 38),
        '88L56_GR_39HLB': None,
    }
    new_shells = []
    for r in veh['tables']['shells']['rows']:
        if r[0] in shell_map:
            m = shell_map[r[0]]
            if m is not None:
                new_shells.append([m[0], m[1]])
        else:
            new_shells.append(r)
    veh['tables']['shells']['rows'] = new_shells

    for r in veh['tables']['sights']['rows']:
        if r[1] == 'tzf9b':
            r[1] = 'tzf9d'

    return td1_json_to_azcf('pz6b', veh, schema)

def build_common_res_mod() -> bytes:
    crm = parse_azcf(extract_by_name('data/common/shared/packed_data/tabs.flatdata', 'common_res_mod'))
    # 1. Add KWK43 weapon cloned from KWK36
    wb = next(b for b in crm['blocks'] if b['name'] == 'weapons')
    if not any(r[0] == 'KWK43' for r in wb['rows']):
        kwk36 = copy.deepcopy(next(r for r in wb['rows'] if r[0] == 'KWK36'))
        kwk36[0] = 'KWK43'
        kwk36[13] = 6.5      # reload rate / ROF slightly slower for long 88 rounds
        kwk36[20] = 'gun_kwk43'
        kwk36[24] = '88L71'
        kwk36[28] = [30.0, 30.0, 220.0, 0.0]
        wb['rows'].append(kwk36)

    # 2. Add 88L71 shells cloned from 88L56 shells
    sb = next(b for b in crm['blocks'] if b['name'] == 'shells')
    def add_shell(src_name, new_name, loc_key, vel, mass, pen_k):
        if any(r[0] == new_name for r in sb['rows']): return
        sh = copy.deepcopy(next(r for r in sb['rows'] if r[0] == src_name))
        sh[0] = new_name
        sh[3] = '88L71'
        sh[4] = [vel, 0.0, 0.0, 0.0]
        sh[6] = pen_k
        sh[12] = mass
        sh[21] = loc_key
        sb['rows'].append(sh)

    # Historical KwK 43 L/71 ballistics:
    # PzGr.39/43 APCBC: 1000 m/s, 10.2 kg, ~202mm @ 100m
    add_shell('88L56_PZGR_39', '88L71_PZGR_39_43', 'sh_kwk43_pzgr_39_43', 1000.0, 10.2, 0.785)
    # PzGr.40/43 APCR: 1130 m/s, 7.3 kg, ~237mm @ 100m
    add_shell('88L56_PZGR_40', '88L71_PZGR_40_43', 'sh_kwk43_pzgr_40_43', 1130.0, 7.3, 0.495)
    # SprGr.43 HE: 750 m/s, 9.4 kg
    add_shell('88L56_SPRGR_34', '88L71_SPRGR_43', 'sh_kwk43_sprgr_43', 750.0, 9.4, 0.30)

    # 3. Add TZF 9d sight cloned from tzf9b (2.5x / 5.0x magnification)
    sigb = next(b for b in crm['blocks'] if b['name'] == 'sights')
    if not any(r[0] == 'tzf9d' for r in sigb['rows']):
        tzf = copy.deepcopy(next(r for r in sigb['rows'] if r[0] == 'tzf9b'))
        tzf[0] = 'tzf9d'
        tzf[1] = [28.0, 14.0, 0.0, 0.0]
        tzf[2] = [2.5, 5.0, 0.0, 0.0]
        sigb['rows'].append(tzf)

    return write_azcf(crm)

def build_ammo() -> bytes:
    doc = parse_azcf(extract_by_name('data/common/shared/packed_data/tabs.flatdata', 'ammo'))
    if not any(b['name'] == 'pz6b' for b in doc['blocks']):
        parent_idx = len(doc['blocks'])
        child_idx = parent_idx + 1
        doc['blocks'][0]['children'].append(parent_idx)
        doc['blocks'].append({
            'idx': parent_idx, 'name': 'pz6b', 'type': 1,
            'ncols': 0, 'nrows': 0, 'fmt': '', 'children': [child_idx], 'kv': []
        })
        doc['blocks'].append({
            'idx': child_idx, 'name': 'default', 'type': 2,
            'ncols': 2, 'nrows': 7, 'fmt': 'sa', 'children': [],
            'rows': [
                ['88L71_PZGR_39_43', [42, 50, 42, 50]],
                ['88L71_PZGR_40_43', [4, 8, 4, 8]],
                ['88L71_SPRGR_43', [38, 26, 38, 26]],
                ['792_AP', [2900, 2900, 2900, 2900]],
                ['792_SMK_98', [2950, 2950, 2950, 2950]],
                ['SMK_MT', [6, 6, 6, 6]],
                ['SMK_MTB', [6, 6, 6, 6]],
            ]
        })
    return write_azcf(doc)

def build_div_units_ger() -> bytes:
    doc = parse_azcf(extract_by_name('data/common/shared/packed_data/tabs_oprum.flatdata', 'div_units_ger'))
    ub = next(b for b in doc['blocks'] if b['name'] == 'units')
    if not any(r[0] == 'weru_pz6b' for r in ub['rows']):
        u = copy.deepcopy(next(r for r in ub['rows'] if r[0] == 'weru_pz6h1'))
        u[0] = 'weru_pz6b'
        u[1] = 'ui_pz6_b'
        u[3] = 'tabs\\techn_pz6b.cfgpack'
        u[4] = 'pz6b'
        ub['rows'].append(u)

    sb = next(b for b in doc['blocks'] if b['name'] == 'squads')
    for src, dst, pts in [
        ('wer_pz6h1',      'wer_pz6b',      1500),
        ('wer_pz6h1_com',  'wer_pz6b_com',  1550),
        ('wer_pz6h1_ccom', 'wer_pz6b_ccom', 1600),
    ]:
        if not any(r[0] == dst for r in sb['rows']):
            sq = copy.deepcopy(next(r for r in sb['rows'] if r[0] == src))
            sq[0] = dst
            # Late-war availability window (BCD 1943-07-01 .. 1945-05-01):
            # keeps 1941-42 & Cold War QBs clean while playable in Summer/Autumn 1943 QB rosters & 1944-45 custom ops
            sq[13] = 0x19430701
            sq[14] = 0x19450501
            # Points cost calibrated to vanilla curve (Pz.IV G=750, Panther D=800, Tiger I=1100, T-64B1=1300)
            # 3-tank Tiger II platoon (4,550 pts) ~= 4-tank Tiger I platoon (4,450 pts)
            sq[8] = [pts, sq[8][1], sq[8][2], sq[8][3]]
            # Operational fuel & ammo supply weight (Tiger I=[4.0, 4.0], vanilla max fuel=4.0 / max ammo=5.0)
            sq[12] = [4.5, 4.5, 0.0, 0.0]
            # Rarest availability / AI auto-pick multiplier (0.1 matches T-64B1 & Tiger I company cmd)
            sq[16] = [0.1, 0.0, 0.0, 0.0]
            sq[18] = 'weru_pz6b'
            sb['rows'].append(sq)
    return write_azcf(doc)

def build_qbattle() -> bytes:
    doc = parse_azcf(extract_by_name('data/common/shared/packed_data/tabs_oprum.flatdata', 'qbattle'))
    if not any(b['name'] == 'p_wer_spz_coy_44_pz6b' for b in doc['blocks']):
        # Add company reserve pool under reserves (block 4)
        reserves = next(b for b in doc['blocks'] if b['name'] == 'reserves')
        coy_idx = len(doc['blocks'])
        coy_pool_idx = coy_idx + 1
        reserves['children'].append(coy_idx)
        doc['blocks'].append({
            'idx': coy_idx, 'name': 'p_wer_spz_coy_44_pz6b', 'type': 1,
            'ncols': 1, 'nrows': 11, 'fmt': 'ussssssuuuu', 'children': [coy_pool_idx],
            'kv': [
                ('code', 'u', 199),
                ('name', 's', 'qb_wer_spz_coy_44_pz6b'),
                ('sold_fams', 's', 'sn_ger_fams'),
                ('sold_names', 's', 'sn_ger_nams'),
                ('marks_name', 's', 'wer_marks_lah_pzgr_ss'),
                ('div_sprite', 's', 'div_ghtank'),
                ('div_sprite_op', 's', 'divh_coy'),
                ('side', 'u', 5391687),
                ('wei', 'u', 5000),
                ('beg_date', 'u', 0x19430701),
                ('end_date', 'u', 0x19450501),
            ]
        })
        doc['blocks'].append({
            'idx': coy_pool_idx, 'name': 'pool', 'type': 2,
            'ncols': 4, 'nrows': 1, 'fmt': 'suus', 'children': [],
            'rows': [['wer_squad_sup_mot', 1, 0, '']]
        })

        # Add command (2 tanks) & heavy tank platoon (3 tanks) under act_platoons
        act = next(b for b in doc['blocks'] if b['name'] == 'act_platoons')
        for pname, code, loc_nm, spr, max_sq, ptype, uid, rows in [
            ('wer_pz6b_coy_com', 288, 'qbp_wer_pz6b_com', 'plu_tankcmd', 2, 1129140035, 4499001,
             [['wer_pz6b_ccom', 1, ''], ['wer_pz6b', 1, '']]),
            ('wer_pz6b_coy_plat', 289, 'qbp_wer_pz6b_plat', 'pl_tiger', 3, 5395539, 4499002,
             [['wer_pz6b_com', 1, ''], ['wer_pz6b', 2, '']]),
        ]:
            pi = len(doc['blocks'])
            ppi = pi + 1
            act['children'].append(pi)
            doc['blocks'].append({
                'idx': pi, 'name': pname, 'type': 1,
                'ncols': 1, 'nrows': 8, 'fmt': 'ussuusub'[:0] + 'ussuusuu', 'children': [ppi],
                'kv': [
                    ('code', 'u', code),
                    ('name', 's', loc_nm),
                    ('str_sprite', 's', spr),
                    ('max_squads', 'u', max_sq),
                    ('mobility', 'u', 4999504),
                    ('pool', 's', 'p_wer_spz_coy_44_pz6b'),
                    ('type', 'u', ptype),
                    ('uid', 'u', uid),
                ]
            })
            doc['blocks'].append({
                'idx': ppi, 'name': 'pool', 'type': 2,
                'ncols': 3, 'nrows': len(rows), 'fmt': 'sus', 'children': [],
                'rows': rows,
            })
    return write_azcf(doc)

def build_ui_params(use_custom_assets=False) -> bytes:
    doc = parse_azcf(extract_by_name('data/common/shared/packed_data/tabs_oprum.flatdata', 'ui_params'))
    tb = next(b for b in doc['blocks'] if b['name'] == 'techns')
    if not any(r[0] == 'pz6b' for r in tb['rows']):
        t = copy.deepcopy(next(r for r in tb['rows'] if r[0] == 'pz6e'))
        t[0] = 'pz6b'
        t[1] = 'ui_pz6_b'
        t[2] = [100.0, 80.0, 80.0, 40.0]   # Lower hull front/side/rear/bottom
        t[3] = [150.0, 80.0, 80.0, 40.0]   # Upper hull front/side/rear/roof
        t[4] = [185.0, 80.0, 80.0, 40.0]   # Turret front/side/rear/roof
        t[6] = [-50.0, 0.0, -30.0, 0.0]    # Lower hull slopes
        t[7] = [50.0, 25.0, -30.0, 0.0]    # Upper hull slopes
        t[8] = [9.0, 21.0, 21.0, 0.0]      # Turret slopes
        t[10] = 'pz6b' if use_custom_assets else 'pz6h1'
        t[13] = 69.8                        # Mass in tonnes
        t[14] = [1944, 1945, 1944, 489]     # Years & built count
        t[16] = [10286, 3755, 3090, 495]    # Dimensions mm
        t[19] = 'KWK43'
        t[20] = [-8.0, 15.0, -180.0, 180.0]
        t[24] = [84, 5850, 0, 0]            # Ammo capacity
        t[25] = 'sight_tzf9d'
        t[27] = 'engine_hl230_p30'
        t[28] = [8, 4, 0, 0]                # 8 fwd / 4 rev
        t[29] = [700, 170, 120, 860]        # 700 hp, 170 km road, 120 km offroad, 860 L
        t[30] = [41, 17, 800, 0]            # 41 km/h road, 17 offroad, 800 mm tracks
        t[37] = 'enci_pz6b'
        t[41] = 'tabs\\techn_pz6b.cfgpack'
        t[42] = 'pz6b'
        tb['rows'].append(t)

    mb = next(b for b in doc['blocks'] if b['name'] == 'managed')
    if not any(r[0] == 'pz6b' for r in mb['rows']):
        m = copy.deepcopy(next(r for r in mb['rows'] if r[0] == 'pz6e'))
        m[0] = 'pz6b'
        mb['rows'].append(m)
    return write_azcf(doc)

def build_text_loc() -> bytes:
    src_fp = 'data/common/loc_eng/packed_data/text_loc.flatdata'
    info = crc_azp3_check(src_fp)
    items = []
    additions = {
        '00_loc_kit_weaps': [
            ('ui_pz6_b', ['Pz VI ausf.B "Tiger II"', 'PzVIB']),
            ('gun_kwk43', ['8.8 cm KwK 43 L71']),
            ('sh_kwk43_pzgr_39_43', ['8.8 cm PzGr.39/43', 'PzGr.39/43', 'APCBC']),
            ('sh_kwk43_pzgr_40_43', ['8.8 cm PzGr.40/43', 'PzGr.40/43', 'APCR']),
            ('sh_kwk43_sprgr_43', ['8.8 cm SprGr.43', 'SprGr.43', 'HE']),
            ('sight_tzf9d', ['T.Z.F. 9d']),
        ],
        '01_loc_kit_units': [
            ('wer_pz6b', ['Heavy tank Tiger II']),
            ('wer_pz6b_com', ['Heavy tank Tiger II (platoon cmd)']),
            ('wer_pz6b_ccom', ['Heavy tank Tiger II (company cmd)']),
        ],
        '02_loc_qbattle': [
            ('qb_wer_spz_coy_44_pz6b', ['Heavy tank coy (Tiger II)\n\x05s.Pz.Abt. (1944)']),
            ('qbp_wer_pz6b_com', ['Tiger II coy\nCommand']),
            ('qbp_wer_pz6b_plat', ['Tiger II coy\nHeavy tank platoon']),
        ],
        '28_loc_encycl': [
            ('enci_pz6b', ['Panzerkampfwagen VI Ausf. B "Tiger II" (Henschel turret). Late-war German 69.8-ton heavy tank armed with the 8.8 cm KwK 43 L/71 cannon and 150-185 mm sloped frontal armor.']),
        ],
    }
    for e in info['entries']:
        raw = extract_by_name(src_fp, e['name'], typ=e['type'], loc=e['loc'])
        if e['name'] in additions:
            tx = parse_aztx(raw)
            existing = {k for k, _ in tx['entries']}
            for k, v in additions[e['name']]:
                if k not in existing:
                    tx['entries'].append((k, v))
            raw = write_aztx(tx)
        items.append((e['name'], e['type'], e['loc'], raw))
    out_fp = f'{MOD_DIR}/loc_eng/packed_data/text_loc.flatdata'
    write_azp3(out_fp, items)
    return out_fp

def register_in_paths_cfgpack():
    os.makedirs(os.path.dirname(BACKUP_PATHS), exist_ok=True)
    if not os.path.exists(BACKUP_PATHS):
        shutil.copy2('data/paths.cfgpack', BACKUP_PATHS)
        print(f"Backed up vanilla data/paths.cfgpack -> {BACKUP_PATHS}")
    doc = parse_azcf(open(BACKUP_PATHS, 'rb').read())
    objman = doc['blocks'][1]
    rows = [r for r in objman['rows'] if r[0] != 'data\\addons\\tiger2']
    # Insert at top with priority 5 so it overrides vanilla data/common and addons
    rows.insert(0, ['data\\addons\\tiger2', 5])
    objman['rows'] = rows
    with open('data/paths.cfgpack', 'wb') as f:
        f.write(write_azcf(doc))
    print("Registered data\\addons\\tiger2 (priority 5) in data/paths.cfgpack")

def main():
    os.makedirs(f'{MOD_DIR}/shared/packed_data', exist_ok=True)
    os.makedirs(f'{MOD_DIR}/loc_eng/packed_data', exist_ok=True)

    with open(f'{MOD_DIR}/desc.addpack', 'wb') as f:
        f.write(build_desc_addpack())

    tabs_items = [
        ('techn_pz6b',     'config', 'loc_def', build_techn_pz6b(use_custom_assets=False)),
        ('common_res_mod', 'config', 'loc_def', build_common_res_mod()),
        ('ammo',           'config', 'loc_def', build_ammo()),
        ('div_units_ger',  'config', 'loc_def', build_div_units_ger()),
        ('qbattle',        'config', 'loc_def', build_qbattle()),
        ('ui_params',      'config', 'loc_def', build_ui_params(use_custom_assets=False)),
    ]
    write_azp3(f'{MOD_DIR}/shared/packed_data/tabs_tiger2.flatdata', tabs_items)
    print(f"Wrote {MOD_DIR}/shared/packed_data/tabs_tiger2.flatdata ({len(tabs_items)} configs)")

    tx_out = build_text_loc()
    print(f"Wrote {tx_out}")

    register_in_paths_cfgpack()

    # Also write an easy 1-click uninstall script
    with open('tiger2_mod/uninstall.bat', 'w') as f:
        f.write('@echo off\ncopy /Y "tiger2_mod\\backup\\paths.cfgpack.orig" "data\\paths.cfgpack"\nrmdir /S /Q "data\\addons\\tiger2"\necho Tiger II mod uninstalled cleanly.\n')
    print("Phase 1 build complete!")

if __name__ == '__main__':
    main()
