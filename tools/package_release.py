"""Package a clean Tiger II release zip with gtmf_mod.json manifest for both manual install and GTMF Mod Manager."""
import json
import os
import sys
import zipfile

REQUIRED_ADDON_FILES = [
    'desc.addpack',
    'shared/packed_data/gos_tiger2.flatdata',
    'shared/packed_data/tex_tiger2.flatdata',
    'shared/packed_data/phys_tiger2.flatdata',
    'shared/packed_data/tabs_tiger2.flatdata',
    'loc_eng/packed_data/text_loc.flatdata',
    'loc_eng/text/99_tiger2.textpack',
    'shared/text/99_tiger2.textpack',
    'shared/camps/1943_07_Mius_Tiger2/07_30_Stepanovka_T2_GER.campack2',
    'shared/camps/1943_07_Mius_Tiger2/07_30_Stepanovka_T2_RUS.campack2',
]


def package_release(version_tag: str, addon_dir: str = 'data/addons/tiger2') -> str:
    if not version_tag.startswith('v'):
        version_tag = 'v' + version_tag
    if not os.path.isdir(addon_dir):
        raise FileNotFoundError(f"Addon directory not found: {addon_dir}")
    for rel in REQUIRED_ADDON_FILES:
        fp = os.path.join(addon_dir, rel)
        if not os.path.isfile(fp) or os.path.getsize(fp) == 0:
            raise RuntimeError(f"Missing or empty required addon file: {fp}")

    credits_path = 'tiger2_mod/CREDITS.txt'  # CC BY 4.0 model attribution: must ship in every release
    if not os.path.isfile(credits_path) or os.path.getsize(credits_path) == 0:
        raise RuntimeError(f"Missing or empty required credits file: {credits_path}")

    zip_path = os.path.join('tiger2_mod', f'gtmf-tiger2-{version_tag}.zip')
    if os.path.exists(zip_path):
        os.remove(zip_path)

    manifest = {
        'id': 'tiger2',
        'name': 'Tiger II (Pz.Kpfw. VI Ausf. B) Mod',
        'author': 'propst-design',
        'version': version_tag,
        'addon_folder': 'tiger2',
    }

    with zipfile.ZipFile(zip_path, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        zf.writestr('gtmf_mod.json', json.dumps(manifest, indent=2) + '\n')
        for root, _, files in os.walk(addon_dir):
            for fn in sorted(files):
                full = os.path.join(root, fn)
                rel = os.path.relpath(full, addon_dir).replace('\\', '/')
                arc = f'data/addons/tiger2/{rel}'
                zf.write(full, arc)
        # Inside the addon folder: Mod Manager would treat a top-level CREDITS.txt as a loose game file
        zf.write(credits_path, 'data/addons/tiger2/CREDITS.txt')
        zf.write('tiger2_mod/install_tiger2.bat', 'install_tiger2.bat')
        zf.write('tiger2_mod/installer/install_tiger2.exe', 'install_tiger2.exe')
        zf.write('tiger2_mod/uninstall_tiger2.bat', 'uninstall_tiger2.bat')
        zf.write('tiger2_mod/README.md', 'README_TIGER2.md')

    sz = os.path.getsize(zip_path)
    assert sz > 20_000_000, f"Release zip suspiciously small ({sz} bytes)!"
    print(f'Packaged {zip_path} ({sz:,} bytes)')
    return zip_path


if __name__ == '__main__':
    if len(sys.argv) < 2:
        print('Usage: package_release.py vX.Y.Z [addon_dir]')
        sys.exit(1)
    package_release(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else 'data/addons/tiger2')
