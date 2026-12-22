"""Package a clean Tiger II release zip with gtmf_mod.json manifest for both manual install and GTMF Mod Manager."""
import json
import os
import sys
import zipfile


def package_release(version_tag: str, addon_dir: str = 'data/addons/tiger2') -> str:
    if not version_tag.startswith('v'):
        version_tag = 'v' + version_tag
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
                arc = full.replace('\\', '/')
                zf.write(full, arc)
        zf.write('tiger2_mod/install_tiger2.bat', 'install_tiger2.bat')
        zf.write('tiger2_mod/installer/install_tiger2.exe', 'install_tiger2.exe')
        zf.write('tiger2_mod/uninstall_tiger2.bat', 'uninstall_tiger2.bat')
        zf.write('tiger2_mod/README.md', 'README_TIGER2.md')

    print(f'Packaged {zip_path} ({os.path.getsize(zip_path):,} bytes)')
    return zip_path


if __name__ == '__main__':
    if len(sys.argv) < 2:
        print('Usage: package_release.py vX.Y.Z [addon_dir]')
        sys.exit(1)
    package_release(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else 'data/addons/tiger2')
