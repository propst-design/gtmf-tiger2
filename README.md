# Graviteam Tactics: Mius-Front — Tiger II (Pz.Kpfw. VI Ausf. B) Mod

Adds a playable, historically modeled **Pz.Kpfw. VI Ausf. B "Tiger II" (Königstiger)** heavy tank to **Graviteam Tactics: Mius-Front** (Encyclopedia & Quick Battle), with custom 3D mesh (`AZG2`), custom armor/ballistics/KwK 43 88mm L/71 gun & Maybach HL230 P30 physics (`TD1` / `AZCF`), 800mm combat tracks, custom diffuse/normal/wreck textures, and full localization.

Compatible with **Single-Player**, **[gtmf-coop](https://github.com/propst-design/gtmf-coop)** (when installed on both Host and Client), and **[gtmf-trench-dig](https://github.com/propst-design/gtmf-trench-dig)**!

---

## Install (Ready-to-Play Release)
1. Download **`gtmf-tiger2-v0.1.0.zip`** from the [Releases](../../releases) page.
2. Extract its contents directly into your **`Graviteam Tactics Mius-Front`** game folder (so `data\addons\tiger2\` and `install_tiger2.bat` sit next to `starter_x64.exe`).
3. Double-click **`install_tiger2.bat`** (safely registers `data\addons\tiger2` in your `data\paths.cfgpack` while preserving **100% of your existing DLCs** and saving a backup `data\paths.cfgpack.tiger2_bak`).
4. Launch **Graviteam Tactics: Mius-Front** from Steam!

## Co-op Compatibility
Pure native GRAVITECH3 data addon (zero custom DLLs), so it is **100% deterministic in Co-op lockstep** when both Host and Client install `gtmf-tiger2`.

## Uninstall
Double-click **`uninstall_tiger2.bat`** — cleanly unregisters `data\addons\tiger2` from `data\paths.cfgpack` (preserving all other DLCs) and removes `data\addons\tiger2\`.

## Building from Source
- **Native Installer**: `cd installer && build_installer.bat` (builds standalone `install_tiger2.exe` with VS 2019+ x64 Build Tools).
- **Addon Assets**: `tools/` contains the full GRAVITECH3 binary format pipeline (`azp3.py`, `azcf.py`, `azg2.py`, `aztx.py`, `atf1.py`, `convert_tiger2.py`).
