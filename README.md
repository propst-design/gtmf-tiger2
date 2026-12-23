# Graviteam Tactics: Mius-Front — Tiger II (Pz.Kpfw. VI Ausf. B) Mod

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE) ![Status: Early WIP](https://img.shields.io/badge/Status-Early%20WIP-orange.svg)

> [!WARNING]
> **Early Work-in-Progress (WIP):** This mod is in active early development. Expect rough edges, bugs, and frequent changes as features are tested and refined. Please back up any important campaign saves before use and report issues on the [Issues](https://github.com/propst-design/gtmf-tiger2/issues) page.

Adds a playable, historically modeled **Pz.Kpfw. VI Ausf. B "Tiger II" (Königstiger)** heavy tank to **Graviteam Tactics: Mius-Front**, with custom 3D mesh (`AZG2`), animated crew hatches & unbuttoned crew turnout rigging, 7-periscope Henschel commander cupola, custom Henschel armor/ballistics/KwK 43 88mm L/71 gun & Maybach HL230 P30 physics (`TD1` / `AZCF`), 800mm combat tracks, 3D-baked multi-season camo textures, and full localization.

Compatible with **Single-Player**, **[gtmf-coop](https://github.com/propst-design/gtmf-coop)** (when installed on both Host and Client), and **[gtmf-trench-dig](https://github.com/propst-design/gtmf-trench-dig)**!

---

## Where to Play It
- **Encyclopedia**: Full technical card, armor viewer, and 3D model under Germany (`Pz VI ausf.B "Tiger II"`).
- **Quick Battle**: Selectable under Germany as **`Heavy tank coy (Tiger II)`** in **Summer/Autumn 1943** (and any 1944–1945 custom maps). Does not bleed into 1941–1942 or Cold War Quick Battles.
- **Campaign (Standalone What-If Operation)**: Adds a separate **`Mius-Front (Tiger II What-If)`** chapter (`Stepanovka (Tiger II)`, playable from both **German** and **Soviet** sides) where 8./2 TR SS *"Das Reich"* fields **6 Tiger IIs** alongside 9./3 TR SS *"Totenkopf"*'s Tiger Is. All vanilla historical 1943 operations remain **100% untouched**.

## Balance & Logistics (`v0.1.1`)
Calibrated against vanilla Mius-Front benchmarks (Pz.IV G `750`, Panther D `800`, Tiger I `1100`, Cold War T-64B1 `1300`):
- **Point Cost**: `1500` (line) / `1550` (platoon cmd) / `1600` (company cmd) — a 3-tank Tiger II platoon (`4,550` pts) matches a 4-tank Tiger I platoon (`4,450` pts).
- **QB Platoon Composition**: Command section (`2` tanks, cap `2`) & Heavy Tank Platoon (`3` tanks, cap `3`).
- **Operational Supply Weight**: `[4.5, 4.5]` fuel & ammo (heavier drain than Tiger I's `[4.0, 4.0]`).
- **Scarcity / AI Auto-Pick Tier**: `0.1` (rarest vanilla heavy/elite tier).
- **Engine Fuel & Field Repair**: Normalized GTMF fuel scale `300 / 275` (~9% shorter endurance than Tiger I/Panther's `300 / 250`) and `35s` track/running-gear field repair time (vs. Tiger I's `30s`).

---

## Install (Ready-to-Play Release)
1. Download **`gtmf-tiger2-v0.2.3.zip`** from the [Releases](../../releases) page (or install in 1 click via **GTMF Mod Manager**).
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

---

## Credits

**3D model:** Based on ["Tank Tiger 2"](https://sketchfab.com/3d-models/tank-tiger-2-f23650309a294143a7811737ca314219) by [panzer](https://sketchfab.com/maximus0075550), licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Modified: converted to the game's format, with reworked geometry, rigging and textures. The author has not endorsed this mod.

See [CREDITS.txt](CREDITS.txt), which also ships inside the release zip.

## License

The source code, build/conversion tools, and installer in this repository are open source under the [MIT License](LICENSE). The MIT License does not cover the 3D model, which is under CC BY 4.0 (see [Credits](#credits)), or any Graviteam game content.

The release contains modified versions of Graviteam's own Stepanovka campaign files, data tables and English text, plus an unchanged campaign picture. That content belongs to Graviteam, and this mod grants no rights to reuse it. See [CREDITS.txt](CREDITS.txt) for the full list.

Community mod, not affiliated with or endorsed by Graviteam.
