"""ATF1 texture (DXT1 / DXT5) and armor map (ART8) encoder for GRAVITECH3 v6.02."""
import os, struct, subprocess
import numpy as np
from PIL import Image

TEXCONV = os.path.abspath('tiger2_mod/tools/texconv.exe')

def dds_to_atf1(dds_path: str, fourcc: bytes) -> bytes:
    """Wrap a mipmapped DXT1/DXT5 DDS file into GRAVITECH3 ATF1 format (0x2000 header, mips smallest->largest)."""
    raw = open(dds_path, 'rb').read()
    assert raw[:4] == b'DDS ', f"Not DDS: {dds_path}"
    dwSize, dwFlags, height, width, pitch, depth, mip_cnt = struct.unpack_from('<7I', raw, 4)
    pf_fourcc = raw[84:88]
    assert pf_fourcc == fourcc, f"DDS fourcc {pf_fourcc!r} != expected {fourcc!r}"
    if mip_cnt == 0:
        mip_cnt = 1

    bpb = 8 if fourcc == b'DXT1' else 16
    # DDS stores mips largest -> smallest starting at offset 128
    dds_mips = []
    off = 128
    w, h = width, height
    for _ in range(mip_cnt):
        bw = max(1, (w + 3) // 4)
        bh = max(1, (h + 3) // 4)
        sz = bw * bh * bpb
        dds_mips.append((w, h, raw[off:off+sz]))
        off += sz
        w = max(1, w // 2)
        h = max(1, h // 2)

    # ATF1 stores mips smallest -> largest!
    atf_mips = list(reversed(dds_mips))
    payload = bytearray()
    mip_table = bytearray()
    for mw, mh, mdata in atf_mips:
        mip_table += struct.pack('<HHI', mw, mh, len(payload))
        payload += mdata

    total_sz = 0x2000 + len(payload)
    hdr = bytearray(0x2000)
    hdr[0:4] = b'ATF1'
    hdr[4:8] = fourcc
    struct.pack_into('<II', hdr, 8, total_sz, 1)
    struct.pack_into('<II', hdr, 0x80, len(atf_mips), 0)
    hdr[0x88:0x88 + len(mip_table)] = mip_table
    return bytes(hdr) + bytes(payload)

def png_to_atf1(png_path: str, out_dir: str, fourcc: bytes) -> bytes:
    """Use DirectXTex texconv.exe to generate a mipmapped DXT1/DXT5 DDS and wrap into ATF1."""
    os.makedirs(out_dir, exist_ok=True)
    fmt = 'DXT1' if fourcc == b'DXT1' else 'DXT5'
    cmd = [TEXCONV, '-f', fmt, '-m', '0', '-y', '-o', out_dir, png_path]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"texconv failed: {res.stdout}\n{res.stderr}")
    base = os.path.splitext(os.path.basename(png_path))[0]
    dds_path = os.path.join(out_dir, base + '.dds')
    return dds_to_atf1(dds_path, fourcc)

def encode_art8(thick_mm: np.ndarray, zone_id: np.ndarray, max_thick_mm: float) -> bytes:
    """Encode a 2D armor thickness (mm) + zone (0..3) array into GRAVITECH3 ATF1ART8 format.
    Verified from basic_physic.codelib 0x18002931d:
      - 4x4 block = 4 bytes: [v0: u8, v1: u8, mask: u16]
      - bit (sub_y*4 + sub_x) of mask selects v1 (1) vs v0 (0)
      - top 6 bits (val & 0xFC) = thickness fraction (0..252 -> 0..max_thick_mm)
      - bottom 2 bits (val & 0x03) = armor material zone (0..3)
    """
    h, w = thick_mm.shape
    assert h % 4 == 0 and w % 4 == 0
    # Quantize thickness to multiples of 4 in [0, 252]
    frac = np.clip(thick_mm / float(max_thick_mm), 0.0, 1.0)
    t_code = (np.round(frac * 63.0).astype(np.uint8) << 2) & 0xFC
    z_code = (zone_id.astype(np.uint8) & 0x03)
    pixels = t_code | z_code  # shape (h, w) uint8

    bh, bw = h // 4, w // 4
    blocks = pixels.reshape(bh, 4, bw, 4).transpose(0, 2, 1, 3).reshape(bh * bw, 16)
    out = bytearray(bh * bw * 4)
    for bi in range(bh * bw):
        blk = blocks[bi]
        v0 = int(blk.min())
        v1 = int(blk.max())
        if v0 == v1:
            mask = 0
        else:
            # Assign each pixel to whichever endpoint (v0 or v1) is closer
            mid = (v0 + v1) * 0.5
            mask = 0
            for k in range(16):
                if blk[k] > mid:
                    mask |= (1 << k)
        struct.pack_into('<BBH', out, bi * 4, v0, v1, mask)

    total_sz = 0x2000 + len(out)
    hdr = bytearray(0x2000)
    hdr[0:4] = b'ATF1'
    hdr[4:8] = b'ART8'
    struct.pack_into('<II', hdr, 8, total_sz, 1)
    struct.pack_into('<II', hdr, 0x80, 1, 0)
    struct.pack_into('<HHI', hdr, 0x88, w, h, 0)
    return bytes(hdr) + bytes(out)

def _gen_ambush_camo(h: int, w: int, seed: int = 43) -> tuple:
    """Generate an organic, non-repeating late-war German Hinterhalt-Tarnung (Ambush Camo) 2048x1536
    diffuse + subtle weathered steel micro-grain + roughness/metalness calibrated directly to BaseC.png's
    exact Dunkelgelb / Olivgrun / Rotbraun palette (zero Rorschach mirror symmetry, zero edge smears!)."""
    rng = np.random.default_rng(seed)

    def fbm_grid(gh, gw, octaves=(1, 2, 4, 8)):
        acc = np.zeros((h, w), dtype=np.float32)
        amp = 1.0
        tot = 0.0
        for mult in octaves:
            small = rng.random((max(2, gh * mult), max(2, gw * mult))).astype(np.float32)
            up = np.array(Image.fromarray((small * 255).astype(np.uint8)).resize((w, h), Image.BICUBIC), dtype=np.float32) / 255.0
            acc += up * amp
            tot += amp
            amp *= 0.48
        return acc / tot

    # Smooth organic camo bands matching the exact hue/value/saturation of BaseC.png!
    n1 = fbm_grid(5, 7, (1, 2, 4))
    n2 = fbm_grid(6, 8, (1, 2, 4))
    grime = fbm_grid(12, 16, (1, 2, 4, 8))
    fine  = rng.normal(0.0, 4.5, (h, w, 1)).astype(np.float32)

    # Exact paint colors sampled from BaseC.png clean Ambush Camo panel:
    c_gelb  = np.array([128.0, 114.0,  81.0], dtype=np.float32)  # weathered Dunkelgelb
    c_green = np.array([ 66.0,  68.0,  51.0], dtype=np.float32)  # weathered Olivgrun
    c_brown = np.array([ 79.0,  51.0,  37.0], dtype=np.float32)  # weathered Rotbraun

    # Softly feathered organic masks for the 3-tone camo
    m_brown = np.clip((n1 - 0.50) * 18.0, 0.0, 1.0)[..., None]
    m_green = np.clip((n2 - 0.46) * 18.0, 0.0, 1.0)[..., None]
    col = c_gelb * (1.0 - m_green) + c_green * m_green
    col = col * (1.0 - m_brown) + c_brown * m_brown

    # Authentic Hinterhalt-Tarnung ambush dots (Dunkelgelb dots on green/brown, dark dots on gelb!)
    from PIL import ImageDraw
    dot_gelb = Image.new('L', (w, h), 0)
    dot_dark = Image.new('L', (w, h), 0)
    dg = ImageDraw.Draw(dot_gelb)
    dd = ImageDraw.Draw(dot_dark)
    for _ in range(950):
        cx = int(rng.integers(12, w - 12))
        cy = int(rng.integers(12, h - 12))
        rx = int(rng.integers(5, 13))
        ry = int(rng.integers(5, 12))
        # Put light gelb dots on darker green/brown areas, dark green/brown dots on light gelb areas
        if m_brown[cy, cx, 0] > 0.45 or m_green[cy, cx, 0] > 0.45:
            dg.ellipse((cx - rx, cy - ry, cx + rx, cy + ry), fill=230)
        else:
            dd.ellipse((cx - rx, cy - ry, cx + rx, cy + ry), fill=220)
    from PIL import ImageFilter
    mg_dot = (np.array(dot_gelb.filter(ImageFilter.GaussianBlur(1.2)), dtype=np.float32) / 255.0)[..., None]
    md_dot = (np.array(dot_dark.filter(ImageFilter.GaussianBlur(1.2)), dtype=np.float32) / 255.0)[..., None]
    col = col * (1.0 - mg_dot) + (c_gelb * 1.08) * mg_dot
    col = col * (1.0 - md_dot) + (c_green * 0.85) * md_dot

    # Subtle weathering / soot / dirt variation & fine paint grain
    wear = (0.82 + 0.34 * grime)[..., None]
    col = np.clip(col * wear + fine, 18.0, 225.0).astype(np.uint8)

    # Matching subtle rolled-armor roughness & metalness
    rough = np.clip(175.0 + (grime - 0.5) * 65.0, 120.0, 235.0).astype(np.uint8)
    metal = np.clip(28.0 + (1.0 - grime) * 35.0, 10.0, 80.0).astype(np.uint8)
    # Subtle rolled-steel normal micro-grain
    nx = np.clip(128.0 + (fbm_grid(32, 42, (1, 2)) - 0.5) * 18.0, 110, 146).astype(np.uint8)
    ny = np.clip(128.0 + (fbm_grid(32, 42, (1, 2)) - 0.5) * 18.0, 110, 146).astype(np.uint8)
    nz = np.full((h, w), 255, dtype=np.uint8)
    nrm = np.stack([nx, ny, nz], axis=-1)
    return col, nrm, rough, metal

def build_tiger2_textures(tex_src_dir: str, work_dir: str) -> dict:
    """Convert Tiger II PBR PNGs into a clean 4096x2048 GRAVITECH3 atlas (matching vanilla reg_pz6h1_dift):
      - Left half  (x=0..2048,    y=0..2048): exact original BaseC/Norma/Rough/Metal for Tile 0 (Hull + #73 glacis!)
      - Top-right  (x=2048..4096, y=0..1536): seamless Ambush Camo armor steel for Turret/Mantlet/Barrel/Skirts/Wheels
      - Bot-rightL (x=2048..3072, y=1536..2048): dark weathered manganese-steel/iron for 800 mm Tracks
      - Bot-rightR (x=3072..4096, y=1536..2048): dark metallic engine-deck louvres for Engine Grilles
    """
    os.makedirs(work_dir, exist_ok=True)
    files = os.listdir(tex_src_dir)
    def find_tex(suffix):
        for fn in files:
            if suffix.lower() in fn.lower() and fn.lower().endswith('.png'):
                return os.path.join(tex_src_dir, fn)
        raise FileNotFoundError(suffix)

    base_arr  = np.array(Image.open(find_tex('BaseC')).convert('RGB'), dtype=np.uint8)
    norm_arr  = np.array(Image.open(find_tex('Norma')).convert('RGB'), dtype=np.uint8)
    rough_arr = np.array(Image.open(find_tex('Rough')).convert('L'),   dtype=np.uint8)
    metal_arr = np.array(Image.open(find_tex('Metal')).convert('L'),   dtype=np.uint8)

    H, W = 2048, 4096
    atlas_base  = np.zeros((H, W, 3), dtype=np.uint8)
    atlas_norm  = np.zeros((H, W, 3), dtype=np.uint8)
    atlas_rough = np.zeros((H, W),    dtype=np.uint8)
    atlas_metal = np.zeros((H, W),    dtype=np.uint8)

    # 1. Left half (0..2048): exact original Tile 0 (Hull)
    atlas_base[:, :2048]  = base_arr
    atlas_norm[:, :2048]  = norm_arr
    atlas_rough[:, :2048] = rough_arr
    atlas_metal[:, :2048] = metal_arr

    # 2. Top-right (x=2048..4096, y=0..1536): organic non-repeating Ambush Camo matching BaseC.png's exact palette!
    camo_b, camo_n, camo_r, camo_m = _gen_ambush_camo(1536, 2048, seed=43)
    atlas_base[:1536, 2048:]  = camo_b
    atlas_norm[:1536, 2048:]  = camo_n
    atlas_rough[:1536, 2048:] = camo_r
    atlas_metal[:1536, 2048:] = camo_m

    # 3. Bottom-right-left (x=2048..3072, y=1536..2048): weathered dark manganese-steel / muddy rusty track iron
    rng_t = np.random.default_rng(88)
    tg = np.array(Image.fromarray((rng_t.random((24, 48)) * 255).astype(np.uint8)).resize((1024, 512), Image.BICUBIC), dtype=np.float32) / 255.0
    tf = rng_t.normal(0.0, 6.0, (512, 1024, 1)).astype(np.float32)
    c_iron = np.array([56.0, 50.0, 46.0], dtype=np.float32)
    c_rust = np.array([76.0, 54.0, 40.0], dtype=np.float32)
    tr_base = c_iron * (1.0 - tg[..., None]) + c_rust * tg[..., None] + tf
    atlas_base[1536:, 2048:3072]  = np.clip(tr_base, 22, 125).astype(np.uint8)
    atlas_norm[1536:, 2048:3072]  = np.array([128, 128, 255], dtype=np.uint8)
    atlas_rough[1536:, 2048:3072] = 180
    atlas_metal[1536:, 2048:3072] = 140

    # 4. Bottom-right-right (x=3072..4096, y=1536..2048): crisp dark metallic engine-deck louvres/grilles
    gy = np.arange(512)[:, None]
    gx = np.arange(1024)[None, :]
    slat = ((gx % 32) < 12).astype(np.float32)
    cross = ((gy % 64) < 6).astype(np.float32)
    bar = np.maximum(slat, cross)[..., None]
    gr_base = np.array([26.0, 24.0, 22.0], dtype=np.float32) * (1.0 - bar) + np.array([68.0, 62.0, 52.0], dtype=np.float32) * bar
    gr_base = gr_base + rng_t.normal(0.0, 4.0, (512, 1024, 1)).astype(np.float32)
    atlas_base[1536:, 3072:]  = np.clip(gr_base, 12, 120).astype(np.uint8)
    atlas_norm[1536:, 3072:]  = np.array([128, 128, 255], dtype=np.uint8)
    atlas_rough[1536:, 3072:] = 170
    atlas_metal[1536:, 3072:] = 120

    # Save 4096x2048 diffuse PNG -> DXT1 (13 mips, exact same dimensions as vanilla reg_pz6h1_dift!)
    dift_png = os.path.join(work_dir, 'reg_pz6b_dift.png')
    Image.fromarray(atlas_base, mode='RGB').save(dift_png)

    # Compose 4096x2048 Mius-Front norsp (DXT5):
    # Calibrated to vanilla bump_pz6h1_norsp stats: R=Nx (mean 128), G=Ny (mean 127), B=specular (mean ~22, max ~120), A=roughness/AO (mean ~212)
    n_arr = atlas_norm.astype(np.float32)
    r_arr = atlas_rough.astype(np.float32) / 255.0
    m_arr = atlas_metal.astype(np.float32) / 255.0

    nx = n_arr[:, :, 0]
    ny = 255.0 - n_arr[:, :, 1]
    spec = np.clip(((1.0 - r_arr) * 0.45 + m_arr * 0.45) * 140.0 + 8.0, 0.0, 140.0)
    alpha = np.clip(165.0 + r_arr * 75.0, 155.0, 245.0)

    norsp = np.stack([nx, ny, spec, alpha], axis=-1).astype(np.uint8)
    norsp_png = os.path.join(work_dir, 'bump_pz6b_norsp.png')
    Image.fromarray(norsp, mode='RGBA').save(norsp_png)

    # Scorched wreck diffuse texture (4096x2048 darkened)
    ostov_rgb = (atlas_base.astype(np.float32) * 0.25 + np.array([28.0, 22.0, 18.0])).clip(0, 255).astype(np.uint8)
    ostov_dift_png = os.path.join(work_dir, 'reg_pz6b_ostov_dift.png')
    Image.fromarray(ostov_rgb, mode='RGB').save(ostov_dift_png)

    res = {
        'reg_pz6b_dift':        png_to_atf1(dift_png, work_dir, b'DXT1'),
        'bump_pz6b_norsp':      png_to_atf1(norsp_png, work_dir, b'DXT5'),
        'reg_pz6b_ostov_dift':  png_to_atf1(ostov_dift_png, work_dir, b'DXT1'),
    }
    for k, v in res.items():
        print(f"Built ATF1 texture {k}: {len(v):,} bytes ({v[4:8].decode()})")
    return res

if __name__ == '__main__':
    build_tiger2_textures(r'C:\Users\wrrr0\Documents\my\tank-tiger-2\textures', 'tiger2_mod/work/tex')
