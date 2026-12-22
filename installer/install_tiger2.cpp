// Lossless GRAVITECH3 AZCF (.cfgpack) addon registrar for Tiger II (Pz.Kpfw. VI Ausf. B)
// Safely adds or removes ['data\addons\tiger2', 5] in data\paths.cfgpack while preserving
// every user's existing DLC list and settings. Zero Python or external dependencies!

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <string>
#include <vector>
#include <algorithm>
#include <windows.h>

namespace {

constexpr const char* kAddonPath = "data\\addons\\tiger2";
constexpr uint32_t    kAddonPrio = 5;

struct Cell {
    uint32_t raw[4] = {};
    uint32_t ctype  = 0;
    std::string str_val; // used when fmt == 's'
};

struct KvEntry {
    std::string key;
    char        fmt = 0;
    Cell        val;
};

struct Block {
    std::string name;
    uint32_t type  = 0;
    uint32_t ncols = 0;
    uint32_t nrows = 0;
    std::string fmt;
    std::vector<uint32_t> children;
    std::vector<KvEntry> kv;
    std::vector<std::vector<Cell>> rows;
};

struct AzcfDoc {
    std::string name;
    std::vector<Block> blocks;
};

uint32_t rd_u32(const std::vector<uint8_t>& d, size_t off) {
    uint32_t v = 0;
    if (off + 4 <= d.size()) memcpy(&v, d.data() + off, 4);
    return v;
}

void wr_u32(std::vector<uint8_t>& d, size_t off, uint32_t v) {
    memcpy(d.data() + off, &v, 4);
}

void push_u32(std::vector<uint8_t>& d, uint32_t v) {
    uint8_t b[4];
    memcpy(b, &v, 4);
    d.insert(d.end(), b, b + 4);
}

std::string rd_cstr(const std::vector<uint8_t>& d, size_t off) {
    if (off == 0 || off >= d.size()) return {};
    size_t end = off;
    while (end < d.size() && d[end] != 0) ++end;
    return std::string(reinterpret_cast<const char*>(d.data() + off), end - off);
}

std::string rd_fixed_str(const std::vector<uint8_t>& d, size_t off, size_t max_len) {
    if (off >= d.size()) return {};
    size_t lim = (std::min)(d.size(), off + max_len);
    size_t end = off;
    while (end < lim && d[end] != 0) ++end;
    return std::string(reinterpret_cast<const char*>(d.data() + off), end - off);
}

uint32_t align16(uint32_t n) { return (n + 15u) & ~15u; }

uint32_t next_pow2(size_t n, uint32_t min_cap = 16) {
    uint32_t c = min_cap;
    while (c < n * 2) c *= 2;
    return c;
}

uint32_t grav_hash_str(const std::string& s, uint32_t cap) {
    uint32_t h = 0;
    uint32_t a = 0x7e9fu;
    for (unsigned char uch : s) {
        int32_t c = (uch < 128) ? static_cast<int32_t>(uch) : (static_cast<int32_t>(uch) - 256);
        uint32_t tmp = static_cast<uint32_t>(static_cast<int64_t>(a) * static_cast<int64_t>(h) + c);
        h = tmp % cap;
        a = static_cast<uint32_t>(static_cast<uint64_t>(a) * 0x6a2fu) % (cap - 1);
    }
    return h;
}

std::vector<uint8_t> build_hash_table(const std::vector<std::pair<uint32_t, uint32_t>>& kh, uint32_t cap) {
    std::vector<std::pair<uint32_t, uint32_t>> buckets(cap, {0u, 0u});
    for (auto [idx, h] : kh) {
        uint32_t slot = h % cap;
        for (uint32_t tries = 0; tries < cap; ++tries) {
            if (buckets[slot].first == 0) {
                buckets[slot] = {0x80000000u | h, idx};
                break;
            }
            slot = (slot + 1) % cap;
        }
    }
    std::vector<uint8_t> out;
    out.reserve(cap * 8);
    for (auto [tag, idx] : buckets) {
        push_u32(out, tag);
        push_u32(out, idx);
    }
    return out;
}

Cell decode_cell(const std::vector<uint8_t>& d, size_t off, char fmt_ch) {
    Cell c{};
    for (int i = 0; i < 4; ++i) c.raw[i] = rd_u32(d, off + i * 4);
    c.ctype = rd_u32(d, off + 16);
    if (fmt_ch == 's') {
        c.str_val = rd_cstr(d, c.raw[1]);
    }
    return c;
}

bool parse_azcf(const std::vector<uint8_t>& d, AzcfDoc& doc) {
    if (d.size() < 0x40 || memcmp(d.data(), "AZCF", 4) != 0) return false;
    uint32_t nblocks = rd_u32(d, 4);
    uint32_t blk_off = rd_u32(d, 8);
    doc.name = rd_fixed_str(d, 32, 32);
    doc.blocks.clear();
    doc.blocks.reserve(nblocks);

    for (uint32_t i = 0; i < nblocks; ++i) {
        size_t bo = blk_off + i * 0x80u;
        if (bo + 0x80u > d.size()) return false;
        Block b;
        b.name  = rd_fixed_str(d, bo, 32);
        b.type  = rd_u32(d, bo + 32);
        b.ncols = rd_u32(d, bo + 36);
        b.nrows = rd_u32(d, bo + 40);
        uint32_t fmt_off  = rd_u32(d, bo + 44);
        uint32_t rec_off  = rd_u32(d, bo + 48);
        uint32_t pool_off = rd_u32(d, bo + 52);
        uint32_t nsub     = rd_u32(d, bo + 56);
        b.fmt = fmt_off ? rd_cstr(d, fmt_off) : "";
        for (uint32_t k = 0; k < nsub; ++k) {
            b.children.push_back(rd_u32(d, pool_off + k * 4));
        }
        if (b.type == 1 && b.nrows > 0) {
            for (uint32_t r = 0; r < b.nrows; ++r) {
                size_t ro = rec_off + r * 64u;
                KvEntry kv;
                kv.key = rd_fixed_str(d, ro + 32, 32);
                kv.fmt = (r < b.fmt.size()) ? b.fmt[r] : 'u';
                kv.val = decode_cell(d, ro, kv.fmt);
                b.kv.push_back(std::move(kv));
            }
        } else if (b.type == 2 && b.nrows > 0) {
            for (uint32_t r = 0; r < b.nrows; ++r) {
                std::vector<Cell> row;
                row.reserve(b.ncols);
                for (uint32_t col = 0; col < b.ncols; ++col) {
                    size_t co = rec_off + (r * b.ncols + col) * 32u;
                    char ch = (col < b.fmt.size()) ? b.fmt[col] : 'u';
                    row.push_back(decode_cell(d, co, ch));
                }
                b.rows.push_back(std::move(row));
            }
        }
        doc.blocks.push_back(std::move(b));
    }
    return true;
}

std::vector<uint8_t> write_azcf(AzcfDoc& doc) {
    uint32_t nblocks = static_cast<uint32_t>(doc.blocks.size());
    uint32_t blk_off = 0x40;

    std::vector<uint8_t> str_pool;
    std::map<std::string, uint32_t> str_cache;
    auto alloc_str = [&](const std::string& s) -> std::pair<uint32_t, uint32_t> {
        auto it = str_cache.find(s);
        if (it != str_cache.end()) return {static_cast<uint32_t>(s.size()), it->second};
        uint32_t off = static_cast<uint32_t>(str_pool.size());
        str_pool.insert(str_pool.end(), s.begin(), s.end());
        str_pool.push_back(0);
        str_cache.emplace(s, off);
        return {static_cast<uint32_t>(s.size()), off};
    };
    alloc_str("");

    uint32_t cur = blk_off + nblocks * 0x80u;
    std::vector<uint32_t> rec_offs(nblocks, 0);
    for (uint32_t i = 0; i < nblocks; ++i) {
        cur = align16(cur);
        rec_offs[i] = cur;
        auto& b = doc.blocks[i];
        if (b.type == 1) {
            b.nrows = static_cast<uint32_t>(b.kv.size());
            b.ncols = b.kv.empty() ? 0u : 1u;
            b.fmt.clear();
            for (const auto& kv : b.kv) b.fmt.push_back(kv.fmt);
            cur += b.nrows * 64u;
        } else if (b.type == 2) {
            b.nrows = static_cast<uint32_t>(b.rows.size());
            b.ncols = static_cast<uint32_t>(b.fmt.size());
            cur += b.nrows * b.ncols * 32u;
        }
    }

    uint32_t hash_base = align16(cur);
    std::vector<uint8_t> hash_buf;
    std::vector<std::pair<uint32_t, uint32_t>> kv_hash_info(nblocks, {0u, 0u});
    std::vector<std::pair<uint32_t, uint32_t>> ch_hash_info(nblocks, {0u, 0u});

    for (uint32_t i = 0; i < nblocks; ++i) {
        const auto& b = doc.blocks[i];
        if (b.type == 1 && b.kv.size() >= 4) {
            uint32_t cap = next_pow2(b.kv.size(), 16);
            std::vector<std::pair<uint32_t, uint32_t>> kh;
            for (uint32_t idx = 0; idx < b.kv.size(); ++idx) {
                kh.push_back({idx, grav_hash_str(b.kv[idx].key, cap)});
            }
            auto ht = build_hash_table(kh, cap);
            kv_hash_info[i] = {cap, hash_base + static_cast<uint32_t>(hash_buf.size())};
            hash_buf.insert(hash_buf.end(), ht.begin(), ht.end());
        }
        if (b.children.size() >= 4) {
            uint32_t cap = next_pow2(b.children.size(), 16);
            std::vector<std::pair<uint32_t, uint32_t>> kh;
            for (uint32_t ci : b.children) {
                kh.push_back({ci, grav_hash_str(doc.blocks[ci].name, cap)});
            }
            auto ht = build_hash_table(kh, cap);
            ch_hash_info[i] = {cap, hash_base + static_cast<uint32_t>(hash_buf.size())};
            hash_buf.insert(hash_buf.end(), ht.begin(), ht.end());
        }
    }

    uint32_t children_base = align16(hash_base + static_cast<uint32_t>(hash_buf.size()));
    std::vector<uint8_t> children_buf;
    std::vector<uint32_t> pool_offs(nblocks, children_base);
    for (uint32_t i = 0; i < nblocks; ++i) {
        if (!doc.blocks[i].children.empty()) {
            pool_offs[i] = children_base + static_cast<uint32_t>(children_buf.size());
            for (uint32_t ci : doc.blocks[i].children) push_u32(children_buf, ci);
        }
    }

    uint32_t str_base = align16(children_base + static_cast<uint32_t>(children_buf.size()));
    std::vector<uint32_t> fmt_rel_offs(nblocks, 0);
    for (uint32_t i = 0; i < nblocks; ++i) {
        fmt_rel_offs[i] = alloc_str(doc.blocks[i].fmt).second;
    }

    auto encode_cell = [&](const Cell& c, char ch, std::vector<uint8_t>& out) {
        uint32_t w[8] = {c.raw[0], c.raw[1], c.raw[2], c.raw[3], c.ctype, 0, 0, 0};
        if (ch == 's') {
            auto [slen, roff] = alloc_str(c.str_val);
            w[0] = slen;
            w[1] = str_base + roff;
            w[2] = 0; w[3] = 0;
            w[4] = 2; // string ctype
        }
        const uint8_t* p = reinterpret_cast<const uint8_t*>(w);
        out.insert(out.end(), p, p + 32);
    };

    std::vector<std::vector<uint8_t>> rec_blobs(nblocks);
    for (uint32_t i = 0; i < nblocks; ++i) {
        const auto& b = doc.blocks[i];
        auto& buf = rec_blobs[i];
        if (b.type == 1) {
            for (const auto& kv : b.kv) {
                encode_cell(kv.val, kv.fmt, buf);
                uint8_t kb[32] = {};
                memcpy(kb, kv.key.data(), (std::min)(kv.key.size(), size_t(31)));
                buf.insert(buf.end(), kb, kb + 32);
            }
        } else if (b.type == 2) {
            for (const auto& row : b.rows) {
                for (size_t col = 0; col < b.fmt.size(); ++col) {
                    encode_cell(row[col], b.fmt[col], buf);
                }
            }
        }
    }

    std::vector<uint8_t> out;
    out.resize(0x40, 0);
    memcpy(out.data(), "AZCF", 4);
    wr_u32(out, 4, nblocks);
    wr_u32(out, 8, blk_off);
    wr_u32(out, 12, ch_hash_info[0].first);
    wr_u32(out, 16, ch_hash_info[0].second);
    memcpy(out.data() + 32, doc.name.data(), (std::min)(doc.name.size(), size_t(31)));

    for (uint32_t i = 0; i < nblocks; ++i) {
        std::vector<uint8_t> bh(0x80, 0);
        const auto& b = doc.blocks[i];
        memcpy(bh.data(), b.name.data(), (std::min)(b.name.size(), size_t(31)));
        wr_u32(bh, 32, b.type);
        wr_u32(bh, 36, b.ncols);
        wr_u32(bh, 40, b.nrows);
        wr_u32(bh, 44, str_base + fmt_rel_offs[i]);
        wr_u32(bh, 48, rec_offs[i]);
        wr_u32(bh, 52, pool_offs[i]);
        wr_u32(bh, 56, static_cast<uint32_t>(b.children.size()));
        wr_u32(bh, 60, kv_hash_info[i].first);
        wr_u32(bh, 64, kv_hash_info[i].second);
        wr_u32(bh, 68, ch_hash_info[i].first);
        wr_u32(bh, 72, ch_hash_info[i].second);
        out.insert(out.end(), bh.begin(), bh.end());
    }

    for (uint32_t i = 0; i < nblocks; ++i) {
        if (rec_offs[i] > out.size()) out.resize(rec_offs[i], 0);
        out.insert(out.end(), rec_blobs[i].begin(), rec_blobs[i].end());
    }
    if (hash_base > out.size()) out.resize(hash_base, 0);
    out.insert(out.end(), hash_buf.begin(), hash_buf.end());
    if (children_base > out.size()) out.resize(children_base, 0);
    out.insert(out.end(), children_buf.begin(), children_buf.end());
    if (str_base > out.size()) out.resize(str_base, 0);
    out.insert(out.end(), str_pool.begin(), str_pool.end());
    return out;
}

bool read_file_bytes(const std::string& path, std::vector<uint8_t>& out) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) return false;
    auto sz = f.tellg();
    if (sz <= 0) return false;
    out.resize(static_cast<size_t>(sz));
    f.seekg(0);
    return static_cast<bool>(f.read(reinterpret_cast<char*>(out.data()), sz));
}

bool write_file_bytes(const std::string& path, const std::vector<uint8_t>& data) {
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    if (!f) return false;
    return static_cast<bool>(f.write(reinterpret_cast<const char*>(data.data()), data.size()));
}

} // namespace

int main(int argc, char** argv) {
    bool uninstall = false;
    std::string target_path = "data\\paths.cfgpack";
    std::string out_path;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--uninstall") uninstall = true;
        else if (a == "--install") uninstall = false;
        else if (a == "--paths" && i + 1 < argc) target_path = argv[++i];
        else if (a == "--out" && i + 1 < argc) out_path = argv[++i];
    }
    if (out_path.empty()) out_path = target_path;

    std::vector<uint8_t> raw;
    if (!read_file_bytes(target_path, raw)) {
        printf("[ERROR] Could not open '%s'. Run this from your Graviteam Tactics Mius-Front folder!\n",
               target_path.c_str());
        return 1;
    }

    AzcfDoc doc;
    if (!parse_azcf(raw, doc)) {
        printf("[ERROR] '%s' is not a valid GRAVITECH3 AZCF file!\n", target_path.c_str());
        return 2;
    }

    Block* objman = nullptr;
    for (auto& b : doc.blocks) {
        if (b.name == "i_objman:objman" && b.type == 2) {
            objman = &b;
            break;
        }
    }
    if (!objman) {
        printf("[ERROR] Could not find 'i_objman:objman' addon table in '%s'!\n", target_path.c_str());
        return 3;
    }

    if (!uninstall) {
        // Backup original paths.cfgpack once
        if (out_path == target_path) {
            std::string bak = target_path + ".tiger2_bak";
            if (GetFileAttributesA(bak.c_str()) == INVALID_FILE_ATTRIBUTES) {
                write_file_bytes(bak, raw);
                printf("[INFO] Saved backup of original paths.cfgpack -> %s\n", bak.c_str());
            }
        }
        bool exists = false;
        for (const auto& row : objman->rows) {
            if (!row.empty() && _stricmp(row[0].str_val.c_str(), kAddonPath) == 0) {
                exists = true;
                break;
            }
        }
        if (!exists) {
            Cell c0{}; c0.ctype = 2; c0.str_val = kAddonPath;
            Cell c1{}; c1.ctype = 4; c1.raw[0] = kAddonPrio;
            objman->rows.insert(objman->rows.begin(), {c0, c1});
            auto rebuilt = write_azcf(doc);
            if (!write_file_bytes(out_path, rebuilt)) {
                printf("[ERROR] Failed to write '%s' (is the game currently running?)\n", out_path.c_str());
                return 4;
            }
            printf("[OK] Registered Tiger II addon ('%s') in %s (%zu total addons preserved)!\n",
                   kAddonPath, out_path.c_str(), objman->rows.size());
        } else {
            printf("[OK] Tiger II addon is already registered in %s (%zu total addons).\n",
                   target_path.c_str(), objman->rows.size());
        }
    } else {
        size_t before = objman->rows.size();
        objman->rows.erase(
            std::remove_if(objman->rows.begin(), objman->rows.end(), [](const std::vector<Cell>& row) {
                return !row.empty() && _stricmp(row[0].str_val.c_str(), kAddonPath) == 0;
            }),
            objman->rows.end());
        if (objman->rows.size() != before) {
            auto rebuilt = write_azcf(doc);
            if (!write_file_bytes(out_path, rebuilt)) {
                printf("[ERROR] Failed to write '%s' (is the game currently running?)\n", out_path.c_str());
                return 4;
            }
            printf("[OK] Unregistered Tiger II addon from %s (all other DLCs preserved).\n", out_path.c_str());
        } else {
            printf("[OK] Tiger II addon was not registered in %s.\n", target_path.c_str());
        }
    }
    return 0;
}
