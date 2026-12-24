// src/models/qwen4exp/kernels/kv_ssd_tier_host.cpp - KvSsdTier: the host side of the 3-tier (VRAM -> RAM L2 -> NVMe SSD)
// QSA INT8 KV cache. The kernels are in kv_ssd_tier.cu.
#include "kv_ssd_shared.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

namespace basalt::kernels {

KvSsdTier::~KvSsdTier() {
    shutdown();
}

bool KvSsdTier::init(const std::string& ssd_dir, int64_t n_blocks, int64_t n_ram_slots, int64_t max_miss,
                     std::string* err, bool use_shared_ram, int64_t shared_total_slots) {
    shutdown();
    if (n_blocks <= 0 || n_ram_slots <= 0 || max_miss <= 0) {
        if (err) *err = "kv_ssd_tier: invalid dimensions";
        return false;
    }

    if (!store_.open(ssd_dir, kKvSsdCodeBytes, (uint64_t) n_blocks, err)) {
        return false;
    }

    use_shared_ram_ = use_shared_ram;
    int64_t effective_ram_slots = n_ram_slots;
    bool ok = true;
    ok = ok && alloc_mapped_4k<KvSsdRing>(1, h_ring_, dev_.ring);
    ok = ok && alloc_mapped_4k<int32_t>((size_t) n_blocks, h_ram_table_, dev_.ram_table);
    if (use_shared_ram_) {
        ok = ok && KvSsdSharedRamPool::get().acquire(
            shared_total_slots > 0 ? shared_total_slots : n_ram_slots,
            h_ram_codes_, dev_.ram_codes, effective_ram_slots);
    } else {
        ok = ok && alloc_mapped_4k<uint8_t>((size_t) n_ram_slots * kKvSsdCodeBytes, h_ram_codes_, dev_.ram_codes);
    }
    ok = ok && alloc_mapped_4k<uint16_t>((size_t) n_blocks * 32, h_ram_k_scale_, dev_.ram_k_scale);
    ok = ok && alloc_mapped_4k<uint16_t>((size_t) n_blocks * 32, h_ram_v_scale_, dev_.ram_v_scale);
    ok = ok && alloc_mapped_4k<uint8_t>((size_t) max_miss * kKvSsdCodeBytes, h_staging_codes_, dev_.staging_codes);
    ok = ok && alloc_mapped_4k<int32_t>((size_t) max_miss, h_req_blocks_, dev_.req_blocks);
    ok = ok && alloc_mapped_4k<int32_t>((size_t) max_miss, h_req_vram_slots_, dev_.req_vram_slots);
    if (!ok) {
        if (err) *err = "kv_ssd_tier: failed to allocate pinned mapped RAM buffers";
        shutdown();
        return false;
    }
    store_.register_read_buffer(h_staging_codes_, (size_t) max_miss * kKvSsdCodeBytes);

    if (cudaMalloc(&d_scratch_, ((size_t) max_miss * 3 + 4) * sizeof(int32_t)) != cudaSuccess) {
        if (err) *err = "kv_ssd_tier: cudaMalloc scratch failed";
        shutdown();
        return false;
    }
    cudaMemset(d_scratch_, 0, ((size_t) max_miss * 3 + 4) * sizeof(int32_t));
    dev_.dev_ctl = d_scratch_;
    dev_.ram_hit_blocks = d_scratch_ + 4;
    dev_.ram_hit_rslots = d_scratch_ + 4 + max_miss;
    dev_.ram_hit_vslots = d_scratch_ + 4 + 2 * max_miss;
    dev_.n_blocks = n_blocks;
    dev_.n_ram_slots = effective_ram_slots;
    dev_.max_miss = max_miss;

    std::fill_n(h_ram_table_, (size_t) n_blocks, -1);
    if (!use_shared_ram_) {
        ram_slot_block_.assign((size_t) n_ram_slots, -1);
        ram_slot_ref_.assign((size_t) n_ram_slots, 0);
        ram_slot_dirty_.assign((size_t) n_ram_slots, 0);
        ram_clock_hand_ = 0;
    }

    h_write_scratch_ = static_cast<uint8_t*>(alloc_aligned_4k(kKvSsdCodeBytes));
    if (!h_write_scratch_) {
        if (err) *err = "kv_ssd_tier: failed to allocate 4 KiB write scratch";
        shutdown();
        return false;
    }

    worker_last_seq_ = 0;
    pending_promote_seq_ = 0;
    pending_promote_count_ = 0;
    inflight_seq_ = 0;
    inflight_count_ = 0;
    inflight_submit_ok_ = true;
    worker_reqs_.reserve(256);
    io_errors_.store(0, std::memory_order_release);
    ready_ = true;
    KvSsdSharedWorker::get().add(this);
    return true;
}

void KvSsdTier::shutdown() {
    if (h_ring_) {
        h_ring_->abort = 1;
    }
    if (ready_) {
        KvSsdSharedWorker::get().remove(this);
    }
    if (d_scratch_) {
        cudaFree(d_scratch_);
        d_scratch_ = nullptr;
    }
    free_aligned_4k(h_write_scratch_);
    h_write_scratch_ = nullptr;
    free_mapped_4k(h_req_vram_slots_, dev_.req_vram_slots);
    free_mapped_4k(h_req_blocks_, dev_.req_blocks);
    store_.register_read_buffer(nullptr, 0);
    free_mapped_4k(h_staging_codes_, dev_.staging_codes);
    free_mapped_4k(h_ram_v_scale_, dev_.ram_v_scale);
    free_mapped_4k(h_ram_k_scale_, dev_.ram_k_scale);
    if (use_shared_ram_) {
        if (h_ram_codes_) {
            KvSsdSharedRamPool::get().release_owner(this);
            h_ram_codes_ = nullptr;
            dev_.ram_codes = nullptr;
        }
        use_shared_ram_ = false;
    } else {
        free_mapped_4k(h_ram_codes_, dev_.ram_codes);
    }
    free_mapped_4k(h_ram_table_, dev_.ram_table);
    free_mapped_4k(h_ring_, dev_.ring);
    dev_ = KvSsdTierDev{};
    store_.close();
    ram_slot_block_.clear();
    ram_slot_ref_.clear();
    ready_ = false;
}

void KvSsdTier::on_shared_evict(int32_t old_block, int32_t rsl, bool dirty) {
    if (dirty && ready_ && old_block >= 0 && old_block < dev_.n_blocks && h_ram_codes_) {
        if (!store_.write_blocks((uint64_t) old_block, h_ram_codes_ + (size_t) rsl * kKvSsdCodeBytes, 1)) {
            io_errors_.fetch_add(1, std::memory_order_relaxed);
        }
    }
    if (h_ram_table_ && old_block >= 0 && old_block < dev_.n_blocks) {
        h_ram_table_[old_block] = -1;
    }
}

int32_t KvSsdTier::alloc_ram_slot_and_evict(int32_t new_block, bool dirty) {
    if (use_shared_ram_) {
        return KvSsdSharedRamPool::get().alloc_slot_and_evict(this, new_block, dirty);
    }
    const int64_t n = dev_.n_ram_slots;
    for (;;) {
        const int64_t idx = ram_clock_hand_;
        ram_clock_hand_ = (ram_clock_hand_ + 1) % n;
        if (ram_slot_block_[(size_t) idx] < 0) {
            ram_slot_block_[(size_t) idx] = new_block;
            ram_slot_ref_[(size_t) idx] = 1;
            ram_slot_dirty_[(size_t) idx] = dirty ? 1 : 0;
            return (int32_t) idx;
        }
        if (ram_slot_ref_[(size_t) idx] == 0) {
            const int32_t old = ram_slot_block_[(size_t) idx];
            if (old >= 0) {
                if (ram_slot_dirty_[(size_t) idx] != 0) {
                    if (!store_.write_blocks((uint64_t) old, h_ram_codes_ + (size_t) idx * kKvSsdCodeBytes, 1)) {
                        io_errors_.fetch_add(1, std::memory_order_relaxed);
                    }
                }
                h_ram_table_[old] = -1;
            }
            ram_slot_block_[(size_t) idx] = new_block;
            ram_slot_ref_[(size_t) idx] = 1;
            ram_slot_dirty_[(size_t) idx] = dirty ? 1 : 0;
            return (int32_t) idx;
        }
        ram_slot_ref_[(size_t) idx] = 0;
    }
}

bool KvSsdTier::put_block_host(int64_t block_id, const int8_t* k_q, const int8_t* v_q,
                               const uint16_t* k_scale, const uint16_t* v_scale, bool cache_in_ram) {
    if (!ready_ || block_id < 0 || block_id >= dev_.n_blocks) return false;
    std::memcpy(h_ram_k_scale_ + block_id * 32, k_scale, kKvSsdScaleBytes);
    std::memcpy(h_ram_v_scale_ + block_id * 32, v_scale, kKvSsdScaleBytes);
    std::memcpy(h_write_scratch_, k_q, kKvSsdHalfBytes);
    std::memcpy(h_write_scratch_ + kKvSsdHalfBytes, v_q, kKvSsdHalfBytes);
    if (!store_.write_blocks((uint64_t) block_id, h_write_scratch_, 1)) {
        return false;
    }
    if (cache_in_ram) {
        int32_t rsl = h_ram_table_[block_id];
        if (rsl < 0) rsl = alloc_ram_slot_and_evict((int32_t) block_id);
        std::memcpy(h_ram_codes_ + (size_t) rsl * kKvSsdCodeBytes, h_write_scratch_, kKvSsdCodeBytes);
        h_ram_table_[block_id] = rsl;
    }
    if (block_id + 1 > h_ring_->committed_blocks) {
        std::atomic_thread_fence(std::memory_order_release);
        h_ring_->committed_blocks = (int32_t) (block_id + 1);
    }
    return true;
}

bool KvSsdTier::put_blocks_bulk_host(int64_t first_block, int64_t n, const uint8_t* packed_codes_aligned,
                                     const uint16_t* k_scales, const uint16_t* v_scales) {
    if (!ready_ || first_block < 0 || n < 0 || first_block + n > dev_.n_blocks) return false;
    if (n == 0) return true;
    std::memcpy(h_ram_k_scale_ + first_block * 32, k_scales, (size_t) n * kKvSsdScaleBytes);
    std::memcpy(h_ram_v_scale_ + first_block * 32, v_scales, (size_t) n * kKvSsdScaleBytes);
    if (!store_.write_blocks((uint64_t) first_block, packed_codes_aligned, (uint64_t) n)) return false;
    if (first_block + n > h_ring_->committed_blocks) {
        std::atomic_thread_fence(std::memory_order_release);
        h_ring_->committed_blocks = (int32_t) (first_block + n);
    }
    return true;
}

void KvSsdTier::clear_ram_cache() {
    if (!ready_) return;
    std::fill_n(h_ram_table_, (size_t) dev_.n_blocks, -1);
    if (use_shared_ram_) {
        KvSsdSharedRamPool::get().clear_owner(this);
    } else {
        std::fill(ram_slot_block_.begin(), ram_slot_block_.end(), -1);
        std::fill(ram_slot_ref_.begin(), ram_slot_ref_.end(), (uint8_t) 0);
        ram_clock_hand_ = 0;
    }
}

bool KvSsdTier::warm_blocks_host(const int32_t* block_ids, size_t count) {
    if (!ready_ || count == 0 || !block_ids) return true;
    const int64_t committed = (int64_t) h_ring_->committed_blocks;
    std::vector<int32_t> to_load;
    to_load.reserve(count);
    for (size_t i = 0; i < count; ++i) {
        const int32_t b = block_ids[i];
        if (b < 0 || b >= committed) continue;
        if (h_ram_table_[b] >= 0) continue;
        to_load.push_back(b);
    }
    if (to_load.empty()) return true;

    std::vector<basalt::platform::KvSsdStore::ReadReq> reqs;
    std::vector<std::pair<int32_t, int32_t>> pairs;
    reqs.reserve(to_load.size());
    pairs.reserve(to_load.size());
    for (int32_t b : to_load) {
        if (h_ram_table_[b] >= 0) continue;
        const int32_t rsl = alloc_ram_slot_and_evict(b);
        reqs.push_back({(uint64_t) b, h_ram_codes_ + (size_t) rsl * kKvSsdCodeBytes, 1});
        pairs.push_back({b, rsl});
    }
    if (reqs.empty()) return true;
    if (!store_.read_blocks_batch(reqs.data(), reqs.size())) return false;
    std::atomic_thread_fence(std::memory_order_release);
    for (const auto& [b, rsl] : pairs) {
        h_ram_table_[b] = rsl;
    }
    return true;
}

void KvSsdTier::reset() {
    if (!ready_) return;
    // Wait for any in-flight promotion before mutating ram_table
    while (h_ring_->promote_seq < h_ring_->gpu_seq && h_ring_->abort == 0) {
        basalt::platform::cpu_relax();
    }
    clear_ram_cache();
    if (d_scratch_) cudaMemset(d_scratch_, 0, 4 * sizeof(int32_t));
    h_ring_->committed_blocks = 0;
    std::atomic_thread_fence(std::memory_order_release);
}

void KvSsdTier::attach_write_ring(const KvHostPools& dev_ring, const int8_t* h_k_q, const int8_t* h_v_q,
                                  const uint16_t* h_k_scale, const uint16_t* h_v_scale) {
    dev_.write_ring = dev_ring;
    h_ring_k_q_ = h_k_q;
    h_ring_v_q_ = h_v_q;
    h_ring_k_scale_ = h_k_scale;
    h_ring_v_scale_ = h_v_scale;
}

bool KvSsdTier::flush_committed(int64_t new_committed_blocks, bool cache_in_ram, bool force) {
    if (!ready_ || dev_.write_ring.ring_blocks <= 0 || !h_ring_k_q_) return false;
    const int64_t old_c = (int64_t) h_ring_->committed_blocks;
    const int64_t target = std::min(new_committed_blocks, dev_.n_blocks);
    if (target <= old_c) return true;

    // Optimization A (batched decode flush): keep up to 16 committed blocks (64 tokens = 64 KiB) in the
    // pinned write-ring so decode never issues tiny 4 KiB writes every 4 tokens (eliminates 4 KiB SSD WAF).
    constexpr int64_t kDecodeFlushMinBlocks = 16;
    const int64_t count = target - old_c;
    if (!force && count < kDecodeFlushMinBlocks) return true;

    // Wait for any background promotion before modifying ram_table
    while (h_ring_->promote_seq < h_ring_->gpu_seq && h_ring_->abort == 0) {
        basalt::platform::cpu_relax();
    }

    const int64_t rb = dev_.write_ring.ring_blocks;

    // Optimization B (Lazy Spill-Over): when cache_in_ram=true (decode path), insert blocks directly into
    // RAM L2 marked dirty=1 — 0 bytes written to SSD unless/until evicted from RAM L2!
    if (cache_in_ram) {
        for (int64_t b = old_c; b < target; ++b) {
            const int64_t wr = b % rb;
            std::memcpy(h_ram_k_scale_ + b * 32, h_ring_k_scale_ + wr * 32, kKvSsdScaleBytes);
            std::memcpy(h_ram_v_scale_ + b * 32, h_ring_v_scale_ + wr * 32, kKvSsdScaleBytes);
            int32_t rsl = h_ram_table_[b];
            if (rsl < 0) rsl = alloc_ram_slot_and_evict((int32_t) b, /*dirty=*/true);
            uint8_t* dst = h_ram_codes_ + (size_t) rsl * kKvSsdCodeBytes;
            std::memcpy(dst, h_ring_k_q_ + wr * kKvSsdHalfBytes, kKvSsdHalfBytes);
            std::memcpy(dst + kKvSsdHalfBytes, h_ring_v_q_ + wr * kKvSsdHalfBytes, kKvSsdHalfBytes);
            std::atomic_thread_fence(std::memory_order_release);
            h_ram_table_[b] = rsl;
        }
        std::atomic_thread_fence(std::memory_order_release);
        h_ring_->committed_blocks = (int32_t) target;
        return true;
    }

    // Bulk sequential SSD write (prefill chunks: 4 MiB aligned chunks, WAF ~1.15x)
    const size_t chunk_cap = (size_t) std::min<int64_t>(count, 1024);
    uint8_t* tmp = static_cast<uint8_t*>(alloc_aligned_4k(chunk_cap * kKvSsdCodeBytes));
    if (!tmp) return false;
    int64_t pos = old_c;
    while (pos < target) {
        const int64_t n = std::min<int64_t>(target - pos, (int64_t) chunk_cap);
        for (int64_t i = 0; i < n; ++i) {
            const int64_t b = pos + i;
            const int64_t wr = b % rb;
            std::memcpy(h_ram_k_scale_ + b * 32, h_ring_k_scale_ + wr * 32, kKvSsdScaleBytes);
            std::memcpy(h_ram_v_scale_ + b * 32, h_ring_v_scale_ + wr * 32, kKvSsdScaleBytes);
            uint8_t* dst = tmp + (size_t) i * kKvSsdCodeBytes;
            std::memcpy(dst, h_ring_k_q_ + wr * kKvSsdHalfBytes, kKvSsdHalfBytes);
            std::memcpy(dst + kKvSsdHalfBytes, h_ring_v_q_ + wr * kKvSsdHalfBytes, kKvSsdHalfBytes);
        }
        if (!store_.write_blocks((uint64_t) pos, tmp, (uint64_t) n)) {
            free_aligned_4k(tmp);
            return false;
        }
        pos += n;
    }
    free_aligned_4k(tmp);
    std::atomic_thread_fence(std::memory_order_release);
    h_ring_->committed_blocks = (int32_t) target;
    return true;
}

bool KvSsdTier::stage_to_device(const KvHostPools& stage, int64_t n_blocks, void* stream) const {
    if (!ready_ || n_blocks <= 0) return true;
    const cudaStream_t cs = (cudaStream_t) stream;
    const int64_t committed = std::min<int64_t>(n_blocks, (int64_t) h_ring_->committed_blocks);

    // 1. Upload scales for committed blocks directly from pinned RAM (always resident)
    if (committed > 0) {
        if (cudaMemcpyAsync(stage.k_scale, h_ram_k_scale_, (size_t) committed * kKvSsdScaleBytes,
                            cudaMemcpyHostToDevice, cs) != cudaSuccess ||
            cudaMemcpyAsync(stage.v_scale, h_ram_v_scale_, (size_t) committed * kKvSsdScaleBytes,
                            cudaMemcpyHostToDevice, cs) != cudaSuccess) {
            return false;
        }
        // Stream K+V codes in 1024-block (4 MiB) chunks: read RAM-L2 hits (incl. lazy dirty blocks) from RAM,
        // and read evicted blocks from SSD.
        constexpr int64_t kChunk = 1024;
        uint8_t* tmp_packed = static_cast<uint8_t*>(alloc_aligned_4k((size_t) kChunk * kKvSsdCodeBytes));
        std::vector<uint8_t> tmp_k((size_t) kChunk * kKvSsdHalfBytes), tmp_v((size_t) kChunk * kKvSsdHalfBytes);
        if (!tmp_packed) return false;
        for (int64_t b0 = 0; b0 < committed; b0 += kChunk) {
            const int64_t nb = std::min<int64_t>(kChunk, committed - b0);
            // Check if any block in [b0, b0+nb) is on SSD (ram_table == -1)
            bool any_ssd = false;
            for (int64_t i = 0; i < nb; ++i) {
                if (h_ram_table_[b0 + i] < 0) { any_ssd = true; break; }
            }
            if (any_ssd) {
                basalt::platform::KvSsdStore::ReadReq req{(uint64_t) b0, tmp_packed, (uint32_t) nb};
                if (!const_cast<basalt::platform::KvSsdStore&>(store_).read_blocks_batch(&req, 1)) {
                    free_aligned_4k(tmp_packed);
                    return false;
                }
            }
            for (int64_t i = 0; i < nb; ++i) {
                const int32_t rsl = h_ram_table_[b0 + i];
                const uint8_t* src = (rsl >= 0) ? (h_ram_codes_ + (size_t) rsl * kKvSsdCodeBytes)
                                                : (tmp_packed + (size_t) i * kKvSsdCodeBytes);
                std::memcpy(tmp_k.data() + (size_t) i * kKvSsdHalfBytes, src, kKvSsdHalfBytes);
                std::memcpy(tmp_v.data() + (size_t) i * kKvSsdHalfBytes, src + kKvSsdHalfBytes, kKvSsdHalfBytes);
            }
            if (cudaMemcpyAsync(reinterpret_cast<uint8_t*>(stage.k_q) + (size_t) b0 * kKvSsdHalfBytes,
                                tmp_k.data(), (size_t) nb * kKvSsdHalfBytes, cudaMemcpyHostToDevice, cs) != cudaSuccess ||
                cudaMemcpyAsync(reinterpret_cast<uint8_t*>(stage.v_q) + (size_t) b0 * kKvSsdHalfBytes,
                                tmp_v.data(), (size_t) nb * kKvSsdHalfBytes, cudaMemcpyHostToDevice, cs) != cudaSuccess ||
                cudaStreamSynchronize(cs) != cudaSuccess) {
                free_aligned_4k(tmp_packed);
                return false;
            }
        }
        free_aligned_4k(tmp_packed);
    }

    // 2. Any remaining uncommitted tail blocks [committed .. n_blocks) come from write_ring
    const int64_t rb = dev_.write_ring.ring_blocks;
    for (int64_t b = committed; b < n_blocks; ++b) {
        const int64_t wr = b % rb;
        if (cudaMemcpyAsync(reinterpret_cast<uint8_t*>(stage.k_q) + (size_t) b * kKvSsdHalfBytes,
                            h_ring_k_q_ + (size_t) wr * kKvSsdHalfBytes, kKvSsdHalfBytes, cudaMemcpyHostToDevice, cs) != cudaSuccess ||
            cudaMemcpyAsync(reinterpret_cast<uint8_t*>(stage.v_q) + (size_t) b * kKvSsdHalfBytes,
                            h_ring_v_q_ + (size_t) wr * kKvSsdHalfBytes, kKvSsdHalfBytes, cudaMemcpyHostToDevice, cs) != cudaSuccess ||
            cudaMemcpyAsync(stage.k_scale + (size_t) b * 32, h_ring_k_scale_ + (size_t) wr * 32,
                            kKvSsdScaleBytes, cudaMemcpyHostToDevice, cs) != cudaSuccess ||
            cudaMemcpyAsync(stage.v_scale + (size_t) b * 32, h_ring_v_scale_ + (size_t) wr * 32,
                            kKvSsdScaleBytes, cudaMemcpyHostToDevice, cs) != cudaSuccess) {
            return false;
        }
    }
    return true;
}

bool KvSsdTier::read_blocks_split_host(int64_t first_block, int64_t n_blocks,
                                       uint8_t* k_dst, uint8_t* v_dst,
                                       uint16_t* k_scale_dst, uint16_t* v_scale_dst) const {
    if (!ready_ || first_block < 0 || n_blocks < 0 || first_block + n_blocks > dev_.n_blocks) return false;
    if (n_blocks == 0) return true;
    if (!k_dst || !v_dst || !k_scale_dst || !v_scale_dst) return false;

    while (h_ring_->promote_seq < h_ring_->gpu_seq && h_ring_->abort == 0) {
        basalt::platform::cpu_relax();
    }

    const int64_t committed = (int64_t) h_ring_->committed_blocks;
    const int64_t end_block = first_block + n_blocks;
    const int64_t comm_end = std::min<int64_t>(end_block, committed);

    if (first_block < comm_end) {
        const int64_t n_comm = comm_end - first_block;
        std::memcpy(k_scale_dst, h_ram_k_scale_ + (size_t) first_block * 32, (size_t) n_comm * kKvSsdScaleBytes);
        std::memcpy(v_scale_dst, h_ram_v_scale_ + (size_t) first_block * 32, (size_t) n_comm * kKvSsdScaleBytes);

        constexpr int64_t kChunk = 256;
        uint8_t* tmp_packed = static_cast<uint8_t*>(alloc_aligned_4k((size_t) kChunk * kKvSsdCodeBytes));
        if (!tmp_packed) return false;
        for (int64_t b0 = first_block; b0 < comm_end; b0 += kChunk) {
            const int64_t nb = std::min<int64_t>(kChunk, comm_end - b0);
            bool any_ssd = false;
            for (int64_t i = 0; i < nb; ++i) {
                if (h_ram_table_[b0 + i] < 0) { any_ssd = true; break; }
            }
            if (any_ssd) {
                basalt::platform::KvSsdStore::ReadReq req{(uint64_t) b0, tmp_packed, (uint32_t) nb};
                if (!const_cast<basalt::platform::KvSsdStore&>(store_).read_blocks_batch(&req, 1)) {
                    free_aligned_4k(tmp_packed);
                    return false;
                }
            }
            for (int64_t i = 0; i < nb; ++i) {
                const int64_t out_idx = (b0 - first_block) + i;
                const int32_t rsl = h_ram_table_[b0 + i];
                const uint8_t* src = (rsl >= 0) ? (h_ram_codes_ + (size_t) rsl * kKvSsdCodeBytes)
                                                : (tmp_packed + (size_t) i * kKvSsdCodeBytes);
                std::memcpy(k_dst + (size_t) out_idx * kKvSsdHalfBytes, src, kKvSsdHalfBytes);
                std::memcpy(v_dst + (size_t) out_idx * kKvSsdHalfBytes, src + kKvSsdHalfBytes, kKvSsdHalfBytes);
            }
        }
        free_aligned_4k(tmp_packed);
    }

    const int64_t tail_start = std::max<int64_t>(first_block, committed);
    if (tail_start < end_block) {
        const int64_t rb = dev_.write_ring.ring_blocks;
        if (rb <= 0 || !h_ring_k_q_ || !h_ring_v_q_ || !h_ring_k_scale_ || !h_ring_v_scale_) return false;
        for (int64_t b = tail_start; b < end_block; ++b) {
            const int64_t out_idx = b - first_block;
            const int64_t wr = b % rb;
            std::memcpy(k_dst + (size_t) out_idx * kKvSsdHalfBytes,
                        h_ring_k_q_ + (size_t) wr * kKvSsdHalfBytes, kKvSsdHalfBytes);
            std::memcpy(v_dst + (size_t) out_idx * kKvSsdHalfBytes,
                        h_ring_v_q_ + (size_t) wr * kKvSsdHalfBytes, kKvSsdHalfBytes);
            std::memcpy(k_scale_dst + (size_t) out_idx * 32,
                        h_ring_k_scale_ + (size_t) wr * 32, kKvSsdScaleBytes);
            std::memcpy(v_scale_dst + (size_t) out_idx * 32,
                        h_ring_v_scale_ + (size_t) wr * 32, kKvSsdScaleBytes);
        }
    }
    return true;
}

bool KvSsdTier::write_ring_put_block_host(int64_t block_id, const uint8_t* k_src, const uint8_t* v_src,
                                          const uint16_t* k_scale_src, const uint16_t* v_scale_src) {
    const int64_t rb = dev_.write_ring.ring_blocks;
    if (!ready_ || rb <= 0 || block_id < 0 || block_id >= dev_.n_blocks) return false;
    if (!h_ring_k_q_ || !h_ring_v_q_ || !h_ring_k_scale_ || !h_ring_v_scale_) return false;
    if (!k_src || !v_src || !k_scale_src || !v_scale_src) return false;
    const int64_t wr = block_id % rb;
    std::memcpy(const_cast<int8_t*>(h_ring_k_q_) + (size_t) wr * kKvSsdHalfBytes, k_src, kKvSsdHalfBytes);
    std::memcpy(const_cast<int8_t*>(h_ring_v_q_) + (size_t) wr * kKvSsdHalfBytes, v_src, kKvSsdHalfBytes);
    std::memcpy(const_cast<uint16_t*>(h_ring_k_scale_) + (size_t) wr * 32, k_scale_src, kKvSsdScaleBytes);
    std::memcpy(const_cast<uint16_t*>(h_ring_v_scale_) + (size_t) wr * 32, v_scale_src, kKvSsdScaleBytes);
    std::atomic_thread_fence(std::memory_order_release);
    return true;
}

KvSsdCounters KvSsdTier::counters() const {
    KvSsdCounters c{};
    if (!h_ring_) return c;
    c.ram_hits = h_ring_->total_ram_hits;
    c.ssd_misses = h_ring_->total_ssd_misses;
    c.ssd_calls = h_ring_->total_ssd_calls;
    c.ssd_io_errors = io_errors_.load(std::memory_order_acquire);
    c.using_ioring = store_.using_ioring();
    c.ioring_registered = store_.ioring_registered();
    return c;
}

bool KvSsdTier::poll_promote() {
    if (!h_ring_ || pending_promote_seq_ == 0) return false;
    if (h_ring_->abort != 0) {
        pending_promote_seq_ = 0;
        pending_promote_count_ = 0;
        return true;
    }
    if (h_ring_->ack_seq < pending_promote_seq_) return false;

    std::atomic_thread_fence(std::memory_order_acquire);
    for (uint32_t i = 0; i < pending_promote_count_; ++i) {
        const int32_t b = h_req_blocks_[i];
        if (b < 0 || b >= dev_.n_blocks) continue;
        if (h_ram_table_[b] >= 0) continue;
        const int32_t rsl = alloc_ram_slot_and_evict(b);
        std::memcpy(h_ram_codes_ + (size_t) rsl * kKvSsdCodeBytes,
                    h_staging_codes_ + (size_t) i * kKvSsdCodeBytes,
                    kKvSsdCodeBytes);
        std::atomic_thread_fence(std::memory_order_release);
        h_ram_table_[b] = rsl;
    }
    std::atomic_thread_fence(std::memory_order_release);
    h_ring_->promote_seq = pending_promote_seq_;
    pending_promote_seq_ = 0;
    pending_promote_count_ = 0;
    return true;
}

bool KvSsdTier::submit_pending_read() {
    if (!h_ring_ || pending_promote_seq_ != 0) return false;
    const uint32_t cur_seq = h_ring_->req_seq;
    if (cur_seq == worker_last_seq_) return false;

    std::atomic_thread_fence(std::memory_order_acquire);
    const uint32_t n_req = h_ring_->req_count;

    // GPU warps append SSD misses via atomicAdd in arbitrary order, scrambling contiguous QSA block runs.
    // Sort (block_id, vram_slot) pairs by block_id so adjacent blocks coalesce into multi-block NVMe reads
    // (up to 64 KiB) while preserving the 1:1 mapping for ssd_copy_staging_kernel and poll_promote().
    if (n_req > 1) {
        thread_local std::vector<std::pair<int32_t, int32_t>> sort_buf;
        sort_buf.resize(n_req);
        for (uint32_t i = 0; i < n_req; ++i) {
            sort_buf[i] = {h_req_blocks_[i], h_req_vram_slots_[i]};
        }
        std::sort(sort_buf.begin(), sort_buf.end(),
                  [](const std::pair<int32_t, int32_t>& a, const std::pair<int32_t, int32_t>& b) {
                      return a.first < b.first;
                  });
        for (uint32_t i = 0; i < n_req; ++i) {
            h_req_blocks_[i] = sort_buf[i].first;
            h_req_vram_slots_[i] = sort_buf[i].second;
        }
    }

    // Coalesce contiguous block runs (e.g. blocks b, b+1, b+2...) into larger NVMe reads (up to 64 KiB)
    // because staging_codes[i..i+run-1] are already contiguous in memory.
    worker_reqs_.clear();
    for (uint32_t i = 0; i < n_req; ) {
        const uint64_t start_blk = (uint64_t) h_req_blocks_[i];
        uint8_t* dst = h_staging_codes_ + (size_t) i * kKvSsdCodeBytes;
        uint32_t run = 1;
        while (i + run < n_req &&
               (uint64_t) h_req_blocks_[i + run] == start_blk + run &&
               run < 16u) {
            ++run;
        }
        worker_reqs_.push_back({start_blk, dst, run});
        i += run;
    }
    worker_nvme_reqs_ += worker_reqs_.size();

    inflight_seq_ = cur_seq;
    inflight_count_ = n_req;
    inflight_submit_ok_ = store_.submit_read_batch(worker_reqs_.data(), worker_reqs_.size());
    return true;
}

void KvSsdTier::finish_pending_read() {
    const bool ok = inflight_submit_ok_ && store_.wait_read_batch();
    if (!ok) {
        io_errors_.fetch_add(1, std::memory_order_relaxed);
        h_ring_->abort = 1;
        std::atomic_thread_fence(std::memory_order_release);
        worker_last_seq_ = inflight_seq_;
        return;
    }
    // Wake GPU immediately (zero extra latency!) and defer RAM L2 promotion until ack_seq arrives.
    std::atomic_thread_fence(std::memory_order_release);
    h_ring_->done_seq = inflight_seq_;
    worker_last_seq_ = inflight_seq_;
    pending_promote_seq_ = inflight_seq_;
    pending_promote_count_ = inflight_count_;
}

}  // namespace basalt::kernels
