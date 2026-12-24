// src/models/qwen4exp/kernels/kv_ssd_shared.hpp - what every KvSsdTier of the process shares: the pinned RAM L2 pool and
// the I/O worker threads, with the 4 KiB-aligned device-mapped allocations. Included by kv_ssd_tier_host.cpp alone.
#pragma once

#include "basalt/log.hpp"
#include "basalt/models/qwen4exp/kernels/kv_ssd_tier.hpp"
#include "basalt/platform/compiler.hpp"
#include "basalt/platform/direct_file.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <thread>
#include <unordered_map>
#include <vector>

namespace basalt::kernels {

inline void* alloc_aligned_4k(size_t bytes) {
    const size_t rounded = (bytes + 4095u) & ~size_t(4095u);
    return basalt::platform::DirectFile::alloc_aligned(rounded);
}

inline void free_aligned_4k(void* p) {
    basalt::platform::DirectFile::free_aligned(p);
}

template <typename T>
bool alloc_mapped_4k(size_t count, T*& h_out, T*& d_out) {
    const size_t bytes = (count * sizeof(T) + 4095u) & ~size_t(4095u);
    void* h = alloc_aligned_4k(bytes);
    if (!h) return false;
    std::memset(h, 0, bytes);
    if (cudaHostRegister(h, bytes, cudaHostRegisterMapped | cudaHostRegisterPortable) != cudaSuccess) {
        free_aligned_4k(h);
        return false;
    }
    void* d = nullptr;
    if (cudaHostGetDevicePointer(&d, h, 0) != cudaSuccess) {
        cudaHostUnregister(h);
        free_aligned_4k(h);
        return false;
    }
    h_out = static_cast<T*>(h);
    d_out = static_cast<T*>(d);
    return true;
}

template <typename T>
void free_mapped_4k(T*& h, T*& d) {
    if (h) {
        cudaHostUnregister(h);
        free_aligned_4k(h);
        h = nullptr;
        d = nullptr;
    }
}

// Process-wide shared RAM L2 pool across all QSA layers (MFlashKV §6.1-6.2):
// retrieval-heavy layers naturally claim more RAM L2 slots while local/sliding-window layers use fewer.
class KvSsdSharedRamPool {
public:
    static KvSsdSharedRamPool& get() {
        static KvSsdSharedRamPool p;
        return p;
    }

    bool acquire(int64_t total_slots, uint8_t*& h_out, uint8_t*& d_out, int64_t& actual_slots) {
        std::lock_guard<std::mutex> lk(mu_);
        if (ref_count_ == 0) {
            const int64_t want = std::max<int64_t>(1024, total_slots);
            if (!alloc_mapped_4k<uint8_t>((size_t) want * kKvSsdCodeBytes, h_codes_, d_codes_)) {
                return false;
            }
            n_slots_ = want;
            slot_owner_.assign((size_t) want, nullptr);
            slot_block_.assign((size_t) want, -1);
            slot_ref_.assign((size_t) want, 0);
            slot_dirty_.assign((size_t) want, 0);
            hand_ = 0;
        }
        ++ref_count_;
        h_out = h_codes_;
        d_out = d_codes_;
        actual_slots = n_slots_;
        return true;
    }

    void release_owner(KvSsdTier* owner) {
        std::lock_guard<std::mutex> lk(mu_);
        for (int64_t i = 0; i < n_slots_; ++i) {
            if (slot_owner_[(size_t) i] == owner) {
                slot_owner_[(size_t) i] = nullptr;
                slot_block_[(size_t) i] = -1;
                slot_ref_[(size_t) i] = 0;
                slot_dirty_[(size_t) i] = 0;
            }
        }
        if (ref_count_ > 0 && --ref_count_ == 0) {
            free_mapped_4k(h_codes_, d_codes_);
            n_slots_ = 0;
            slot_owner_.clear();
            slot_block_.clear();
            slot_ref_.clear();
            slot_dirty_.clear();
            hand_ = 0;
        }
    }

    void clear_owner(KvSsdTier* owner) {
        std::lock_guard<std::mutex> lk(mu_);
        for (int64_t i = 0; i < n_slots_; ++i) {
            if (slot_owner_[(size_t) i] == owner) {
                slot_owner_[(size_t) i] = nullptr;
                slot_block_[(size_t) i] = -1;
                slot_ref_[(size_t) i] = 0;
                slot_dirty_[(size_t) i] = 0;
            }
        }
    }

    int32_t alloc_slot_and_evict(KvSsdTier* owner, int32_t new_block, bool dirty) {
        std::lock_guard<std::mutex> lk(mu_);
        const int64_t n = n_slots_;
        for (;;) {
            const int64_t idx = hand_;
            hand_ = (hand_ + 1) % n;
            if (slot_owner_[(size_t) idx] == nullptr || slot_block_[(size_t) idx] < 0) {
                slot_owner_[(size_t) idx] = owner;
                slot_block_[(size_t) idx] = new_block;
                slot_ref_[(size_t) idx] = 1;
                slot_dirty_[(size_t) idx] = dirty ? 1 : 0;
                return (int32_t) idx;
            }
            if (slot_ref_[(size_t) idx] == 0) {
                KvSsdTier* prev = slot_owner_[(size_t) idx];
                const int32_t old = slot_block_[(size_t) idx];
                const bool was_dirty = slot_dirty_[(size_t) idx] != 0;
                if (prev != nullptr && old >= 0) prev->on_shared_evict(old, (int32_t) idx, was_dirty);
                slot_owner_[(size_t) idx] = owner;
                slot_block_[(size_t) idx] = new_block;
                slot_ref_[(size_t) idx] = 1;
                slot_dirty_[(size_t) idx] = dirty ? 1 : 0;
                return (int32_t) idx;
            }
            slot_ref_[(size_t) idx] = 0;
        }
    }

    ~KvSsdSharedRamPool() {
        free_mapped_4k(h_codes_, d_codes_);
    }

private:
    std::mutex mu_;
    int ref_count_ = 0;
    int64_t n_slots_ = 0;
    uint8_t* h_codes_ = nullptr;
    uint8_t* d_codes_ = nullptr;
    std::vector<KvSsdTier*> slot_owner_;
    std::vector<int32_t> slot_block_;
    std::vector<uint8_t> slot_ref_;
    std::vector<uint8_t> slot_dirty_;
    int64_t hand_ = 0;
};

// Sharded CPU I/O worker pool for all active KvSsdTier instances.
// Each KvSsdTier is pinned to one shard (round-robin on add) so multi-slot batches (e.g. 10 slots
// resolving the same QSA layer simultaneously) dispatch Windows IoRing SubmitIoRing IRPs in parallel
// across CPU cores instead of serializing on a single core's ~270K IOPS NTFS/NVMe dispatch ceiling.
class KvSsdSharedWorker {
public:
    static constexpr int kMaxShards = 4;

    static KvSsdSharedWorker& get() {
        static KvSsdSharedWorker w;
        return w;
    }

    void add(KvSsdTier* t) {
        const int sid = next_shard_.fetch_add(1, std::memory_order_relaxed) % kMaxShards;
        Shard& sh = shards_[sid];
        {
            std::lock_guard<std::mutex> lk(map_mu_);
            tier_shard_[t] = sid;
        }
        std::lock_guard<std::mutex> lk(sh.mu);
        sh.tiers.push_back(t);
        if (!sh.running) {
            sh.stop.store(false, std::memory_order_release);
            sh.running = true;
            sh.th = std::thread(&KvSsdSharedWorker::loop, this, sid);
        } else {
            sh.cv.notify_one();
        }
    }

    void remove(KvSsdTier* t) {
        int sid = -1;
        {
            std::lock_guard<std::mutex> lk(map_mu_);
            auto it = tier_shard_.find(t);
            if (it != tier_shard_.end()) {
                sid = it->second;
                tier_shard_.erase(it);
            }
        }
        if (sid < 0) return;
        Shard& sh = shards_[sid];
        std::thread to_join;
        {
            std::lock_guard<std::mutex> lk(sh.mu);
            sh.tiers.erase(std::remove(sh.tiers.begin(), sh.tiers.end(), t), sh.tiers.end());
            if (sh.tiers.empty() && sh.running) {
                sh.stop.store(true, std::memory_order_release);
                sh.running = false;
                to_join = std::move(sh.th);
                sh.cv.notify_one();
            }
        }
        if (to_join.joinable()) to_join.join();
    }

    ~KvSsdSharedWorker() {
        for (int s = 0; s < kMaxShards; ++s) {
            {
                std::lock_guard<std::mutex> lk(shards_[s].mu);
                shards_[s].stop.store(true, std::memory_order_release);
            }
            shards_[s].cv.notify_one();
        }
        for (int s = 0; s < kMaxShards; ++s) {
            if (shards_[s].th.joinable()) shards_[s].th.join();
        }
    }

private:
    struct Shard {
        std::mutex mu;
        std::condition_variable cv;
        std::vector<KvSsdTier*> tiers;
        std::atomic<bool> stop{false};
        bool running = false;
        std::thread th;

        // Per-shard timing accumulators protected by stat_mu_ when snapshotting every 10 s.
        double io_ms = 0.0;
        double promote_ms = 0.0;
        double submit_ms = 0.0;
        double wait_ms = 0.0;
        uint64_t io_rounds = 0;
    };

    void maybe_log_stats() {
        using Clk = std::chrono::steady_clock;
        std::unique_lock<std::mutex> lk(stat_mu_, std::try_to_lock);
        if (!lk.owns_lock()) return;
        const Clk::time_point now_tp = Clk::now();
        if (!stat_init_) {
            stat_at_ = now_tp;
            stat_init_ = true;
            return;
        }
        if (now_tp - stat_at_ < std::chrono::seconds(10)) return;

        KvSsdCounters now{};
        uint64_t nvme_now = 0;
        int total_tiers = 0;
        int reg_tiers = 0;
        int active_shards = 0;
        double max_io_ms = 0.0, max_submit_ms = 0.0, max_wait_ms = 0.0, max_promote_ms = 0.0;
        uint64_t max_rounds = 0;

        for (int s = 0; s < kMaxShards; ++s) {
            Shard& sh = shards_[s];
            std::lock_guard<std::mutex> slk(sh.mu);
            if (!sh.tiers.empty()) ++active_shards;
            for (KvSsdTier* t : sh.tiers) {
                const KvSsdCounters c = t->counters();
                now.ram_hits += c.ram_hits;
                now.ssd_misses += c.ssd_misses;
                now.ssd_calls += c.ssd_calls;
                nvme_now += t->worker_nvme_requests();
                ++total_tiers;
                if (c.ioring_registered) ++reg_tiers;
            }
            if (sh.io_ms > max_io_ms) max_io_ms = sh.io_ms;
            if (sh.submit_ms > max_submit_ms) max_submit_ms = sh.submit_ms;
            if (sh.wait_ms > max_wait_ms) max_wait_ms = sh.wait_ms;
            if (sh.promote_ms > max_promote_ms) max_promote_ms = sh.promote_ms;
            if (sh.io_rounds > max_rounds) max_rounds = sh.io_rounds;
            sh.io_ms = sh.promote_ms = sh.submit_ms = sh.wait_ms = 0.0;
            sh.io_rounds = 0;
        }

        const uint64_t nvme = nvme_now - std::min(nvme_now, nvme_last_);
        const double secs = std::chrono::duration<double>(now_tp - stat_at_).count();
        const uint64_t ram = now.ram_hits - std::min(now.ram_hits, stat_last_.ram_hits);
        const uint64_t ssd = now.ssd_misses - std::min(now.ssd_misses, stat_last_.ssd_misses);
        if (ram + ssd > 0) {
            const double mib = (double) ssd * kKvSsdCodeBytes / 1048576.0;
            basalt::log::info("basalt", "KV SSD %.0fs: VRAM misses %llu from RAM L2, %llu from SSD (%.0f%%, "
                              "%.1f MiB, %.1f MiB/s) in %llu rounds; SSD wait %.0f ms (%.1f%% of the time, "
                              "%.2f ms a round; split: SSD %.0f ms, submit %.0f ms, RAM promote %.0f ms; "
                              "%.1f NVMe requests/round; workers=%d, reg=%d/%d)",
                              secs, (unsigned long long) ram, (unsigned long long) ssd,
                              100.0 * (double) ssd / (double) (ram + ssd), mib, mib / secs,
                              (unsigned long long) max_rounds, max_io_ms, 100.0 * max_io_ms / (secs * 1000.0),
                              max_rounds ? max_io_ms / (double) max_rounds : 0.0,
                              max_wait_ms, max_submit_ms, max_promote_ms,
                              max_rounds ? (double) nvme / (double) max_rounds : 0.0,
                              active_shards, reg_tiers, total_tiers);
        }
        stat_last_ = now;
        nvme_last_ = nvme_now;
        stat_at_ = now_tp;
    }

    void loop(int sid) {
        Shard& sh = shards_[sid];
        int idle_spins = 0;
        bool sleeping = false;
        std::vector<KvSsdTier*> inflight;
        inflight.reserve(32);
        using Clk = std::chrono::steady_clock;
        Clk::time_point idle_since{};
        auto ms_since = [](Clk::time_point a) {
            return std::chrono::duration<double, std::milli>(Clk::now() - a).count();
        };
        while (!sh.stop.load(std::memory_order_acquire)) {
            bool did_work = false;
            inflight.clear();
            {
                std::lock_guard<std::mutex> lk(sh.mu);
                const Clk::time_point t0 = Clk::now();
                double r_promote = 0.0, r_submit = 0.0;
                for (KvSsdTier* t : sh.tiers) {
                    if (t->promote_pending()) {
                        const Clk::time_point tp = Clk::now();
                        if (t->poll_promote()) did_work = true;
                        r_promote += ms_since(tp);
                    }
                    const Clk::time_point ts = Clk::now();
                    if (t->submit_pending_read()) {
                        inflight.push_back(t);
                        did_work = true;
                        r_submit += ms_since(ts);
                    }
                }
                const Clk::time_point tw = Clk::now();
                for (KvSsdTier* t : inflight) {
                    t->finish_pending_read();
                }
                if (!inflight.empty()) {
                    sh.wait_ms += ms_since(tw);
                    sh.submit_ms += r_submit;
                    sh.io_ms += ms_since(t0);
                    ++sh.io_rounds;
                }
                sh.promote_ms += r_promote;
            }
            if (sid == 0) {
                maybe_log_stats();
            }
            if (did_work) {
                idle_spins = 0;
                sleeping = false;
            } else if (sleeping) {
                std::unique_lock<std::mutex> lk(sh.mu);
                sh.cv.wait_for(lk, std::chrono::milliseconds(15), [&] {
                    return sh.stop.load(std::memory_order_acquire);
                });
            } else {
                ++idle_spins;
                if (idle_spins < 4000) {
                    basalt::platform::cpu_relax();
                } else {
                    if (idle_spins == 4000) {
                        idle_since = Clk::now();
                    } else if ((idle_spins & 255) == 0 &&
                               Clk::now() - idle_since >= std::chrono::seconds(2)) {
                        sleeping = true;
                        continue;
                    }
                    std::this_thread::yield();
                }
            }
        }
    }

    Shard shards_[kMaxShards];
    std::atomic<int> next_shard_{0};
    std::mutex map_mu_;
    std::unordered_map<KvSsdTier*, int> tier_shard_;

    std::mutex stat_mu_;
    bool stat_init_ = false;
    std::chrono::steady_clock::time_point stat_at_{};
    KvSsdCounters stat_last_{};
    uint64_t nvme_last_ = 0;
};

}  // namespace basalt::kernels
