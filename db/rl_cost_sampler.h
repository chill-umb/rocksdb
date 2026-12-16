//  Copyright (c) Meta Platforms, Inc. and affiliates.
//  This source code is licensed under both the GPLv2 (found in the
//  COPYING file in the root directory) and Apache 2.0 License
//  (found in the LICENSE.Apache file in the root directory).
//
// Research fork (host log schema 5, 2026-12-15; schema 6, 2026-12-16: L0-only
// positive-probe and run-seek subsets kProbePosL0 and kRunSeekL0):
// sampled timings of the foreground steps the cost model prices, so a run
// can measure its own prices instead of a separate calibration.
//
// With stride N > 0, one in N Gets, Puts and forward user seeks (per thread,
// per kind) is timed; a kind whose current bucket has fewer than
// its rare threshold of samples since the last drain is sampled one in
// rare_stride (default 8) instead, so a rare background state still gathers
// samples. The threshold is kRareThreshold (64) for Gets and Puts and
// kRareThresholdScan (4) for scans: a sampled scan times many Next calls, so
// scans at one in 8 cost W1 about 0.8% (gate zcgate-20261215, 2026-12-15).
// Each sample lands in the bucket of the background jobs running when it
// began:
//   quiet  no flush or compaction (trivial moves are not counted)
//   l0     one merge sourced at L0, nothing else
//   deep   one merge sourced deeper, nothing else
//   flush  one flush, nothing else
//   multi  two or more jobs (multi_jobs adds the job count per unit)
// The jobs are counted by the host log's listener (RLHostLog), so without a
// host log every sample is quiet.
//
// Gets alternate: even samples time the Get alone (get_clean); odd ones also
// time its memtable lookup and each table probe (get_timed), so the extra
// time inner timers add can be measured, not assumed. A probe whose table
// reopened is not a probe sample (its time is the reopen's); a probe is
// neg when the filter rejected the key and pos when it passed (a block was
// read). get_fixed is the Get's time less its timed parts and one clock read
// per timed part. Scans: the whole DBIter seek (scan_seek), each sorted
// run's seek inside it (run_seek; a run whose table reopened is left out),
// and the time spent inside one in next_stride (default 16) of the scan's
// Next calls over the entries those calls reached (returned plus hidden
// steps; the time between calls, the application's, is not counted). The
// first timed call's position rotates from one sampled scan to the next, so
// every position in a scan is timed equally often and short scans are timed
// too. Put: DBImpl::WriteImpl less any write
// delay; a write delayed kStallNanos or more is not sampled. set_options:
// every SetOptions the controller host applies, timed whenever the stride
// is positive.
//
// Every interval is read on steady_clock and less one clock read
// (clk_ns, the median gap of consecutive reads, measured when the host log
// opens). Process-wide relaxed atomics, like RLReadCounters: db_bench runs
// one DB per process. Stride 0 (the default, and always for native runs)
// samples nothing and costs one relaxed load per operation. Tests call
// Reset().

#pragma once

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>

#include "db/rl_read_counters.h"
#include "rocksdb/rocksdb_namespace.h"

namespace ROCKSDB_NAMESPACE {

enum class RLCostBucket : int {
  kQuiet = 0,
  kL0Only = 1,
  kDeepOnly = 2,
  kFlushOnly = 3,
  kMulti = 4,
  kCount = 5
};

enum class RLCostMetric : int {
  kGetClean = 0,       // a Get, outer timer only (even samples)
  kGetTimed = 1,       // a Get with its inner timers (odd samples)
  kGetInnerCalls = 2,  // count: inner timed parts of the odd samples
  kMemtable = 3,       // memtable + immutable memtables lookup (odd)
  kProbeNeg = 4,       // one table probe, filter rejected (odd)
  kProbePos = 5,       // one table probe, filter passed (odd)
  kProbeNegL0 = 6,     // kProbeNeg at L0 only (a diagnostic subset)
  kGetFixed = 7,       // odd Get less its timed parts and their clock reads
  kRunSeek = 8,        // one sorted run's seek in a sampled scan
  kScanSeekTotal = 9,  // a sampled scan's whole DBIter seek
  kScanSteps = 10,     // time inside a sampled scan's Next calls; count =
                       // entries returned by them + hidden steps
  kPut = 11,           // DBImpl::WriteImpl less write delay (not stalled)
  kSetOptions = 12,    // the controller host's SetOptions
  kProbePosL0 = 13,    // kProbePos at L0 only (schema 6, 2026-12-16)
  kRunSeekL0 = 14,     // kRunSeek at L0 only (schema 6, 2026-12-16)
  kCount = 15
};

enum class RLCostOp : int { kGet = 0, kScan = 1, kPut = 2, kCount = 3 };

enum class RLJobKind : int { kL0 = 0, kDeep = 1, kFlush = 2 };

struct RLCostSnapshot {
  static constexpr int kMetrics = static_cast<int>(RLCostMetric::kCount);
  static constexpr int kBuckets = static_cast<int>(RLCostBucket::kCount);
  uint64_t nanos[kMetrics][kBuckets] = {};
  uint64_t count[kMetrics][kBuckets] = {};
  uint64_t multi_jobs[kMetrics] = {};
};

// A sampled Get's inner timings (odd samples only), reached by Version::Get
// through the thread's context pointer.
struct RLGetSampleCtx {
  RLCostBucket bucket = RLCostBucket::kQuiet;
  uint64_t mt_nanos = 0;
  uint64_t probe_nanos = 0;
  uint64_t reopen_nanos = 0;
  uint64_t inner_calls = 0;
};

// A sampled scan's seek in progress, reached by the run seeks inside it.
struct RLScanSampleCtx {
  RLCostBucket bucket = RLCostBucket::kQuiet;
};

class RLCostSampler {
 public:
  static constexpr int kMetrics = RLCostSnapshot::kMetrics;
  static constexpr int kBuckets = RLCostSnapshot::kBuckets;
  static constexpr int kOps = static_cast<int>(RLCostOp::kCount);
  static constexpr uint64_t kRareThreshold = 64;
  static constexpr uint64_t kRareThresholdScan = 4;
  static constexpr uint32_t kDefaultNextStride = 16;
  static constexpr uint64_t kDefaultRareStride = 8;
  static constexpr uint64_t kStallNanos = 50000;
  static constexpr uint64_t kMaxClockPairNanos = 500;

  static uint64_t Now() {
    return static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now().time_since_epoch())
            .count());
  }
  // t1 - t0 less one clock read, never below 0.
  static uint64_t Elapsed(uint64_t t0, uint64_t t1) {
    const uint64_t d = t1 > t0 ? t1 - t0 : 0;
    const uint64_t clk = clock_pair_ns_.load(std::memory_order_relaxed);
    return d > clk ? d - clk : 0;
  }

  static void SetStride(uint64_t stride) {
    stride_.store(stride, std::memory_order_relaxed);
  }
  static uint64_t Stride() { return stride_.load(std::memory_order_relaxed); }
  static bool Enabled() { return Stride() > 0; }
  static void SetRareStride(uint64_t stride) {
    rare_stride_.store(std::max<uint64_t>(stride, 1),
                       std::memory_order_relaxed);
  }
  // One in next_stride Next calls of a sampled scan is timed (tests set 1).
  static void SetNextStride(uint32_t stride) {
    next_stride_.store(std::max<uint32_t>(stride, 1),
                       std::memory_order_relaxed);
  }
  static uint32_t NextStride() {
    return next_stride_.load(std::memory_order_relaxed);
  }
  // A sampled scan's first timed Next: rotates over [0, stride) from one
  // sampled scan to the next on this thread.
  static uint32_t NextScanPhase(uint32_t stride) {
    return tls_.next_phase++ % stride;
  }

  // Measures clk_ns: the median gap of 10,000 consecutive clock reads,
  // clamped to [0, kMaxClockPairNanos]. About 0.2 ms.
  static void CalibrateClockPair();
  static void SetClockPairNanos(uint64_t ns) {
    clock_pair_ns_.store(std::min(ns, kMaxClockPairNanos),
                         std::memory_order_relaxed);
  }
  static uint64_t ClockPairNanos() {
    return clock_pair_ns_.load(std::memory_order_relaxed);
  }

  // The running background jobs, one 16-bit count per kind in one word.
  static void OnJobBegin(RLJobKind kind) {
    active_.fetch_add(uint64_t{1} << Shift(kind), std::memory_order_relaxed);
  }
  static void OnJobEnd(RLJobKind kind) {
    active_.fetch_sub(uint64_t{1} << Shift(kind), std::memory_order_relaxed);
  }
  static uint32_t ActiveJobs() {
    const uint64_t v = active_.load(std::memory_order_relaxed);
    return static_cast<uint32_t>((v & 0xffff) + ((v >> 16) & 0xffff) +
                                 ((v >> 32) & 0xffff));
  }
  static RLCostBucket CurrentBucket() {
    const uint64_t v = active_.load(std::memory_order_relaxed);
    const uint64_t l0 = v & 0xffff;
    const uint64_t deep = (v >> 16) & 0xffff;
    const uint64_t flush = (v >> 32) & 0xffff;
    const uint64_t n = l0 + deep + flush;
    if (n == 0) {
      return RLCostBucket::kQuiet;
    }
    if (n >= 2) {
      return RLCostBucket::kMulti;
    }
    return l0 ? RLCostBucket::kL0Only
              : (deep ? RLCostBucket::kDeepOnly : RLCostBucket::kFlushOnly);
  }

  // Whether this operation is sampled: 0 no; 1 or 2 yes (alternating, per
  // thread and kind: 2 first). For a Get, 2 means "with inner timers".
  static int Decide(RLCostOp op, RLCostBucket* bucket) {
    const uint64_t base = stride_.load(std::memory_order_relaxed);
    if (base == 0) {
      return 0;
    }
    return DecideSlow(op, base, bucket);
  }

  static void Record(RLCostMetric metric, RLCostBucket bucket, uint64_t nanos,
                     uint64_t count = 1) {
    const int m = static_cast<int>(metric);
    const int b = static_cast<int>(bucket);
    nanos_[m][b].fetch_add(nanos, std::memory_order_relaxed);
    count_[m][b].fetch_add(count, std::memory_order_relaxed);
    if (bucket == RLCostBucket::kMulti) {
      multi_jobs_[m].fetch_add(uint64_t{ActiveJobs()} * count,
                               std::memory_order_relaxed);
    }
  }

  // Moves every accumulator into *out (zeroing it here) and restarts the
  // rare-bucket counts. True when any count was positive.
  static bool Drain(RLCostSnapshot* out);

  // Zeroes everything: accumulators, job counts, strides (stride 0, rare
  // stride 8, Next stride 16), clk_ns and the calling thread's sampling
  // position. For tests.
  static void Reset();

  // The calling thread's sampled Get (odd samples) and scan seek, if any.
  static RLGetSampleCtx* CurrentGet() { return tls_.get; }
  static RLScanSampleCtx* CurrentScan() { return tls_.scan; }

  // Set by DelayWrite: the time this thread's write waited (nanos).
  static void AddPutDelay(uint64_t ns) { tls_.put_delay_ns += ns; }

 private:
  friend class RLGetCostScope;
  friend class RLScanSeekCostScope;
  friend class RLRunSeekCostScope;
  friend class RLPutCostScope;

  struct Tls {
    uint32_t tick[kOps] = {};
    uint32_t coarse[kOps] = {};
    uint64_t samples[kOps] = {};
    RLGetSampleCtx* get = nullptr;
    RLScanSampleCtx* scan = nullptr;
    bool in_run_seek = false;
    uint64_t put_delay_ns = 0;
    uint32_t next_phase = 0;
  };

  static int Shift(RLJobKind kind) { return 16 * static_cast<int>(kind); }

  static int DecideSlow(RLCostOp op, uint64_t base, RLCostBucket* bucket) {
    Tls& s = tls_;
    const int o = static_cast<int>(op);
    const uint64_t fine =
        std::min(base, rare_stride_.load(std::memory_order_relaxed));
    if (++s.tick[o] < fine) {
      return 0;
    }
    s.tick[o] = 0;
    const RLCostBucket b = CurrentBucket();
    std::atomic<uint64_t>& taken = taken_[o][static_cast<int>(b)];
    const uint64_t threshold =
        op == RLCostOp::kScan ? kRareThresholdScan : kRareThreshold;
    if (taken.load(std::memory_order_relaxed) >= threshold) {
      const uint64_t ratio = base / fine;
      if (++s.coarse[o] < ratio) {
        return 0;
      }
      s.coarse[o] = 0;
    }
    taken.fetch_add(1, std::memory_order_relaxed);
    *bucket = b;
    return (++s.samples[o] & 1) ? 2 : 1;
  }

  // Defined in db/rl_controller_host.cc.
  static std::atomic<uint64_t> stride_;
  static std::atomic<uint64_t> rare_stride_;
  static std::atomic<uint32_t> next_stride_;
  static std::atomic<uint64_t> clock_pair_ns_;
  static std::atomic<uint64_t> active_;
  static std::atomic<uint64_t> nanos_[kMetrics][kBuckets];
  static std::atomic<uint64_t> count_[kMetrics][kBuckets];
  static std::atomic<uint64_t> multi_jobs_[kMetrics];
  static std::atomic<uint64_t> taken_[kOps][kBuckets];
  static thread_local Tls tls_;
};

// DBImpl::GetImpl: times one sampled Get; odd samples expose their context
// to Version::Get for the probe timings.
class RLGetCostScope {
 public:
  RLGetCostScope() {
    mode_ = RLCostSampler::Decide(RLCostOp::kGet, &ctx_.bucket);
    if (mode_ == 0) {
      return;
    }
    if (mode_ == 2) {
      prev_ = RLCostSampler::tls_.get;
      RLCostSampler::tls_.get = &ctx_;
    }
    start_ = RLCostSampler::Now();
  }
  ~RLGetCostScope() {
    if (mode_ == 0) {
      return;
    }
    const uint64_t dt = RLCostSampler::Elapsed(start_, RLCostSampler::Now());
    const RLCostBucket b = ctx_.bucket;
    if (mode_ == 1) {
      RLCostSampler::Record(RLCostMetric::kGetClean, b, dt);
      return;
    }
    RLCostSampler::tls_.get = prev_;
    RLCostSampler::Record(RLCostMetric::kGetTimed, b, dt);
    RLCostSampler::Record(RLCostMetric::kGetInnerCalls, b, 0,
                          ctx_.inner_calls);
    const uint64_t accounted =
        ctx_.mt_nanos + ctx_.probe_nanos + ctx_.reopen_nanos +
        ctx_.inner_calls * RLCostSampler::ClockPairNanos();
    RLCostSampler::Record(RLCostMetric::kGetFixed, b,
                          dt > accounted ? dt - accounted : 0);
  }
  RLGetCostScope(const RLGetCostScope&) = delete;
  RLGetCostScope& operator=(const RLGetCostScope&) = delete;

  // The inner-timed context, or nullptr when this Get times no parts.
  RLGetSampleCtx* inner() { return mode_ == 2 ? &ctx_ : nullptr; }

 private:
  int mode_ = 0;
  RLGetSampleCtx ctx_;
  RLGetSampleCtx* prev_ = nullptr;
  uint64_t start_ = 0;
};

// DBIter's seek of a sampled scan: exposes the scan to the run seeks inside
// it and times the whole seek.
class RLScanSeekCostScope {
 public:
  RLScanSeekCostScope(bool sampled, RLCostBucket bucket) : active_(sampled) {
    if (!active_) {
      return;
    }
    ctx_.bucket = bucket;
    prev_ = RLCostSampler::tls_.scan;
    RLCostSampler::tls_.scan = &ctx_;
    start_ = RLCostSampler::Now();
  }
  ~RLScanSeekCostScope() {
    if (!active_) {
      return;
    }
    const uint64_t dt = RLCostSampler::Elapsed(start_, RLCostSampler::Now());
    RLCostSampler::tls_.scan = prev_;
    RLCostSampler::Record(RLCostMetric::kScanSeekTotal, ctx_.bucket, dt);
  }
  RLScanSeekCostScope(const RLScanSeekCostScope&) = delete;
  RLScanSeekCostScope& operator=(const RLScanSeekCostScope&) = delete;

 private:
  const bool active_;
  RLScanSampleCtx ctx_;
  RLScanSampleCtx* prev_ = nullptr;
  uint64_t start_ = 0;
};

// One sorted run's seek inside a sampled scan's seek (a LevelIterator's, or
// an L0 table's). The outermost scope on the thread times it; a table seek
// inside a level's is part of the level's.
class RLRunSeekCostScope {
 public:
  RLRunSeekCostScope(bool counted, int level) {
    if (!counted || !RLCostSampler::Enabled()) {
      return;
    }
    RLScanSampleCtx* scan = RLCostSampler::tls_.scan;
    if (scan == nullptr || RLCostSampler::tls_.in_run_seek) {
      return;
    }
    scan_ = scan;
    level_ = level;
    reopens0_ = RLReadCounters::Get(level, RLReadCounter::kIterReopen);
    RLCostSampler::tls_.in_run_seek = true;
    start_ = RLCostSampler::Now();
  }
  ~RLRunSeekCostScope() {
    if (scan_ == nullptr) {
      return;
    }
    const uint64_t dt = RLCostSampler::Elapsed(start_, RLCostSampler::Now());
    RLCostSampler::tls_.in_run_seek = false;
    if (RLReadCounters::Get(level_, RLReadCounter::kIterReopen) == reopens0_) {
      RLCostSampler::Record(RLCostMetric::kRunSeek, scan_->bucket, dt);
      if (level_ == 0) {
        RLCostSampler::Record(RLCostMetric::kRunSeekL0, scan_->bucket, dt);
      }
    }
  }
  RLRunSeekCostScope(const RLRunSeekCostScope&) = delete;
  RLRunSeekCostScope& operator=(const RLRunSeekCostScope&) = delete;

 private:
  RLScanSampleCtx* scan_ = nullptr;
  int level_ = -1;
  uint64_t reopens0_ = 0;
  uint64_t start_ = 0;
};

// DBImpl::WriteImpl: times one sampled write, less its write delay.
class RLPutCostScope {
 public:
  RLPutCostScope() {
    active_ = RLCostSampler::Decide(RLCostOp::kPut, &bucket_) != 0;
    if (!active_) {
      return;
    }
    prev_delay_ = RLCostSampler::tls_.put_delay_ns;
    RLCostSampler::tls_.put_delay_ns = 0;
    start_ = RLCostSampler::Now();
  }
  ~RLPutCostScope() {
    if (!active_) {
      return;
    }
    const uint64_t dt = RLCostSampler::Elapsed(start_, RLCostSampler::Now());
    const uint64_t delay = RLCostSampler::tls_.put_delay_ns;
    RLCostSampler::tls_.put_delay_ns = prev_delay_ + delay;
    if (delay < RLCostSampler::kStallNanos) {
      RLCostSampler::Record(RLCostMetric::kPut, bucket_,
                            dt > delay ? dt - delay : 0);
    }
  }
  RLPutCostScope(const RLPutCostScope&) = delete;
  RLPutCostScope& operator=(const RLPutCostScope&) = delete;

 private:
  bool active_ = false;
  RLCostBucket bucket_ = RLCostBucket::kQuiet;
  uint64_t prev_delay_ = 0;
  uint64_t start_ = 0;
};

}  // namespace ROCKSDB_NAMESPACE
