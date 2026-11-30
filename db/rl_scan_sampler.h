//  Copyright (c) Meta Platforms, Inc. and affiliates.
//  This source code is licensed under both the GPLv2 (found in the
//  COPYING file in the root directory) and Apache 2.0 License
//  (found in the LICENSE.Apache file in the root directory).
//
// Research fork (live read-model inputs, host log schema 4, 2026-11-29):
// sampled user scans, the live source of where scans land and how far they
// run. With stride N > 0, one in N forward user seeks (Seek, SeekToFirst) is
// followed until the scan ends (the iterator's next seek, a reverse step, or
// its destruction), and one sample is queued:
//   start     the key position of the seek target (0 for SeekToFirst)
//   end       the key position of the last entry the scan returned (start if
//             it returned none)
//   returned  entries the scan returned (positions it was valid at)
//   hidden    hidden entries it stepped over (the per-level hidden-step count
//             of RLReadCounters, D-23/D-24, for this scan alone)
// Key position: the first 8 bytes of the user key, big-endian, zero-padded,
// as an unsigned integer (bytewise order is kept).
//
// The host log drains the queue into its "scans" lines. Process-wide, like
// RLReadCounters (db_bench runs one DB per process); stride 0 (the default)
// samples nothing and costs one relaxed load per seek. Tests call Reset().

#pragma once

#include <atomic>
#include <cstdint>
#include <mutex>
#include <vector>

#include "rocksdb/rocksdb_namespace.h"
#include "rocksdb/slice.h"

namespace ROCKSDB_NAMESPACE {

struct RLScanSample {
  uint64_t start = 0;
  uint64_t end = 0;
  uint64_t returned = 0;
  uint64_t hidden = 0;
};

class RLScanSampler {
 public:
  // At most this many samples wait between drains; later ones are counted as
  // dropped.
  static constexpr size_t kMaxQueued = size_t{1} << 16;

  static void SetStride(uint64_t stride) {
    stride_.store(stride, std::memory_order_relaxed);
  }
  static uint64_t Stride() { return stride_.load(std::memory_order_relaxed); }

  // Whether the seek being started is sampled.
  static bool ShouldSample() {
    const uint64_t stride = stride_.load(std::memory_order_relaxed);
    if (stride == 0) {
      return false;
    }
    return seeks_.fetch_add(1, std::memory_order_relaxed) % stride == 0;
  }

  static uint64_t KeyPosition(const Slice& user_key) {
    uint64_t position = 0;
    for (size_t i = 0; i < 8; ++i) {
      position = (position << 8) |
                 (i < user_key.size() ? static_cast<unsigned char>(user_key[i])
                                      : 0u);
    }
    return position;
  }

  static void Push(const RLScanSample& sample) {
    std::lock_guard<std::mutex> lock(mu_);
    if (queue_.size() < kMaxQueued) {
      queue_.push_back(sample);
    } else {
      ++dropped_;
    }
  }

  // Moves the queued samples into *out (replacing its contents) and returns
  // the samples dropped since the last drain.
  static uint64_t Drain(std::vector<RLScanSample>* out) {
    std::lock_guard<std::mutex> lock(mu_);
    out->clear();
    out->swap(queue_);
    const uint64_t dropped = dropped_;
    dropped_ = 0;
    return dropped;
  }

  static void Reset() {
    std::lock_guard<std::mutex> lock(mu_);
    queue_.clear();
    dropped_ = 0;
    seeks_.store(0, std::memory_order_relaxed);
    stride_.store(0, std::memory_order_relaxed);
  }

 private:
  // Defined in db/rl_controller_host.cc.
  static std::atomic<uint64_t> stride_;
  static std::atomic<uint64_t> seeks_;
  static std::mutex mu_;
  static std::vector<RLScanSample> queue_;
  static uint64_t dropped_;
};

}  // namespace ROCKSDB_NAMESPACE
