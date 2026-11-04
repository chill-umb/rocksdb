//  Copyright (c) Meta Platforms, Inc. and affiliates.
//  This source code is licensed under both the GPLv2 (found in the
//  COPYING file in the root directory) and Apache 2.0 License
//  (found in the LICENSE.Apache file in the root directory).
//
// Research fork, Programme 1 (plan WP2; PATHWAYS H §6): the interface a
// separately loaded compaction-controller plugin sees. The DB side
// implements RLControllerHost (db/rl_controller_host.{h,cc}); the plugin
// (controller/, librl_controller.so) implements the two C entry points at the
// end of this file, which the host finds with dlsym.
//
// A pure interface: standard-library types only and no RocksDB library
// symbols, so the plugin and its tests build against this header with a fake
// host and without linking RocksDB. Standard-library objects cross the
// boundary, so the host and the plugin must be built with the same compiler,
// the same libstdc++ and the same ROCKSDB_NAMESPACE. The Release library is
// built without RTTI and the plugin with it; nothing that crosses depends on
// RTTI (no dynamic_cast or typeid across the boundary).
//
// Threads. The plugin calls the host from its own thread and from the
// threads that call rl_controller_create and rl_controller_destroy, never
// while holding the DB mutex; the host never calls into the plugin while
// holding it. The job callback runs on RocksDB's background threads, without
// the DB mutex, and must return quickly. Host methods must not throw.
//
// Loading. The host dlopens the plugin, checks its interface version
// (kRLControllerInterfaceVersion, at the end of this file), creates it at the
// first measured operation (n_w) and destroys it after the drain. It may
// dlclose only after rl_controller_destroy has returned. If
// rl_controller_create returns nullptr, the host logs it and runs with every
// multiplier 1 and the configured L0 trigger, as native.

#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "rocksdb/rocksdb_namespace.h"

namespace ROCKSDB_NAMESPACE {

// Options fixed for the run, read once when the plugin is created.
struct RLHostOptions {
  int num_levels = 0;
  // T, max_bytes_for_level_multiplier. Under the static ladder (PATHWAYS A1)
  // level i >= 1 has the nominal target C_i = base_level_bytes * T^(i-1).
  double level_multiplier = 0;
  // max_bytes_for_level_multiplier_additional. The fork's ordering check
  // multiplies T by these; the plugin refuses any entry other than 1.
  std::vector<int> level_multiplier_additional;
  uint64_t base_level_bytes = 0;  // C_1, max_bytes_for_level_base
  uint64_t write_buffer_size = 0;
  int l0_trigger = 0;  // the configured level0_file_num_compaction_trigger
  int l0_slowdown_trigger = 0;  // level0_slowdown_writes_trigger (K_slow)
  int l0_stop_trigger = 0;      // level0_stop_writes_trigger
  // The rest of the engine settings the propagation law reads (2026-11-04),
  // as the DB sanitized them at open.
  // soft_ and hard_pending_compaction_bytes_limit: the pending-bytes estimate
  // at which writes are slowed and stopped.
  uint64_t soft_pending_bytes_limit = 0;
  uint64_t hard_pending_bytes_limit = 0;
  // delayed_write_rate (bytes per second): the write controller's maximum
  // delayed rate, the cap of every slowed rate (RLTreeSnapshot's
  // delayed_write_rate never exceeds it).
  uint64_t delayed_write_rate = 0;
  int max_write_buffer_number = 0;
  int min_write_buffer_number_to_merge = 0;
  // target_file_size_base and _multiplier: a compaction's output file size
  // at level i >= 1 is base * multiplier^(i-1).
  uint64_t target_file_size_base = 0;
  int target_file_size_multiplier = 0;
  uint64_t max_compaction_bytes = 0;
  // CompactionPri as an integer (3 = kMinOverlappingRatio).
  int compaction_pri = 0;
  bool dynamic_level_bytes = false;  // level_compaction_dynamic_level_bytes
  // Background job slots (DBImpl::GetBGJobLimits): flushes, and compactions
  // without and with RocksDB's compaction speed-up (RLTreeSnapshot's
  // compaction_speedup).
  int max_flushes = 0;
  int max_compactions = 0;
  int max_compactions_speedup = 0;
};

// One level of a snapshot.
struct RLLevelSnapshot {
  uint64_t bytes = 0;             // SST bytes at the level
  uint64_t bytes_compacting = 0;  // of which inputs to a running compaction
  // MaxBytesForLevel(i), multiplier applied; at L0 max_bytes_for_level_base,
  // which L0's file-count score does not use.
  uint64_t target_bytes = 0;
  int num_files = 0;
  int num_files_compacting = 0;
  double score = 0;               // RocksDB's compaction score
  uint64_t due_since_micros = 0;  // when the score last reached 1; 0 if below
  // Bytes of the level's files whose user-key range meets no file of the
  // next level (the head of kMinOverlappingRatio's order; such a pick is a
  // trivial move). 0 at L0 and at the last level. The value of the property
  // rocksdb.rl-zero-overlap-bytes and of the host log's h records' "zo".
  uint64_t zero_overlap_bytes = 0;
};

// The tree as of the last score computation, except the fields marked
// "live", which Snapshot() reads when it is called.
struct RLTreeSnapshot {
  uint64_t generation = 0;  // increases with every publication
  uint64_t t_micros = 0;    // steady_clock microseconds at publication
  std::vector<RLLevelSnapshot> levels;  // num_levels entries
  // Levels by descending score, as RocksDB ranks them for picking.
  std::vector<int> score_order;
  // Start level of the running compaction; -1 if the slot is idle. Taken from
  // the host's own compaction begin and completed events, which bracket the
  // job exactly, not from the being-compacted flags, which reach a snapshot
  // only at score recomputes.
  int running_start_level = -1;
  // EstimateCompactionBytesNeeded, which reads the scaled targets
  // (A-Impl-3).
  uint64_t pending_compaction_bytes = 0;
  uint64_t live_sst_bytes = 0;  // H, rocksdb.live-sst-files-size
  // Live: rocksdb.cur-size-active-mem-table.
  uint64_t active_memtable_bytes = 0;
  // The values in effect: num_levels multipliers with [0] = 1, and the L0
  // compaction trigger. Rare recomputes (a failed or deferred compaction,
  // CompactFiles) score with the options captured when their job was picked,
  // so for a moment l0_trigger can be the one before the last Apply.
  std::vector<double> level_target_multipliers;
  int l0_trigger = 0;
  // Live: the write controller is stopping writes.
  bool write_stopped = false;
  // Live: the write controller is slowing writes, and its delayed rate in
  // bytes per second. The rate is a state RocksDB carries across delay
  // episodes (ColumnFamilyData::RecalculateWriteStallConditions): it is the
  // rate in force while write_delayed holds, and otherwise the one the next
  // delay starts from. Never above RLHostOptions::delayed_write_rate.
  bool write_delayed = false;
  uint64_t delayed_write_rate = 0;
  // Live: RocksDB is speeding compaction up (WriteController::
  // NeedSpeedupCompaction: writes stopped or delayed, or a column family's
  // speed-up condition), so RLHostOptions::max_compactions_speedup slots
  // apply, else max_compactions.
  bool compaction_speedup = false;
};

// One SST file of a level (RLControllerHost::Files).
struct RLFileMeta {
  uint64_t number = 0;  // the file number
  uint64_t bytes = 0;   // the file's size
  // The smallest and largest user keys, in the column family's comparator
  // order (bytewise in db_bench).
  std::string smallest;
  std::string largest;
  bool being_compacted = false;
  // The files of the next level whose user-key ranges meet this one (both
  // ends included), as indices [next_begin, next_end) into that level's
  // vector, and their bytes; next_begin == next_end and 0 when none, and at
  // the last level. Every level from L1 down is sorted by key with no two
  // files overlapping, so the met files are always one contiguous run.
  int next_begin = 0;
  int next_end = 0;
  uint64_t next_overlap_bytes = 0;
};

// Operation tickers. The operation count of PATHWAYS §1.1 is total().
struct RLOpCounts {
  uint64_t keys_written = 0;   // NUMBER_KEYS_WRITTEN
  uint64_t keys_read = 0;      // NUMBER_KEYS_READ
  uint64_t seeks = 0;          // NUMBER_DB_SEEK
  uint64_t bytes_written = 0;  // BYTES_WRITTEN, user bytes
  uint64_t total() const { return keys_written + keys_read + seeks; }
};

// One level's read counters, in the order of RLReadCounter
// (db/rl_read_counters.h). False-positive block reads are
// filter_passes - filter_hits; the hit's own read is the shared bucket's.
// Reopens are tables a Get or a user iterator found closed (D-21).
struct RLLevelReadCounts {
  uint64_t probes = 0;         // kProbe, POINT_SST_PROBE
  uint64_t filter_passes = 0;  // kFilterPass, BLOOM_FILTER_FULL_POSITIVE
  uint64_t filter_hits = 0;    // kFilterHit, BLOOM_FILTER_FULL_TRUE_POSITIVE
  uint64_t seeks = 0;          // kSeek, SORTED_RUN_SEEK
  uint64_t get_reopens = 0;    // kGetReopen, READ_TABLE_REOPEN with the next
  uint64_t iter_reopens = 0;   // kIterReopen
  uint64_t reopen_nanos = 0;   // kReopenNanos, READ_TABLE_REOPEN_NANOS
  // kHiddenStep: hidden entries a user iterator stepped over that live at
  // this level (NUMBER_ITER_SKIP's, forward steps; D-23, D-24). PATHWAYS D §4
  // charges them to the level directly above.
  uint64_t hidden_steps = 0;
};

// The cumulative foreground-step counters of the priced step types
// (PREREGISTRATION D-23 §3(a), D-24 §2; the host log's "fg" list, entries 0
// to 8): what an interference window's quiet read cost per operation is
// computed from.
struct RLStepCounts {
  uint64_t probes = 0;        // POINT_SST_PROBE
  uint64_t block_probes = 0;  // BLOOM_FILTER_FULL_POSITIVE
  uint64_t run_seeks = 0;     // SORTED_RUN_SEEK
  uint64_t reopens = 0;       // READ_TABLE_REOPEN
  uint64_t nexts_found = 0;   // NUMBER_DB_NEXT_FOUND, returned entries
  uint64_t iter_skips = 0;    // NUMBER_ITER_SKIP, hidden entries
  uint64_t gets = 0;          // NUMBER_KEYS_READ
  uint64_t scans = 0;         // NUMBER_DB_SEEK
  uint64_t puts = 0;          // NUMBER_KEYS_WRITTEN
};

// A job record, with the fields of the host log's job_begin and job_end
// lines (flush_begin and flush_end for a flush). A compaction or a flush
// sends one record when it starts and one when it ends; a failed flush sends
// no end record.
struct RLJobRecord {
  enum class Kind { kCompactionBegin, kCompactionEnd, kFlushBegin, kFlushEnd };
  Kind kind = Kind::kCompactionBegin;
  int job_id = 0;
  int start_level = -1;  // -1 for a flush
  int output_level = 0;
  int reason = 0;         // CompactionReason as an integer; 0 for a flush
  bool trivial = false;   // a trivial move: files relinked, nothing written
  uint64_t s = 0;         // input bytes at the start level
  uint64_t o = 0;         // input bytes at the output level
  uint64_t x = 0;         // output bytes, at the end; a flush's file bytes
  // Input files at the start and the output level, and output files written
  // at the end (a flush's files created; 0 for a trivial move, which writes
  // none).
  int s_files = 0;
  int o_files = 0;
  int x_files = 0;
  uint64_t op = 0;        // operation count when the record was made
  uint64_t t_micros = 0;  // steady_clock microseconds, the same
  // When the start level's score last reached 1 before the job was picked;
  // 0 if it was not due or the job was not picked automatically.
  uint64_t due_since_micros = 0;
  bool ok = true;  // at the end: the job succeeded
  // The cumulative step counters when the record was made (D-23, D-24), read
  // at the event, so a window can be off by one operation's steps at each end.
  RLStepCounts steps;
};

class RLControllerHost {
 public:
  virtual ~RLControllerHost() = default;

  virtual RLHostOptions Options() const = 0;

  // The latest snapshot, published at every score computation, with its live
  // fields read now. Reading it takes no DB mutex, except rarely to release a
  // SuperVersion replaced meanwhile. Never null.
  virtual std::shared_ptr<const RLTreeSnapshot> Snapshot() const = 0;

  virtual RLOpCounts OpCounts() const = 0;
  uint64_t OpCount() const { return OpCounts().total(); }

  // Fills num_levels entries.
  virtual void ReadCounters(std::vector<RLLevelReadCounts>* out) const = 0;

  // The cumulative foreground-step counters, read now (D-23, D-24).
  virtual RLStepCounts StepCounts() const = 0;

  // Every SST file of the current version, one vector per level (num_levels
  // vectors): L0 newest first, as RocksDB keeps it, every other level by
  // key. Read now, from the version current at the call; it pins that
  // version for the call and takes the DB mutex only briefly to do so.
  // O(files log files); for a decision, not for every snapshot.
  virtual void Files(std::vector<std::vector<RLFileMeta>>* out) const = 0;

  // Replaces the job callback; an empty function removes it. It waits for a
  // call of the previous callback that is still running, and destroys the
  // previous std::function before returning (its code lives in the plugin's
  // library). After it returns, the previous callback is never called again.
  virtual void SetJobCallback(
      std::function<void(const RLJobRecord&)> callback) = 0;

  // One DB::SetOptions call carrying level_target_multipliers = m
  // (num_levels entries, m[0] = 1) and level0_file_num_compaction_trigger =
  // k0. Each multiplier must reach RocksDB exactly (serialised with
  // max_digits10), because the fork's validation compares them. Returns
  // false, with a reason, when refused or when SetOptions fails; the options
  // in effect are then unchanged. The plugin calls it at most once per its
  // configured interval (A-Impl-5); in between, RocksDB keeps the values last
  // accepted, which can differ from the targets the plugin logs.
  //
  // Drain ordering. The host holds one mutex around Apply and around its
  // switch to the drain. At the drain it sets Draining() first and then,
  // under the same mutex, makes its own SetOptions with every multiplier 1
  // and the configured trigger. So an Apply either finishes before the
  // drain's SetOptions or is refused; it never lands after it.
  virtual bool Apply(const std::vector<double>& m, int k0,
                     std::string* error) = 0;

  // True from the start of the drain (plan WP4); Apply is then refused.
  virtual bool Draining() const = 0;
};

// The entry points, looked up by these names.
using RLControllerCreateFn = void* (*)(RLControllerHost* host,
                                       const char* config_path);
using RLControllerDestroyFn = void (*)(void* controller);
using RLControllerInterfaceVersionFn = int (*)();

// The version of this interface. Every struct above and RLControllerHost's
// virtual table cross the boundary, so the host and the plugin must be built
// from the same header: the plugin returns the value it was compiled with
// from rl_controller_interface_version(), and the host refuses a library
// that lacks the entry point or returns another value. Raise it whenever a
// struct or a method above changes. 2 (2026-11-04): the law's engine
// settings, the zero-overlap bytes, the write-delay state, job file counts
// and Files().
constexpr int kRLControllerInterfaceVersion = 2;

}  // namespace ROCKSDB_NAMESPACE

extern "C" {
// Creates a controller for `host`, configured by the JSON file at
// `config_path`, and starts its thread. Returns nullptr only when no
// controller could be made at all; a controller whose configuration is
// invalid still returns, applies m = 1 and the configured trigger, and logs
// the fallback (A-Impl-8). The host must outlive the controller.
void* rl_controller_create(ROCKSDB_NAMESPACE::RLControllerHost* host,
                           const char* config_path);

// Stops the controller's thread, closes its logs and frees it. The
// controller makes no host call after this returns.
void rl_controller_destroy(void* controller);

// kRLControllerInterfaceVersion as the plugin was compiled. The host calls
// it before rl_controller_create.
int rl_controller_interface_version();
}
