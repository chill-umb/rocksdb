//  Copyright (c) Meta Platforms, Inc. and affiliates.
//  This source code is licensed under both the GPLv2 (found in the
//  COPYING file in the root directory) and Apache 2.0 License
//  (found in the LICENSE.Apache file in the root directory).

#include "db/rl_controller_host.h"

#include <dlfcn.h>

#include <algorithm>
#include <chrono>
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <map>

#include "db/column_family.h"
#include "db/compaction/compaction_pressure_observer.h"
#include "db/db_impl/db_impl.h"
#include "db/memtable.h"
#include "db/rl_read_counters.h"
#include "db/rl_scan_sampler.h"
#include "db/write_controller.h"
#include "rocksdb/db.h"
#include "rocksdb/system_clock.h"
#include "util/cast_util.h"

namespace ROCKSDB_NAMESPACE {

// RLLevelReadCounts' fields are in RLReadCounter's order.
static_assert(static_cast<int>(RLReadCounter::kProbe) == 0 &&
                  static_cast<int>(RLReadCounter::kFilterPass) == 1 &&
                  static_cast<int>(RLReadCounter::kFilterHit) == 2 &&
                  static_cast<int>(RLReadCounter::kSeek) == 3 &&
                  static_cast<int>(RLReadCounter::kGetReopen) == 4 &&
                  static_cast<int>(RLReadCounter::kIterReopen) == 5 &&
                  static_cast<int>(RLReadCounter::kReopenNanos) == 6 &&
                  static_cast<int>(RLReadCounter::kHiddenStep) == 7 &&
                  RLReadCounters::kKinds == 8,
              "RLLevelReadCounts follows RLReadCounter");

std::atomic<uint64_t> RLReadCounters::counters_[RLReadCounters::kMaxLevels]
                                               [RLReadCounters::kKinds] = {};

std::atomic<uint64_t> RLScanSampler::stride_{0};
std::atomic<uint64_t> RLScanSampler::seeks_{0};
std::mutex RLScanSampler::mu_;
std::vector<RLScanSample> RLScanSampler::queue_;
uint64_t RLScanSampler::dropped_ = 0;

std::atomic<uint64_t> RLCostSampler::stride_{0};
std::atomic<uint64_t> RLCostSampler::rare_stride_{
    RLCostSampler::kDefaultRareStride};
std::atomic<uint32_t> RLCostSampler::next_stride_{
    RLCostSampler::kDefaultNextStride};
std::atomic<uint64_t> RLCostSampler::clock_pair_ns_{0};
std::atomic<uint64_t> RLCostSampler::active_{0};
std::atomic<uint64_t> RLCostSampler::nanos_[RLCostSampler::kMetrics]
                                           [RLCostSampler::kBuckets] = {};
std::atomic<uint64_t> RLCostSampler::count_[RLCostSampler::kMetrics]
                                           [RLCostSampler::kBuckets] = {};
std::atomic<uint64_t> RLCostSampler::multi_jobs_[RLCostSampler::kMetrics] =
    {};
std::atomic<uint64_t> RLCostSampler::taken_[RLCostSampler::kOps]
                                           [RLCostSampler::kBuckets] = {};
thread_local RLCostSampler::Tls RLCostSampler::tls_;

void RLCostSampler::CalibrateClockPair() {
  constexpr size_t kReads = 10000;
  std::vector<uint64_t> gaps(kReads);
  uint64_t previous = Now();
  for (size_t i = 0; i < kReads; ++i) {
    const uint64_t now = Now();
    gaps[i] = now - previous;
    previous = now;
  }
  std::nth_element(gaps.begin(), gaps.begin() + kReads / 2, gaps.end());
  SetClockPairNanos(gaps[kReads / 2]);
}

bool RLCostSampler::Drain(RLCostSnapshot* out) {
  bool any = false;
  for (int m = 0; m < kMetrics; ++m) {
    for (int b = 0; b < kBuckets; ++b) {
      out->nanos[m][b] = nanos_[m][b].exchange(0, std::memory_order_relaxed);
      out->count[m][b] = count_[m][b].exchange(0, std::memory_order_relaxed);
      any = any || out->count[m][b] > 0;
    }
    out->multi_jobs[m] = multi_jobs_[m].exchange(0, std::memory_order_relaxed);
  }
  for (auto& op : taken_) {
    for (auto& bucket : op) {
      bucket.store(0, std::memory_order_relaxed);
    }
  }
  return any;
}

void RLCostSampler::Reset() {
  RLCostSnapshot discard;
  Drain(&discard);
  active_.store(0, std::memory_order_relaxed);
  stride_.store(0, std::memory_order_relaxed);
  rare_stride_.store(kDefaultRareStride, std::memory_order_relaxed);
  next_stride_.store(kDefaultNextStride, std::memory_order_relaxed);
  clock_pair_ns_.store(0, std::memory_order_relaxed);
  // The calling thread's sampling position (other threads keep theirs).
  tls_.tick[0] = tls_.tick[1] = tls_.tick[2] = 0;
  tls_.coarse[0] = tls_.coarse[1] = tls_.coarse[2] = 0;
  tls_.samples[0] = tls_.samples[1] = tls_.samples[2] = 0;
  tls_.put_delay_ns = 0;
  tls_.next_phase = 0;
}

uint64_t RLOperationCount(const Statistics& stats) {
  return stats.getTickerCount(NUMBER_KEYS_WRITTEN) +
         stats.getTickerCount(NUMBER_KEYS_READ) +
         stats.getTickerCount(NUMBER_DB_SEEK);
}

RLStepCounts RLReadStepCounts(const Statistics& stats) {
  RLStepCounts counts;
  counts.probes = stats.getTickerCount(POINT_SST_PROBE);
  counts.block_probes = stats.getTickerCount(BLOOM_FILTER_FULL_POSITIVE);
  counts.run_seeks = stats.getTickerCount(SORTED_RUN_SEEK);
  counts.reopens = stats.getTickerCount(READ_TABLE_REOPEN);
  counts.nexts_found = stats.getTickerCount(NUMBER_DB_NEXT_FOUND);
  counts.iter_skips = stats.getTickerCount(NUMBER_ITER_SKIP);
  counts.gets = stats.getTickerCount(NUMBER_KEYS_READ);
  counts.scans = stats.getTickerCount(NUMBER_DB_SEEK);
  counts.puts = stats.getTickerCount(NUMBER_KEYS_WRITTEN);
  return counts;
}

Status RLReadHostOptions(DB* db, RLHostOptions* out) {
  // A plain DB: checked in Debug builds only, since the Release library is
  // built without RTTI (USE_RTTI=AUTO), where dynamic_cast does not compile.
  auto* impl = static_cast_with_check<DBImpl>(db->GetRootDB());
  const Options options = db->GetOptions();
  if (options.num_levels < 1 ||
      options.num_levels > RLReadCounters::kMaxLevels) {
    return Status::NotSupported("RLControllerHost: num_levels outside [1, " +
                                std::to_string(RLReadCounters::kMaxLevels) +
                                "]");
  }
  RLHostOptions o;
  o.num_levels = options.num_levels;
  o.level_multiplier = options.max_bytes_for_level_multiplier;
  // One entry per level, the only ones RocksDB reads: the default vector has
  // seven entries whatever num_levels is, and a missing entry means 1.
  o.level_multiplier_additional =
      options.max_bytes_for_level_multiplier_additional;
  o.level_multiplier_additional.resize(options.num_levels, 1);
  o.base_level_bytes = options.max_bytes_for_level_base;
  o.write_buffer_size = options.write_buffer_size;
  o.l0_trigger = options.level0_file_num_compaction_trigger;
  o.l0_slowdown_trigger = options.level0_slowdown_writes_trigger;
  o.l0_stop_trigger = options.level0_stop_writes_trigger;
  o.soft_pending_bytes_limit = options.soft_pending_compaction_bytes_limit;
  o.hard_pending_bytes_limit = options.hard_pending_compaction_bytes_limit;
  o.max_write_buffer_number = options.max_write_buffer_number;
  o.min_write_buffer_number_to_merge = options.min_write_buffer_number_to_merge;
  o.target_file_size_base = options.target_file_size_base;
  o.target_file_size_multiplier = options.target_file_size_multiplier;
  o.max_compaction_bytes = options.max_compaction_bytes;
  o.compaction_pri = static_cast<int>(options.compaction_pri);
  o.dynamic_level_bytes = options.level_compaction_dynamic_level_bytes;
  {
    // The write controller's cap: the sanitized delayed_write_rate (0 at
    // open means the rate limiter's rate, else 16 MiB/s), changed only by
    // SetDBOptions, under the mutex.
    InstrumentedMutexLock lock(impl->mutex());
    o.delayed_write_rate = impl->write_controller().max_delayed_write_rate();
  }
  const auto free_limits = DBImpl::GetBGJobLimits(
      options.max_background_flushes, options.max_background_compactions,
      options.max_background_jobs, /*parallelize_compactions=*/false);
  const auto speedup_limits = DBImpl::GetBGJobLimits(
      options.max_background_flushes, options.max_background_compactions,
      options.max_background_jobs, /*parallelize_compactions=*/true);
  o.max_flushes = free_limits.max_flushes;
  o.max_compactions = free_limits.max_compactions;
  o.max_compactions_speedup = speedup_limits.max_compactions;
  *out = std::move(o);
  return Status::OK();
}

namespace {

void AppendField(std::string* line, const char* key, uint64_t value) {
  line->append(",\"").append(key).append("\":").append(std::to_string(value));
}

std::string Begin(const char* type) {
  return std::string("{\"type\":\"") + type + "\"";
}

// The host log's "fg" list (schema 3): the foreground-step counters of
// D-23 §3(a), RLStepCounts' fields in order, then the reopen and scan
// set-up timers.
constexpr Tickers kForegroundTickers[] = {
    POINT_SST_PROBE,        BLOOM_FILTER_FULL_POSITIVE, SORTED_RUN_SEEK,
    READ_TABLE_REOPEN,      NUMBER_DB_NEXT_FOUND,       NUMBER_ITER_SKIP,
    NUMBER_KEYS_READ,       NUMBER_DB_SEEK,             NUMBER_KEYS_WRITTEN,
    READ_TABLE_REOPEN_NANOS, RL_SCAN_SETUP_NANOS};

const std::string& TickerName(Tickers ticker) {
  static const std::map<uint32_t, std::string> names(TickersNameMap.begin(),
                                                     TickersNameMap.end());
  return names.at(ticker);
}

// A stamp's "options": RLHostOptions' fields under their own names.
void AppendOptions(std::string* line, const RLHostOptions& o) {
  char buffer[32];
  snprintf(buffer, sizeof(buffer), "%.17g", o.level_multiplier);
  line->append(",\"options\":{\"num_levels\":")
      .append(std::to_string(o.num_levels))
      .append(",\"level_multiplier\":")
      .append(buffer)
      .append(",\"level_multiplier_additional\":[");
  for (size_t i = 0; i < o.level_multiplier_additional.size(); ++i) {
    line->append(i == 0 ? "" : ",")
        .append(std::to_string(o.level_multiplier_additional[i]));
  }
  line->append("]");
  const std::pair<const char*, uint64_t> fields[] = {
      {"base_level_bytes", o.base_level_bytes},
      {"write_buffer_size", o.write_buffer_size},
      {"l0_trigger", static_cast<uint64_t>(o.l0_trigger)},
      {"l0_slowdown_trigger", static_cast<uint64_t>(o.l0_slowdown_trigger)},
      {"l0_stop_trigger", static_cast<uint64_t>(o.l0_stop_trigger)},
      {"soft_pending_bytes_limit", o.soft_pending_bytes_limit},
      {"hard_pending_bytes_limit", o.hard_pending_bytes_limit},
      {"delayed_write_rate", o.delayed_write_rate},
      {"max_write_buffer_number",
       static_cast<uint64_t>(o.max_write_buffer_number)},
      {"min_write_buffer_number_to_merge",
       static_cast<uint64_t>(o.min_write_buffer_number_to_merge)},
      {"target_file_size_base", o.target_file_size_base},
      {"target_file_size_multiplier",
       static_cast<uint64_t>(o.target_file_size_multiplier)},
      {"max_compaction_bytes", o.max_compaction_bytes},
      {"compaction_pri", static_cast<uint64_t>(o.compaction_pri)},
      {"dynamic_level_bytes", o.dynamic_level_bytes ? 1u : 0u},
      {"max_flushes", static_cast<uint64_t>(o.max_flushes)},
      {"max_compactions", static_cast<uint64_t>(o.max_compactions)},
      {"max_compactions_speedup",
       static_cast<uint64_t>(o.max_compactions_speedup)},
  };
  for (const auto& field : fields) {
    AppendField(line, field.first, field.second);
  }
  line->append("}");
}

// The write controller's state (RLTreeSnapshot's live fields), read without
// the DB mutex: the stop and delay counts and the rate are atomic.
struct WriteState {
  bool stopped = false;
  bool delayed = false;
  bool speedup = false;
  uint64_t rate = 0;
};

WriteState ReadWriteState(DBImpl* impl) {
  const WriteController& wc = impl->write_controller();
  WriteState state;
  state.stopped = wc.IsStopped();
  state.delayed = wc.NeedsDelay();
  state.speedup = wc.NeedSpeedupCompaction();
  state.rate = wc.delayed_write_rate();
  return state;
}

// One file's facts (schema 4, 2026-11-29): [level, number, bytes, records,
// smallest seqno, largest seqno, smallest key, largest key], keys as
// RLScanSampler::KeyPosition; records -1 when RocksDB has no table
// properties for the file.
void AppendFileFacts(std::string* line, bool first, int level,
                     uint64_t number, uint64_t bytes, int64_t records,
                     uint64_t smallest_seqno, uint64_t largest_seqno,
                     const Slice& smallest, const Slice& largest) {
  line->append(first ? "[" : ",[")
      .append(std::to_string(level))
      .append(",")
      .append(std::to_string(number))
      .append(",")
      .append(std::to_string(bytes))
      .append(",")
      .append(std::to_string(records))
      .append(",")
      .append(std::to_string(smallest_seqno))
      .append(",")
      .append(std::to_string(largest_seqno))
      .append(",")
      .append(std::to_string(RLScanSampler::KeyPosition(smallest)))
      .append(",")
      .append(std::to_string(RLScanSampler::KeyPosition(largest)))
      .append("]");
}

// A merge's input files at the start and the output level (CompactionJobInfo's
// rl_ fields, counted with its S and O) and, at the end, the files written.
// Schema 4 adds at the end the records in and out, the inputs [[level,
// number]...] and the facts of every file the edit adds ("out"; a trivial
// move's relinked files, with their input records).
void AppendJobFiles(std::string* line, const CompactionJobInfo& info,
                    bool end) {
  AppendField(line, "sn",
              static_cast<uint64_t>(info.rl_start_level_input_files));
  AppendField(line, "on",
              static_cast<uint64_t>(info.rl_output_level_input_files));
  if (!end) {
    return;
  }
  AppendField(line, "xn", info.stats.num_output_files);
  AppendField(line, "rin", info.stats.num_input_records);
  AppendField(line, "rout", info.stats.num_output_records);
  // input_file_infos' level is the input level's index: 0 the start level,
  // then the output level (leveled compaction has at most two).
  line->append(",\"in\":[");
  for (size_t k = 0; k < info.input_file_infos.size(); ++k) {
    const CompactionFileInfo& f = info.input_file_infos[k];
    const int level = f.level == 0 ? info.base_input_level : info.output_level;
    line->append(k == 0 ? "[" : ",[")
        .append(std::to_string(level))
        .append(",")
        .append(std::to_string(f.file_number))
        .append("]");
  }
  line->append("],\"out\":[");
  for (size_t k = 0; k < info.rl_outputs.size(); ++k) {
    const RLCompactionOutputFile& f = info.rl_outputs[k];
    int64_t records = -1;
    if (k < info.output_files.size()) {
      const auto tp = info.table_properties.find(info.output_files[k]);
      if (tp != info.table_properties.end() && tp->second != nullptr) {
        records = static_cast<int64_t>(tp->second->num_entries);
      }
    }
    AppendFileFacts(line, k == 0, f.level, f.file_number, f.file_size, records,
                    f.smallest_seqno, f.largest_seqno, f.smallest_user_key,
                    f.largest_user_key);
  }
  line->append("]");
}

}  // namespace

Status RLHostLog::Open(const std::string& path,
                       std::shared_ptr<Statistics> statistics, int num_levels,
                       std::shared_ptr<RLHostLog>* result,
                       uint64_t snapshot_stride) {
  if (statistics == nullptr) {
    return Status::InvalidArgument(
        "RLHostLog needs the DB's statistics for its operation counts");
  }
  FILE* file = fopen(path.c_str(), "w");
  if (file == nullptr) {
    return Status::IOError("RLHostLog: cannot create " + path, strerror(errno));
  }
  std::shared_ptr<RLHostLog> log(new RLHostLog(file, std::move(statistics),
                                               num_levels, snapshot_stride));
  if (RLCostSampler::Enabled()) {
    RLCostSampler::CalibrateClockPair();
  }
  std::string line = Begin("header");
  // Schema 2 (D-21): each levels row gains the reopen counters. Schema 3
  // (D-23, D-24): the fg counters, flush records, snaps and hidden steps.
  // Schema 4 (2026-11-29): file facts, merge inputs and records, the stamp
  // tree and sampled scans (the live read model's inputs). Schema 5
  // (2026-12-15): sampled foreground timings (cost lines). Schema 6
  // (2026-12-16): cost lines gain L0-only positive-probe and sorted-run-seek
  // subsets (rows 13-14: kProbePosL0, kRunSeekL0).
  AppendField(&line, "schema", 6);
  AppendField(&line, "scan_stride", RLScanSampler::Stride());
  AppendField(&line, "cost_stride", RLCostSampler::Stride());
  AppendField(&line, "cost_clk_ns", RLCostSampler::ClockPairNanos());
  AppendField(&line, "num_levels", static_cast<uint64_t>(num_levels));
  AppendField(&line, "t_us", CompactionPressureObserver::NowMicros());
  AppendField(&line, "wall_us", SystemClock::Default()->NowMicros());
  line.append(",\"fg\":[");
  for (size_t i = 0; i < std::size(kForegroundTickers); ++i) {
    line.append(i == 0 ? "\"" : ",\"")
        .append(TickerName(kForegroundTickers[i]))
        .append("\"");
  }
  line.append("]");
  AppendField(&line, "stride", snapshot_stride);
  {
    std::lock_guard<std::mutex> lock(log->mu_);
    log->WriteLine(line);
    if (log->write_failed_) {
      return Status::IOError("RLHostLog: cannot write " + path);
    }
  }
  if (snapshot_stride > 0) {
    log->poller_ = std::thread([raw = log.get()] { raw->PollSnapshots(); });
  }
  *result = std::move(log);
  return Status::OK();
}

RLHostLog::RLHostLog(FILE* file, std::shared_ptr<Statistics> statistics,
                     int num_levels, uint64_t snapshot_stride)
    : file_(file),
      statistics_(std::move(statistics)),
      num_levels_(
          std::min(std::max(num_levels, 1), RLReadCounters::kMaxLevels)),
      snapshot_stride_(snapshot_stride) {}

RLHostLog::~RLHostLog() {
  if (poller_.joinable()) {
    {
      std::lock_guard<std::mutex> lock(poller_mu_);
      poller_stop_ = true;
    }
    poller_cv_.notify_all();
    poller_.join();
  }
  // Jobs that never reported their end leave RLCostSampler's counts.
  for (const auto& job : active_jobs_) {
    RLCostSampler::OnJobEnd(job.second);
  }
  fclose(file_);
}

void RLHostLog::JobBegins(int job_id, RLJobKind kind) {
  if (active_jobs_.emplace(job_id, kind).second) {
    RLCostSampler::OnJobBegin(kind);
  }
}

void RLHostLog::JobEnds(int job_id) {
  const auto it = active_jobs_.find(job_id);
  if (it != active_jobs_.end()) {
    RLCostSampler::OnJobEnd(it->second);
    active_jobs_.erase(it);
  }
}

void RLHostLog::AppendSteps(std::string* line) const {
  line->append(",\"fg\":[");
  for (size_t i = 0; i < std::size(kForegroundTickers); ++i) {
    line->append(i == 0 ? "" : ",")
        .append(std::to_string(statistics_->getTickerCount(kForegroundTickers[i])));
  }
  line->append("]");
}

void RLHostLog::PollSnapshots() {
  // The first snap falls once the stride is served after the log opens.
  uint64_t last = RLOperationCount(*statistics_);
  std::unique_lock<std::mutex> wait(poller_mu_);
  while (!poller_cv_.wait_for(wait, std::chrono::milliseconds(1),
                              [this] { return poller_stop_; })) {
    if (RLOperationCount(*statistics_) < last + snapshot_stride_) {
      continue;
    }
    std::lock_guard<std::mutex> lock(mu_);
    // Read under mu_, as every other line's, so op never decreases.
    const uint64_t op = RLOperationCount(*statistics_);
    std::string line = Begin("snap");
    AppendField(&line, "t_us", CompactionPressureObserver::NowMicros());
    AppendField(&line, "op", op);
    AppendSteps(&line);
    AppendField(&line, "bw", statistics_->getTickerCount(BYTES_WRITTEN));
    WriteLine(line);
    last = op;
    if (op >= last_cost_op_ + kCostDrainOps) {
      CostSamples();
      last_cost_op_ = op;
    }
  }
}

void RLHostLog::CostSamples() {
  RLCostSnapshot snap;
  if (!RLCostSampler::Drain(&snap)) {
    return;
  }
  std::string line = Begin("cost");
  AppendField(&line, "t_us", CompactionPressureObserver::NowMicros());
  AppendField(&line, "op", RLOperationCount(*statistics_));
  AppendField(&line, "clk_ns", RLCostSampler::ClockPairNanos());
  line.append(",\"m\":[");
  for (int m = 0; m < RLCostSnapshot::kMetrics; ++m) {
    line.append(m == 0 ? "[" : ",[");
    for (int b = 0; b < RLCostSnapshot::kBuckets; ++b) {
      line.append(b == 0 ? "" : ",")
          .append(std::to_string(snap.nanos[m][b]))
          .append(",")
          .append(std::to_string(snap.count[m][b]));
    }
    line.append(",").append(std::to_string(snap.multi_jobs[m])).append("]");
  }
  line.append("]");
  WriteLine(line);
}

void RLHostLog::ScanSamples() {
  const uint64_t dropped = RLScanSampler::Drain(&scan_buffer_);
  if (scan_buffer_.empty() && dropped == 0) {
    return;
  }
  std::string line = Begin("scans");
  AppendField(&line, "t_us", CompactionPressureObserver::NowMicros());
  AppendField(&line, "op", RLOperationCount(*statistics_));
  AppendField(&line, "stride", RLScanSampler::Stride());
  AppendField(&line, "dropped", dropped);
  line.append(",\"s\":[");
  for (size_t k = 0; k < scan_buffer_.size(); ++k) {
    const RLScanSample& x = scan_buffer_[k];
    line.append(k == 0 ? "[" : ",[")
        .append(std::to_string(x.start))
        .append(",")
        .append(std::to_string(x.end))
        .append(",")
        .append(std::to_string(x.returned))
        .append(",")
        .append(std::to_string(x.hidden))
        .append("]");
  }
  line.append("]");
  WriteLine(line);
}

void RLHostLog::WriteLine(const std::string& line) {
  if (fputs(line.c_str(), file_) == EOF || fputs("}\n", file_) == EOF ||
      fflush(file_) != 0) {
    write_failed_ = true;
  }
}

void RLHostLog::HSample(DB* db, const char* cause, int job_id) {
  uint64_t h = 0;
  if (!db->GetAggregatedIntProperty(DB::Properties::kLiveSstFilesSize, &h)) {
    write_failed_ = true;
  }
  // Per level, the bytes in files with no overlap in the next level (the head
  // of kMinOverlappingRatio's order; such a pick is a trivial move).
  std::string zo;
  if (!db->GetProperty(DB::Properties::kRLZeroOverlapBytes, &zo)) {
    write_failed_ = true;
  }
  // The write controller after the install: the stall conditions are
  // recalculated when the install's SuperVersion is, before this callback.
  const WriteState ws =
      ReadWriteState(static_cast_with_check<DBImpl>(db->GetRootDB()));
  std::string line = Begin("h");
  line.append(",\"cause\":\"").append(cause).append("\"");
  AppendField(&line, "job", static_cast<uint64_t>(job_id));
  AppendField(&line, "t_us", CompactionPressureObserver::NowMicros());
  AppendField(&line, "op", RLOperationCount(*statistics_));
  AppendField(&line, "h", h);
  line.append(",\"zo\":[").append(zo).append("]");
  AppendField(&line, "kw", statistics_->getTickerCount(NUMBER_KEYS_WRITTEN));
  AppendField(&line, "bw", statistics_->getTickerCount(BYTES_WRITTEN));
  AppendField(&line, "ws", ws.stopped ? 1 : 0);
  AppendField(&line, "wd", ws.delayed ? 1 : 0);
  AppendField(&line, "dr", ws.rate);
  AppendField(&line, "sp", ws.speedup ? 1 : 0);
  WriteLine(line);
}

void RLHostLog::JobRecord(const CompactionJobInfo& info, bool end) {
  std::string line = Begin(end ? "job_end" : "job_begin");
  AppendField(&line, "job", static_cast<uint64_t>(info.job_id));
  AppendField(&line, "cf", info.cf_id);
  AppendField(&line, "t_us", CompactionPressureObserver::NowMicros());
  AppendField(&line, "op", RLOperationCount(*statistics_));
  AppendField(&line, "start_level",
              static_cast<uint64_t>(info.base_input_level));
  AppendField(&line, "output_level", static_cast<uint64_t>(info.output_level));
  AppendField(&line, "reason", static_cast<uint64_t>(info.compaction_reason));
  AppendField(&line, "trivial",
              info.stats.num_input_files_trivially_moved > 0 ? 1 : 0);
  AppendField(&line, "s", info.rl_start_level_input_bytes);
  AppendField(&line, "o", info.rl_output_level_input_bytes);
  AppendField(&line, "due_since_us", info.rl_start_level_due_since_micros);
  if (end) {
    AppendField(&line, "x", info.stats.total_output_bytes);
    AppendField(&line, "ok", info.status.ok() ? 1 : 0);
  }
  AppendSteps(&line);
  AppendJobFiles(&line, info, end);
  WriteLine(line);
}

void RLHostLog::OnFlushBegin(DB* /*db*/, const FlushJobInfo& info) {
  std::lock_guard<std::mutex> lock(mu_);
  JobBegins(info.job_id, RLJobKind::kFlush);
  std::string line = Begin("flush_begin");
  AppendField(&line, "job", static_cast<uint64_t>(info.job_id));
  AppendField(&line, "t_us", CompactionPressureObserver::NowMicros());
  AppendField(&line, "op", RLOperationCount(*statistics_));
  AppendSteps(&line);
  WriteLine(line);
}

void RLHostLog::OnTableFileCreated(const TableFileCreationInfo& info) {
  if (info.reason != TableFileCreationReason::kFlush || !info.status.ok()) {
    return;
  }
  std::lock_guard<std::mutex> lock(mu_);
  flush_bytes_[info.job_id] += info.file_size;
  flush_files_[info.job_id] += 1;
}

void RLHostLog::OnFlushCompleted(DB* db, const FlushJobInfo& info) {
  std::lock_guard<std::mutex> lock(mu_);
  JobEnds(info.job_id);
  // The flush's files were created, and counted, before it installed them.
  std::string line = Begin("flush_end");
  AppendField(&line, "job", static_cast<uint64_t>(info.job_id));
  AppendField(&line, "t_us", CompactionPressureObserver::NowMicros());
  AppendField(&line, "op", RLOperationCount(*statistics_));
  AppendField(&line, "x", flush_bytes_[info.job_id]);
  AppendField(&line, "files", flush_files_[info.job_id]);
  flush_bytes_.erase(info.job_id);
  flush_files_.erase(info.job_id);
  AppendSteps(&line);
  line.append(",\"out\":[");
  if (info.rl_file_size > 0) {
    AppendFileFacts(&line, true, 0, info.file_number, info.rl_file_size,
                    static_cast<int64_t>(info.table_properties.num_entries),
                    info.smallest_seqno, info.largest_seqno,
                    info.rl_smallest_user_key, info.rl_largest_user_key);
  }
  line.append("]");
  WriteLine(line);
  HSample(db, "flush", info.job_id);
  ScanSamples();
}

void RLHostLog::OnCompactionBegin(DB* /*db*/, const CompactionJobInfo& info) {
  std::lock_guard<std::mutex> lock(mu_);
  if (info.stats.num_input_files_trivially_moved == 0) {
    JobBegins(info.job_id, info.base_input_level == 0 ? RLJobKind::kL0
                                                      : RLJobKind::kDeep);
  }
  JobRecord(info, /*end=*/false);
}

void RLHostLog::OnCompactionCompleted(DB* db, const CompactionJobInfo& info) {
  std::lock_guard<std::mutex> lock(mu_);
  JobEnds(info.job_id);
  JobRecord(info, /*end=*/true);
  if (info.status.ok()) {
    HSample(db, "compaction", info.job_id);
  }
  ScanSamples();
}

Status RLHostLog::Stamp(DB* db, const std::string& name,
                        const std::string& extra) {
  std::lock_guard<std::mutex> lock(mu_);
  uint64_t h = 0;
  std::map<std::string, std::string> db_stats;
  if (!db->GetAggregatedIntProperty(DB::Properties::kLiveSstFilesSize, &h) ||
      !db->GetMapProperty(DB::Properties::kDBStats, &db_stats) ||
      db_stats.count("db.user_write_stall_micros") == 0) {
    write_failed_ = true;
  }
  RLHostOptions options;
  if (!RLReadHostOptions(db, &options).ok()) {
    write_failed_ = true;
  }
  // Schema 5: the samples taken before the stamp are written before it.
  CostSamples();
  std::string line = Begin("stamp");
  line.append(",\"name\":\"").append(name).append("\"");
  AppendField(&line, "t_us", CompactionPressureObserver::NowMicros());
  AppendField(&line, "wall_us", SystemClock::Default()->NowMicros());
  AppendField(&line, "op", RLOperationCount(*statistics_));
  AppendField(&line, "h", h);
  AppendField(&line, "stall_micros",
              std::strtoull(db_stats["db.user_write_stall_micros"].c_str(),
                            nullptr, 10));
  // levels[i] = [probe, filter pass, filter hit, seek, get reopen, iterator
  // reopen, reopen nanos, hidden steps] (RLReadCounter order; schema 2,
  // D-21; schema 3, D-23/D-24).
  line.append(",\"levels\":[");
  for (int level = 0; level < num_levels_; ++level) {
    line.append(level == 0 ? "[" : ",[");
    for (int kind = 0; kind < RLReadCounters::kKinds; ++kind) {
      line.append(kind == 0 ? "" : ",")
          .append(std::to_string(
              RLReadCounters::Get(level, static_cast<RLReadCounter>(kind))));
    }
    line.append("]");
  }
  line.append("],\"tickers\":{");
  for (size_t i = 0; i < TickersNameMap.size(); ++i) {
    line.append(i == 0 ? "\"" : ",\"")
        .append(TickersNameMap[i].second)
        .append("\":")
        .append(std::to_string(
            statistics_->getTickerCount(TickersNameMap[i].first)));
  }
  line.append("}");
  AppendOptions(&line, options);
  // Schema 4: every live file's facts, the tree the live read model starts
  // from (records are 0 for files whose stats RocksDB has not loaded).
  std::vector<LiveFileMetaData> files;
  db->GetLiveFilesMetaData(&files);
  line.append(",\"tree\":[");
  for (size_t k = 0; k < files.size(); ++k) {
    const LiveFileMetaData& f = files[k];
    AppendFileFacts(&line, k == 0, f.level, f.file_number, f.size,
                    static_cast<int64_t>(f.num_entries), f.smallest_seqno,
                    f.largest_seqno, f.smallestkey, f.largestkey);
  }
  line.append("]");
  line.append(extra);
  WriteLine(line);
  ScanSamples();
  return write_failed_ ? Status::IOError("RLHostLog: a record was lost")
                       : Status::OK();
}

RLControllerHostImpl::RLControllerHostImpl(
    std::shared_ptr<Statistics> statistics)
    : statistics_(std::move(statistics)) {}

Status RLControllerHostImpl::Attach(DB* db) {
  if (db_ != nullptr) {
    return Status::InvalidArgument("RLControllerHost: already attached");
  }
  if (statistics_ == nullptr) {
    return Status::InvalidArgument(
        "RLControllerHost needs the DB's statistics for its operation counts");
  }
  // A plain DB: checked in Debug builds only, since the Release library is
  // built without RTTI (USE_RTTI=AUTO), where dynamic_cast does not compile.
  auto* impl = static_cast_with_check<DBImpl>(db->GetRootDB());
  Status s = RLReadHostOptions(db, &options_);
  if (!s.ok()) {
    return s;
  }
  db_ = db;
  db_impl_ = impl;
  cfd_ =
      static_cast_with_check<ColumnFamilyHandleImpl>(db->DefaultColumnFamily())
          ->cfd();
  {
    InstrumentedMutexLock lock(impl->mutex());
    cfd_->EnableRLTreeSnapshots();
  }
  const auto view = cfd_->compaction_pressure_view();
  if (view == nullptr || view->LoadTree() == nullptr) {
    return Status::NotSupported(
        "RLControllerHost: the column family publishes no snapshot");
  }
  return Status::OK();
}

RLHostOptions RLControllerHostImpl::Options() const { return options_; }

std::shared_ptr<const RLTreeSnapshot> RLControllerHostImpl::Snapshot() const {
  std::shared_ptr<const RLTreeSnapshot> published;
  if (cfd_ != nullptr) {
    const auto view = cfd_->compaction_pressure_view();
    if (view != nullptr) {
      published = view->LoadTree();
    }
  }
  auto snapshot = published == nullptr
                      ? std::make_shared<RLTreeSnapshot>()
                      : std::make_shared<RLTreeSnapshot>(*published);
  {
    // The job listed first began first. A job's install still marks its
    // inputs as being compacted, so the flags in the published version are
    // not used for this.
    std::lock_guard<std::mutex> lock(jobs_mu_);
    snapshot->running_start_level =
        running_.empty() ? -1 : running_.begin()->second;
  }
  if (db_impl_ != nullptr) {
    // Live fields, without the DB mutex: the thread-local SuperVersion holds
    // the active memtable, and the stop count is atomic.
    SuperVersion* sv = db_impl_->GetAndRefSuperVersion(cfd_);
    snapshot->active_memtable_bytes =
        static_cast_with_check<MemTable>(sv->mem)->ApproximateMemoryUsageFast();
    db_impl_->ReturnAndCleanupSuperVersion(cfd_, sv);
    const WriteState ws = ReadWriteState(db_impl_);
    snapshot->write_stopped = ws.stopped;
    snapshot->write_delayed = ws.delayed;
    snapshot->delayed_write_rate = ws.rate;
    snapshot->compaction_speedup = ws.speedup;
  }
  return snapshot;
}

RLOpCounts RLControllerHostImpl::OpCounts() const {
  RLOpCounts counts;
  if (statistics_ != nullptr) {
    counts.keys_written = statistics_->getTickerCount(NUMBER_KEYS_WRITTEN);
    counts.keys_read = statistics_->getTickerCount(NUMBER_KEYS_READ);
    counts.seeks = statistics_->getTickerCount(NUMBER_DB_SEEK);
    counts.bytes_written = statistics_->getTickerCount(BYTES_WRITTEN);
  }
  return counts;
}

void RLControllerHostImpl::ReadCounters(
    std::vector<RLLevelReadCounts>* out) const {
  out->assign(options_.num_levels, RLLevelReadCounts());
  for (int level = 0; level < options_.num_levels; ++level) {
    RLLevelReadCounts& counts = (*out)[level];
    counts.probes = RLReadCounters::Get(level, RLReadCounter::kProbe);
    counts.filter_passes =
        RLReadCounters::Get(level, RLReadCounter::kFilterPass);
    counts.filter_hits = RLReadCounters::Get(level, RLReadCounter::kFilterHit);
    counts.seeks = RLReadCounters::Get(level, RLReadCounter::kSeek);
    counts.get_reopens = RLReadCounters::Get(level, RLReadCounter::kGetReopen);
    counts.iter_reopens =
        RLReadCounters::Get(level, RLReadCounter::kIterReopen);
    counts.reopen_nanos =
        RLReadCounters::Get(level, RLReadCounter::kReopenNanos);
    counts.hidden_steps =
        RLReadCounters::Get(level, RLReadCounter::kHiddenStep);
  }
}

RLStepCounts RLControllerHostImpl::StepCounts() const {
  return statistics_ == nullptr ? RLStepCounts()
                                : RLReadStepCounts(*statistics_);
}

void RLControllerHostImpl::Files(
    std::vector<std::vector<RLFileMeta>>* out) const {
  out->assign(options_.num_levels, {});
  if (db_impl_ == nullptr) {
    return;
  }
  // The SuperVersion pins its version; a file's number, size and keys never
  // change, so they are read without the DB mutex.
  SuperVersion* sv = db_impl_->GetAndRefSuperVersion(cfd_);
  const VersionStorageInfo* vstorage = sv->current->storage_info();
  const Comparator* ucmp = cfd_->user_comparator();
  const int levels = std::min(options_.num_levels, vstorage->num_levels());
  for (int level = 0; level < levels; ++level) {
    const std::vector<FileMetaData*>& files = vstorage->LevelFiles(level);
    std::vector<RLFileMeta>& row = (*out)[level];
    row.resize(files.size());
    for (size_t k = 0; k < files.size(); ++k) {
      row[k].number = files[k]->fd.GetNumber();
      row[k].bytes = files[k]->fd.GetFileSize();
      row[k].smallest = files[k]->smallest.user_key().ToString();
      row[k].largest = files[k]->largest.user_key().ToString();
    }
  }
  {
    // being_compacted is written under the mutex: one pass of flag reads.
    InstrumentedMutexLock lock(db_impl_->mutex());
    for (int level = 0; level < levels; ++level) {
      const std::vector<FileMetaData*>& files = vstorage->LevelFiles(level);
      for (size_t k = 0; k < files.size(); ++k) {
        (*out)[level][k].being_compacted = files[k]->being_compacted;
      }
    }
  }
  db_impl_->ReturnAndCleanupSuperVersion(cfd_, sv);

  // The next level is sorted by key with disjoint files, so the files that
  // meet [smallest, largest] (both ends included, as rl-zero-overlap-bytes)
  // run from the first whose largest key is >= smallest to the last whose
  // smallest key is <= largest.
  for (int level = 0; level + 1 < levels; ++level) {
    const std::vector<RLFileMeta>& next = (*out)[level + 1];
    std::vector<uint64_t> prefix(next.size() + 1, 0);
    for (size_t k = 0; k < next.size(); ++k) {
      prefix[k + 1] = prefix[k] + next[k].bytes;
    }
    for (RLFileMeta& file : (*out)[level]) {
      const auto begin = std::partition_point(
          next.begin(), next.end(), [&](const RLFileMeta& g) {
            return ucmp->CompareWithoutTimestamp(g.largest, file.smallest) < 0;
          });
      const auto end =
          std::partition_point(begin, next.end(), [&](const RLFileMeta& g) {
            return ucmp->CompareWithoutTimestamp(g.smallest, file.largest) <= 0;
          });
      file.next_begin = static_cast<int>(begin - next.begin());
      file.next_end = static_cast<int>(end - next.begin());
      file.next_overlap_bytes = prefix[file.next_end] - prefix[file.next_begin];
    }
  }
}

void RLControllerHostImpl::SetJobCallback(
    std::function<void(const RLJobRecord&)> callback) {
  // Waits for a call in flight; the previous function is destroyed here.
  std::lock_guard<std::mutex> lock(callback_mu_);
  callback_ = std::move(callback);
}

void RLControllerHostImpl::Deliver(const RLJobRecord& record) {
  std::lock_guard<std::mutex> lock(callback_mu_);
  if (callback_) {
    callback_(record);
  }
}

Status RLControllerHostImpl::SetOptionsLocked(const std::vector<double>& m,
                                              int k0) {
  // Every digit a double needs, so the fork's validation sees the exact
  // values the plugin checked (std::to_string would round to six places).
  std::string vector;
  char buffer[32];
  for (size_t i = 0; i < m.size(); ++i) {
    snprintf(buffer, sizeof(buffer), "%.17g", m[i]);
    vector.append(i == 0 ? "" : ":").append(buffer);
  }
  // Research fork (host log schema 5): every SetOptions is timed while the
  // cost stride is positive (c_set).
  const bool timed = RLCostSampler::Enabled();
  const RLCostBucket bucket = RLCostSampler::CurrentBucket();
  const uint64_t start = timed ? RLCostSampler::Now() : 0;
  Status s = db_->SetOptions(
      db_->DefaultColumnFamily(),
      {{"level_target_multipliers", vector},
       {"level0_file_num_compaction_trigger", std::to_string(k0)}});
  if (timed) {
    RLCostSampler::Record(RLCostMetric::kSetOptions, bucket,
                          RLCostSampler::Elapsed(start, RLCostSampler::Now()));
  }
  return s;
}

bool RLControllerHostImpl::Apply(const std::vector<double>& m, int k0,
                                 std::string* error) {
  std::lock_guard<std::mutex> lock(apply_mu_);
  Status s;
  if (draining_.load(std::memory_order_acquire)) {
    s = Status::Aborted("RLControllerHost: the drain has started");
  } else if (db_ == nullptr) {
    s = Status::InvalidArgument("RLControllerHost: not attached");
  } else if (m.size() != static_cast<size_t>(options_.num_levels)) {
    s = Status::InvalidArgument(
        "RLControllerHost: " + std::to_string(m.size()) + " multipliers for " +
        std::to_string(options_.num_levels) + " levels");
  } else {
    s = SetOptionsLocked(m, k0);
  }
  if (!s.ok() && error != nullptr) {
    *error = s.ToString();
  }
  return s.ok();
}

Status RLControllerHostImpl::BeginDrain() {
  std::lock_guard<std::mutex> lock(apply_mu_);
  draining_.store(true, std::memory_order_release);
  if (db_ == nullptr) {
    return Status::OK();
  }
  const ROCKSDB_NAMESPACE::Options in_effect = db_->GetOptions();
  const bool native =
      in_effect.level0_file_num_compaction_trigger == options_.l0_trigger &&
      std::all_of(in_effect.level_target_multipliers.begin(),
                  in_effect.level_target_multipliers.end(),
                  [](double m) { return m == 1.0; });
  if (native) {
    return Status::OK();
  }
  return SetOptionsLocked(std::vector<double>(options_.num_levels, 1.0),
                          options_.l0_trigger);
}

RLJobRecord RLControllerHostImpl::CompactionRecord(
    const CompactionJobInfo& info, bool end) const {
  RLJobRecord record;
  record.kind = end ? RLJobRecord::Kind::kCompactionEnd
                    : RLJobRecord::Kind::kCompactionBegin;
  record.job_id = info.job_id;
  record.start_level = info.base_input_level;
  record.output_level = info.output_level;
  record.reason = static_cast<int>(info.compaction_reason);
  record.trivial = info.stats.num_input_files_trivially_moved > 0;
  record.s = info.rl_start_level_input_bytes;
  record.o = info.rl_output_level_input_bytes;
  record.x = end ? info.stats.total_output_bytes : 0;
  record.s_files = info.rl_start_level_input_files;
  record.o_files = info.rl_output_level_input_files;
  record.x_files = end ? static_cast<int>(info.stats.num_output_files) : 0;
  record.op = statistics_ == nullptr ? 0 : RLOperationCount(*statistics_);
  record.t_micros = CompactionPressureObserver::NowMicros();
  record.due_since_micros = info.rl_start_level_due_since_micros;
  record.ok = !end || info.status.ok();
  record.steps = StepCounts();
  return record;
}

void RLControllerHostImpl::OnTableFileCreated(
    const TableFileCreationInfo& info) {
  if (info.reason != TableFileCreationReason::kFlush || !info.status.ok()) {
    return;
  }
  std::lock_guard<std::mutex> lock(jobs_mu_);
  flush_bytes_[info.job_id] += info.file_size;
  flush_files_[info.job_id] += 1;
}

void RLControllerHostImpl::OnFlushCompleted(DB* /*db*/,
                                            const FlushJobInfo& info) {
  RLJobRecord record;
  record.kind = RLJobRecord::Kind::kFlushEnd;
  record.job_id = info.job_id;
  record.start_level = -1;
  record.output_level = 0;
  {
    // The file was created, and counted, before the flush installed it.
    std::lock_guard<std::mutex> lock(jobs_mu_);
    const auto it = flush_bytes_.find(info.job_id);
    if (it != flush_bytes_.end()) {
      record.x = it->second;
      flush_bytes_.erase(it);
    }
    const auto files = flush_files_.find(info.job_id);
    if (files != flush_files_.end()) {
      record.x_files = files->second;
      flush_files_.erase(files);
    }
  }
  record.op = statistics_ == nullptr ? 0 : RLOperationCount(*statistics_);
  record.t_micros = CompactionPressureObserver::NowMicros();
  record.steps = StepCounts();
  Deliver(record);
}

void RLControllerHostImpl::OnFlushBegin(DB* /*db*/, const FlushJobInfo& info) {
  RLJobRecord record;
  record.kind = RLJobRecord::Kind::kFlushBegin;
  record.job_id = info.job_id;
  record.start_level = -1;
  record.output_level = 0;
  record.op = statistics_ == nullptr ? 0 : RLOperationCount(*statistics_);
  record.t_micros = CompactionPressureObserver::NowMicros();
  record.steps = StepCounts();
  Deliver(record);
}

void RLControllerHostImpl::OnCompactionBegin(DB* /*db*/,
                                             const CompactionJobInfo& info) {
  {
    std::lock_guard<std::mutex> lock(jobs_mu_);
    running_[info.job_id] = info.base_input_level;
  }
  Deliver(CompactionRecord(info, /*end=*/false));
}

void RLControllerHostImpl::OnCompactionCompleted(
    DB* /*db*/, const CompactionJobInfo& info) {
  {
    std::lock_guard<std::mutex> lock(jobs_mu_);
    running_.erase(info.job_id);
  }
  Deliver(CompactionRecord(info, /*end=*/true));
}

// ponytail: dlopen from libc, which needs glibc 2.34 or later (the node's
// toolchain floor already implies it); link ${CMAKE_DL_LIBS} for older ones.
Status RLControllerPlugin::Load(const std::string& path,
                                const std::string& config_path,
                                RLControllerHost* host,
                                std::unique_ptr<RLControllerPlugin>* result) {
  dlerror();
  void* library = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
  if (library == nullptr) {
    const char* reason = dlerror();
    return Status::IOError("cannot load the controller plugin " + path,
                           reason == nullptr ? "" : reason);
  }
  auto create = reinterpret_cast<RLControllerCreateFn>(
      dlsym(library, "rl_controller_create"));
  auto destroy = reinterpret_cast<RLControllerDestroyFn>(
      dlsym(library, "rl_controller_destroy"));
  if (create == nullptr || destroy == nullptr) {
    dlclose(library);
    return Status::InvalidArgument(
        path + " lacks rl_controller_create or rl_controller_destroy");
  }
  // A plugin built against another version of the header would read and
  // call the host through the wrong layout.
  auto version = reinterpret_cast<RLControllerInterfaceVersionFn>(
      dlsym(library, "rl_controller_interface_version"));
  const int built = version == nullptr ? 0 : version();
  if (built != kRLControllerInterfaceVersion) {
    dlclose(library);
    return Status::InvalidArgument(
        path + " was built against controller interface " +
        (version == nullptr
             ? std::string("1 (no rl_controller_interface_version)")
             : std::to_string(built)) +
        "; this host is " + std::to_string(kRLControllerInterfaceVersion) +
        ": rebuild the plugin");
  }
  void* controller = create(host, config_path.c_str());
  result->reset(new RLControllerPlugin(library, destroy, controller));
  return Status::OK();
}

RLControllerPlugin::~RLControllerPlugin() {
  if (controller_ != nullptr) {
    destroy_(controller_);
  }
  dlclose(library_);
}

}  // namespace ROCKSDB_NAMESPACE
