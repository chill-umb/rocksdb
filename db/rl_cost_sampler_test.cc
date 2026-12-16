//  Copyright (c) Meta Platforms, Inc. and affiliates.
//  This source code is licensed under both the GPLv2 (found in the
//  COPYING file in the root directory) and Apache 2.0 License
//  (found in the LICENSE.Apache file in the root directory).
//
// Research fork (host log schema 5, 2026-12-15): RLCostSampler, the sampled
// foreground timings behind the online prices, and the host log's "cost"
// lines.

#include "db/rl_cost_sampler.h"

#include <chrono>
#include <cstdlib>
#include <fstream>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include "db/db_test_util.h"
#include "db/rl_controller_host.h"
#include "db/rl_read_counters.h"
#include "db/rl_scan_sampler.h"
#include "port/stack_trace.h"
#include "rocksdb/filter_policy.h"
#include "rocksdb/statistics.h"
#include "rocksdb/table.h"
#include "test_util/sync_point.h"

namespace ROCKSDB_NAMESPACE {
namespace {

constexpr int kBucketQuiet = static_cast<int>(RLCostBucket::kQuiet);
constexpr int kBucketL0 = static_cast<int>(RLCostBucket::kL0Only);
constexpr int kBucketDeep = static_cast<int>(RLCostBucket::kDeepOnly);
constexpr int kBucketFlush = static_cast<int>(RLCostBucket::kFlushOnly);
constexpr int kBucketMulti = static_cast<int>(RLCostBucket::kMulti);

int M(RLCostMetric m) { return static_cast<int>(m); }

uint64_t Count(const RLCostSnapshot& s, RLCostMetric m) {
  uint64_t total = 0;
  for (int b = 0; b < RLCostSnapshot::kBuckets; ++b) {
    total += s.count[M(m)][b];
  }
  return total;
}

uint64_t Nanos(const RLCostSnapshot& s, RLCostMetric m) {
  uint64_t total = 0;
  for (int b = 0; b < RLCostSnapshot::kBuckets; ++b) {
    total += s.nanos[M(m)][b];
  }
  return total;
}

double Mean(const RLCostSnapshot& s, RLCostMetric m) {
  const uint64_t n = Count(s, m);
  return n == 0 ? 0.0 : static_cast<double>(Nanos(s, m)) / n;
}

uint64_t Field(const std::string& line, const std::string& key) {
  const std::string needle = "\"" + key + "\":";
  const size_t at = line.find(needle);
  EXPECT_NE(std::string::npos, at) << key << " missing from " << line;
  if (at == std::string::npos) {
    return 0;
  }
  return std::strtoull(line.c_str() + at + needle.size(), nullptr, 10);
}

// A cost line's "m" rows.
std::vector<std::vector<uint64_t>> CostRows(const std::string& line) {
  std::vector<std::vector<uint64_t>> rows;
  size_t pos = line.find("\"m\":[");
  EXPECT_NE(std::string::npos, pos) << line;
  if (pos == std::string::npos) {
    return rows;
  }
  pos += 5;
  while (pos < line.size() && line[pos] == '[') {
    const size_t end = line.find(']', pos);
    std::vector<uint64_t> row;
    const char* p = line.c_str() + pos + 1;
    const char* stop = line.c_str() + end;
    while (p < stop) {
      char* next = nullptr;
      row.push_back(std::strtoull(p, &next, 10));
      p = next;
      if (p < stop && *p == ',') {
        ++p;
      }
    }
    rows.push_back(row);
    pos = end + 1;
    if (pos < line.size() && line[pos] == ',') {
      ++pos;
    }
  }
  return rows;
}

}  // namespace

class RLCostSamplerTest : public DBTestBase {
 public:
  RLCostSamplerTest()
      : DBTestBase("rl_cost_sampler_test", /*env_do_fsync=*/false),
        log_path_(dbname_ + ".host_log.jsonl") {}

  ~RLCostSamplerTest() override {
    Close();  // the DB's listener reference goes first
    host_log_.reset();
    RLCostSampler::Reset();  // process-wide: no stride leaks into other tests
    RLScanSampler::Reset();
#ifndef NDEBUG
    SyncPoint::GetInstance()->DisableProcessing();
    SyncPoint::GetInstance()->ClearAllCallBacks();
#endif
    std::remove(log_path_.c_str());
  }

  Options BaseOptions() {
    Options options;
    options.env = env_;
    options.create_if_missing = true;
    options.num_levels = 4;
    options.compaction_style = kCompactionStyleLevel;
    options.level_compaction_dynamic_level_bytes = false;
    options.disable_auto_compactions = true;
    options.compression = kNoCompression;
    options.write_buffer_size = 64 << 20;  // flush only when asked
    BlockBasedTableOptions table;
    table.filter_policy.reset(NewBloomFilterPolicy(10));
    table.whole_key_filtering = true;
    options.table_factory.reset(NewBlockBasedTableFactory(table));
    return options;
  }

  // The DB with a host log; the cost stride is set first, as db_bench does.
  void OpenWithHostLog(Options options, uint64_t cost_stride,
                       uint64_t snapshot_stride = 0) {
    host_log_.reset();
    RLCostSampler::Reset();
    RLScanSampler::Reset();
    RLReadCounters::Reset();
    RLCostSampler::SetStride(cost_stride);
    stats_ = CreateDBStatistics();
    options.statistics = stats_;
    ASSERT_OK(RLHostLog::Open(log_path_, stats_, options.num_levels,
                              &host_log_, snapshot_stride));
    options.listeners.push_back(host_log_);
    DestroyAndReopen(options);
  }

  // Even keys 0, 2, ..., 2 (n - 1), flushed to one L0 file.
  void WriteEvenKeysAndFlush(int n) {
    for (int i = 0; i < n; ++i) {
      ASSERT_OK(Put(Key(2 * i), std::string(100, 'v')));
    }
    ASSERT_OK(Flush());
  }

  RLCostSnapshot DrainNow() {
    RLCostSnapshot snap;
    RLCostSampler::Drain(&snap);
    return snap;
  }

  std::vector<std::string> Records(const std::string& type) {
    std::ifstream in(log_path_);
    std::vector<std::string> lines;
    std::string line;
    const std::string prefix = "{\"type\":\"" + type + "\"";
    while (std::getline(in, line)) {
      if (line.compare(0, prefix.size(), prefix) == 0) {
        lines.push_back(line);
      }
    }
    return lines;
  }

  const std::string log_path_;
  std::shared_ptr<Statistics> stats_;
  std::shared_ptr<RLHostLog> host_log_;
};

TEST_F(RLCostSamplerTest, StrideZeroIsNoOp) {
  OpenWithHostLog(BaseOptions(), /*cost_stride=*/0);
  WriteEvenKeysAndFlush(100);
  for (int i = 0; i < 50; ++i) {
    Get(Key(i));
  }
  {
    std::unique_ptr<Iterator> it(db_->NewIterator(ReadOptions()));
    for (it->Seek(Key(10)); it->Valid(); it->Next()) {
    }
  }
  ASSERT_OK(host_log_->Stamp(db_.get(), "t"));
  RLCostSnapshot snap;
  EXPECT_FALSE(RLCostSampler::Drain(&snap));
  EXPECT_TRUE(Records("cost").empty());
  const auto header = Records("header");
  ASSERT_EQ(1u, header.size());
  EXPECT_EQ(6u, Field(header[0], "schema"));
  EXPECT_EQ(0u, Field(header[0], "cost_stride"));
  EXPECT_EQ(0u, Field(header[0], "cost_clk_ns"));  // measured only if sampling
}

TEST_F(RLCostSamplerTest, GetNegativeVsPositiveProbes) {
  OpenWithHostLog(BaseOptions(), /*cost_stride=*/1);
  WriteEvenKeysAndFlush(2000);
  DrainNow();
  // Hits read a block; odd keys inside the file's range (1 .. 3997) are
  // rejected by the filter (about 1% pass falsely). 3,999 Gets, one probe
  // each. Hits first, then misses: timed and untimed samples alternate, so
  // alternating hits and misses would time only the hits.
  for (int i = 0; i < 2000; ++i) {
    EXPECT_EQ(std::string(100, 'v'), Get(Key(2 * i)));
  }
  for (int i = 0; i < 1999; ++i) {
    EXPECT_EQ("NOT_FOUND", Get(Key(2 * i + 1)));
  }
  const RLCostSnapshot s = DrainNow();
  EXPECT_GT(Count(s, RLCostMetric::kProbeNeg), 0u);
  EXPECT_GT(Count(s, RLCostMetric::kProbePos), 0u);
  EXPECT_GT(Count(s, RLCostMetric::kProbeNegL0), 0u);
  EXPECT_EQ(Count(s, RLCostMetric::kProbeNeg),
            Count(s, RLCostMetric::kProbeNegL0));  // one L0 file only
  EXPECT_EQ(Count(s, RLCostMetric::kProbePos),
            Count(s, RLCostMetric::kProbePosL0));  // one L0 file only
  EXPECT_GT(Mean(s, RLCostMetric::kProbePos),
            Mean(s, RLCostMetric::kProbeNeg));
  // Every Get is sampled at stride 1, half with inner timers.
  const uint64_t clean = Count(s, RLCostMetric::kGetClean);
  const uint64_t timed = Count(s, RLCostMetric::kGetTimed);
  EXPECT_EQ(3999u, clean + timed);
  EXPECT_LE(clean > timed ? clean - timed : timed - clean, 1u);
  // An inner-timed Get times its memtable lookup and its one probe.
  EXPECT_EQ(timed, Count(s, RLCostMetric::kMemtable));
  EXPECT_EQ(timed, Count(s, RLCostMetric::kProbeNeg) +
                       Count(s, RLCostMetric::kProbePos));
  EXPECT_EQ(2 * timed, Count(s, RLCostMetric::kGetInnerCalls));
  EXPECT_EQ(timed, Count(s, RLCostMetric::kGetFixed));
  EXPECT_GT(Nanos(s, RLCostMetric::kMemtable), 0u);
  // No background job ran: every sample is quiet.
  EXPECT_EQ(clean, s.count[M(RLCostMetric::kGetClean)][kBucketQuiet]);
}

TEST_F(RLCostSamplerTest, ScanNextThinkTimeImmunity) {
  OpenWithHostLog(BaseOptions(), /*cost_stride=*/1);
  RLCostSampler::SetNextStride(1);  // every Next timed
  WriteEvenKeysAndFlush(200);
  DrainNow();
  constexpr int kNexts = 10;
  constexpr auto kPause = std::chrono::milliseconds(3);
  {
    std::unique_ptr<Iterator> it(db_->NewIterator(ReadOptions()));
    it->Seek(Key(20));
    for (int i = 0; i < kNexts; ++i) {
      ASSERT_TRUE(it->Valid());
      std::this_thread::sleep_for(kPause);  // the application's own time
      it->Next();
    }
    ASSERT_TRUE(it->Valid());
  }  // the scan ends with its iterator
  const RLCostSnapshot s = DrainNow();
  EXPECT_EQ(1u, Count(s, RLCostMetric::kScanSeekTotal));
  EXPECT_EQ(1u, Count(s, RLCostMetric::kRunSeek));    // one L0 file
  EXPECT_EQ(1u, Count(s, RLCostMetric::kRunSeekL0));  // one L0 file
  // Ten Next calls, each reaching one entry (no hidden versions).
  EXPECT_EQ(static_cast<uint64_t>(kNexts),
            Count(s, RLCostMetric::kScanSteps));
  // The pauses between Next calls (30 ms in all) are not counted.
  EXPECT_LT(Nanos(s, RLCostMetric::kScanSteps), uint64_t{2000000});
  EXPECT_LT(Mean(s, RLCostMetric::kScanSteps), 500000.0);
}

TEST_F(RLCostSamplerTest, ScanStepsCountHiddenEntries) {
  OpenWithHostLog(BaseOptions(), /*cost_stride=*/1);
  RLCostSampler::SetNextStride(1);  // every Next timed
  WriteEvenKeysAndFlush(100);
  // Newer copies of keys 10..28 in a second L0 file hide the first file's.
  for (int i = 5; i < 15; ++i) {
    ASSERT_OK(Put(Key(2 * i), "w"));
  }
  ASSERT_OK(Flush());
  DrainNow();
  {
    std::unique_ptr<Iterator> it(db_->NewIterator(ReadOptions()));
    it->Seek(Key(0));
    for (int i = 0; i < 20; ++i) {
      ASSERT_TRUE(it->Valid());
      it->Next();
    }
  }
  const RLCostSnapshot s = DrainNow();
  EXPECT_EQ(2u, Count(s, RLCostMetric::kRunSeek));    // two L0 files
  EXPECT_EQ(2u, Count(s, RLCostMetric::kRunSeekL0));  // two L0 files
  // 20 entries returned by Next, and the 10 hidden older copies of keys
  // 10..28 stepped over on the way (the seek's first entry, key 0, is the
  // seek's).
  EXPECT_EQ(30u, Count(s, RLCostMetric::kScanSteps));
}

// Spec change (after gate zcgate-20261215): a sampled
// scan times one in 16 of its Next calls, the first one rotating from one
// sampled scan to the next.
TEST_F(RLCostSamplerTest, ScanTimesOneInSixteenNexts) {
  OpenWithHostLog(BaseOptions(), /*cost_stride=*/1);
  ASSERT_EQ(RLCostSampler::kDefaultNextStride, RLCostSampler::NextStride());
  WriteEvenKeysAndFlush(200);
  DrainNow();
  auto scan = [&](int nexts) {
    std::unique_ptr<Iterator> it(db_->NewIterator(ReadOptions()));
    it->Seek(Key(0));
    for (int i = 0; i < nexts; ++i) {
      ASSERT_TRUE(it->Valid());
      it->Next();
    }
  };
  // Three scans of 40 Nexts, first timed call 0, 1, 2: calls {0, 16, 32},
  // {1, 17, 33}, {2, 18, 34}, one entry each (no hidden versions).
  for (int i = 0; i < 3; ++i) {
    scan(40);
  }
  RLCostSnapshot s = DrainNow();
  EXPECT_EQ(3u, Count(s, RLCostMetric::kScanSeekTotal));
  EXPECT_EQ(9u, Count(s, RLCostMetric::kScanSteps));
  // A short scan is timed when its rotated call falls inside it: 5 Nexts
  // with first timed call 3 time one; 3 Nexts with first call 4 time none.
  scan(5);
  scan(3);
  s = DrainNow();
  EXPECT_EQ(2u, Count(s, RLCostMetric::kScanSeekTotal));
  EXPECT_EQ(1u, Count(s, RLCostMetric::kScanSteps));
}

// Hidden steps count only inside timed Next calls: with every second call
// timed, the calls leaving keys 12, 16, 20, 24 and 28 (each stepping over the
// older copy of the key it leaves) are timed, those leaving 10, 14, ... not.
TEST_F(RLCostSamplerTest, ScanHiddenStepsOnlyInTimedNexts) {
  OpenWithHostLog(BaseOptions(), /*cost_stride=*/1);
  RLCostSampler::SetNextStride(2);
  WriteEvenKeysAndFlush(100);
  for (int i = 5; i < 15; ++i) {
    ASSERT_OK(Put(Key(2 * i), "w"));
  }
  ASSERT_OK(Flush());
  DrainNow();
  {
    std::unique_ptr<Iterator> it(db_->NewIterator(ReadOptions()));
    it->Seek(Key(0));
    for (int i = 0; i < 20; ++i) {
      ASSERT_TRUE(it->Valid());
      it->Next();
    }
  }
  const RLCostSnapshot s = DrainNow();
  // Ten timed calls (0, 2, ..., 18) return one entry each; five of them step
  // over a hidden copy.
  EXPECT_EQ(15u, Count(s, RLCostMetric::kScanSteps));
}

TEST_F(RLCostSamplerTest, ActiveJobBucketing) {
  OpenWithHostLog(BaseOptions(), /*cost_stride=*/1);
  WriteEvenKeysAndFlush(10);
  DrainNow();
  auto get_once = [this](int expect_bucket, uint64_t expect_multi_jobs) {
    Get(Key(0));
    const RLCostSnapshot s = DrainNow();
    const int clean = M(RLCostMetric::kGetClean);
    const int timed = M(RLCostMetric::kGetTimed);
    for (int b = 0; b < RLCostSnapshot::kBuckets; ++b) {
      EXPECT_EQ(b == expect_bucket ? 1u : 0u,
                s.count[clean][b] + s.count[timed][b])
          << "bucket " << b;
    }
    EXPECT_EQ(expect_multi_jobs, s.multi_jobs[clean] + s.multi_jobs[timed]);
  };
  RLCostSampler::OnJobBegin(RLJobKind::kL0);
  get_once(kBucketL0, 0);
  RLCostSampler::OnJobBegin(RLJobKind::kDeep);
  get_once(kBucketMulti, 2);
  RLCostSampler::OnJobEnd(RLJobKind::kL0);
  get_once(kBucketDeep, 0);
  RLCostSampler::OnJobBegin(RLJobKind::kFlush);
  RLCostSampler::OnJobBegin(RLJobKind::kFlush);
  get_once(kBucketMulti, 3);
  RLCostSampler::OnJobEnd(RLJobKind::kFlush);
  RLCostSampler::OnJobEnd(RLJobKind::kDeep);
  get_once(kBucketFlush, 0);
  RLCostSampler::OnJobEnd(RLJobKind::kFlush);
  get_once(kBucketQuiet, 0);
  EXPECT_EQ(0u, RLCostSampler::ActiveJobs());
}

#ifndef NDEBUG  // sync points
TEST_F(RLCostSamplerTest, HostLogCountsARunningFlush) {
  OpenWithHostLog(BaseOptions(), /*cost_stride=*/1);
  WriteEvenKeysAndFlush(10);
  ASSERT_OK(Put(Key(1), "x"));
  DrainNow();
  // The flush has begun (its listener ran) and waits for the Get to finish.
  SyncPoint::GetInstance()->LoadDependency(
      {{"FlushJob::Start", "RLCostSamplerTest:FlushRunning"},
       {"RLCostSamplerTest:GetDone", "FlushJob::End"}});
  SyncPoint::GetInstance()->EnableProcessing();
  FlushOptions no_wait;
  no_wait.wait = false;
  ASSERT_OK(db_->Flush(no_wait));
  TEST_SYNC_POINT("RLCostSamplerTest:FlushRunning");
  EXPECT_EQ(RLCostBucket::kFlushOnly, RLCostSampler::CurrentBucket());
  Get(Key(0));
  const RLCostSnapshot during = DrainNow();
  TEST_SYNC_POINT("RLCostSamplerTest:GetDone");
  ASSERT_OK(dbfull()->TEST_WaitForFlushMemTable());
  SyncPoint::GetInstance()->DisableProcessing();
  EXPECT_EQ(1u, during.count[M(RLCostMetric::kGetClean)][kBucketFlush] +
                    during.count[M(RLCostMetric::kGetTimed)][kBucketFlush]);
  // The flush's end uncounts it.
  EXPECT_EQ(0u, RLCostSampler::ActiveJobs());
  EXPECT_EQ(RLCostBucket::kQuiet, RLCostSampler::CurrentBucket());
}
#endif  // NDEBUG

TEST_F(RLCostSamplerTest, RareBucketIsSampledFaster) {
  RLCostSampler::Reset();
  RLCostSampler::SetStride(64);
  RLCostBucket bucket = RLCostBucket::kMulti;
  int sampled = 0;
  // One in 8 until the bucket has 64 samples (512 operations), then one in
  // 64: 64 + 512 / 64 = 72 samples in 1,024 operations.
  for (int i = 0; i < 1024; ++i) {
    sampled += RLCostSampler::Decide(RLCostOp::kGet, &bucket) != 0 ? 1 : 0;
  }
  EXPECT_EQ(72, sampled);
  EXPECT_EQ(RLCostBucket::kQuiet, bucket);
  // A drain restarts the count: the next 512 are sampled one in 8 again.
  RLCostSnapshot snap;
  RLCostSampler::Drain(&snap);
  sampled = 0;
  for (int i = 0; i < 512; ++i) {
    sampled += RLCostSampler::Decide(RLCostOp::kGet, &bucket) != 0 ? 1 : 0;
  }
  EXPECT_EQ(64, sampled);
  // Spec change (after gate zcgate-20261215): scans leave the fast rate after 4
  // samples, not 64: 4 in the first 32 scans, then one in 64 of the other
  // 992 (15), 19 in 1,024.
  sampled = 0;
  for (int i = 0; i < 1024; ++i) {
    sampled += RLCostSampler::Decide(RLCostOp::kScan, &bucket) != 0 ? 1 : 0;
  }
  EXPECT_EQ(19, sampled);
  // Another kind keeps its own count.
  RLCostSampler::SetStride(0);
  EXPECT_EQ(0, RLCostSampler::Decide(RLCostOp::kPut, &bucket));
}

TEST_F(RLCostSamplerTest, UnstalledPutAndSetOptions) {
  Options options = BaseOptions();
  RLCostSampler::Reset();
  RLCostSampler::SetStride(1);
  stats_ = CreateDBStatistics();
  options.statistics = stats_;
  auto host = std::make_shared<RLControllerHostImpl>(stats_);
  options.listeners.push_back(host);
  DestroyAndReopen(options);
  ASSERT_OK(host->Attach(db_.get()));
  DrainNow();
  for (int i = 0; i < 100; ++i) {
    ASSERT_OK(Put(Key(i), "v"));
  }
  std::string error;
  ASSERT_TRUE(host->Apply({1.0, 1.5, 1.0, 1.0}, 3, &error)) << error;
  const RLCostSnapshot s = DrainNow();
  EXPECT_EQ(100u, Count(s, RLCostMetric::kPut));
  EXPECT_GT(Nanos(s, RLCostMetric::kPut), 0u);
  EXPECT_EQ(1u, Count(s, RLCostMetric::kSetOptions));
  EXPECT_GT(Nanos(s, RLCostMetric::kSetOptions), 0u);
  // Stride 0: SetOptions is not timed either.
  RLCostSampler::SetStride(0);
  ASSERT_TRUE(host->Apply({1.0, 1.0, 1.0, 1.0}, 4, &error)) << error;
  RLCostSnapshot after;
  EXPECT_FALSE(RLCostSampler::Drain(&after));
}

TEST_F(RLCostSamplerTest, HostLogSchema5RoundTrip) {
  OpenWithHostLog(BaseOptions(), /*cost_stride=*/1, /*snapshot_stride=*/1);
  WriteEvenKeysAndFlush(100);
  ASSERT_OK(host_log_->Stamp(db_.get(), "measure_start"));
  for (int i = 0; i < 100; ++i) {
    Get(Key(i));
  }
  {
    std::unique_ptr<Iterator> it(db_->NewIterator(ReadOptions()));
    it->Seek(Key(4));
    it->Next();
  }
  ASSERT_OK(host_log_->Stamp(db_.get(), "drain_end"));
  const auto header = Records("header");
  ASSERT_EQ(1u, header.size());
  EXPECT_EQ(6u, Field(header[0], "schema"));
  EXPECT_EQ(1u, Field(header[0], "cost_stride"));
  EXPECT_LE(Field(header[0], "cost_clk_ns"),
            RLCostSampler::kMaxClockPairNanos);
  const auto cost = Records("cost");
  ASSERT_FALSE(cost.empty());
  uint64_t gets = 0;
  for (const auto& line : cost) {
    SCOPED_TRACE(line);
    EXPECT_EQ(Field(header[0], "cost_clk_ns"), Field(line, "clk_ns"));
    const auto rows = CostRows(line);
    ASSERT_EQ(15u, rows.size());
    for (const auto& row : rows) {
      ASSERT_EQ(11u, row.size());
    }
    for (int b = 0; b < RLCostSnapshot::kBuckets; ++b) {
      gets += rows[M(RLCostMetric::kGetClean)][2 * b + 1] +
              rows[M(RLCostMetric::kGetTimed)][2 * b + 1];
    }
  }
  EXPECT_EQ(100u, gets);
  // The samples before a stamp are written before it: the last cost line
  // comes right before drain_end (the snapshot poller writes no cost line
  // under 16,000 operations), with an operation count no later than its own.
  std::ifstream in(log_path_);
  int last_cost = -1;
  int drain_end = -1;
  int index = 0;
  for (std::string line; std::getline(in, line); ++index) {
    if (line.rfind("{\"type\":\"cost\"", 0) == 0) {
      last_cost = index;
    } else if (line.find("\"name\":\"drain_end\"") != std::string::npos) {
      drain_end = index;
    }
  }
  ASSERT_GE(last_cost, 0);
  ASSERT_GT(drain_end, last_cost);
  EXPECT_LE(Field(cost.back(), "op"), Field(Records("stamp").back(), "op"));
}

// Schema 6 (2026-12-16): kProbePosL0 and kRunSeekL0 record L0-only subsets
// while kProbePos and kRunSeek continue to record all levels.
TEST_F(RLCostSamplerTest, L0AndDeeperLevelSplit) {
  OpenWithHostLog(BaseOptions(), /*cost_stride=*/1);
  // Put even keys 0..198 into L1 (via flush + manual compaction).
  WriteEvenKeysAndFlush(100);
  ASSERT_OK(db_->CompactRange(CompactRangeOptions(), nullptr, nullptr));
  // Put key 100 plus even keys 200..398 into L0 (auto compactions disabled).
  ASSERT_OK(Put(Key(100), std::string(100, 'l')));
  for (int i = 100; i < 200; ++i) {
    ASSERT_OK(Put(Key(2 * i), std::string(100, 'l')));
  }
  ASSERT_OK(Flush());
  DrainNow();

  // 50 hits strictly below L0's range -> deeper level (L1) probes only.
  for (int i = 0; i < 50; ++i) {
    EXPECT_EQ(std::string(100, 'v'), Get(Key(2 * i)));
  }
  // 50 hits inside L0 -> L0 positive probes only.
  for (int i = 100; i < 150; ++i) {
    EXPECT_EQ(std::string(100, 'l'), Get(Key(2 * i)));
  }
  // Seek inside both L0 [100, 398] and L1 [0, 198]: one L0 run seek and at
  // least one deeper run seek.
  {
    std::unique_ptr<Iterator> it(db_->NewIterator(ReadOptions()));
    it->Seek(Key(100));
    ASSERT_TRUE(it->Valid());
    it->Next();
  }
  const RLCostSnapshot s = DrainNow();
  EXPECT_GT(Count(s, RLCostMetric::kProbePosL0), 0u);
  EXPECT_GT(Count(s, RLCostMetric::kProbePos),
            Count(s, RLCostMetric::kProbePosL0));
  EXPECT_EQ(1u, Count(s, RLCostMetric::kRunSeekL0));
  EXPECT_GE(Count(s, RLCostMetric::kRunSeek), 2u);
  EXPECT_GT(Count(s, RLCostMetric::kRunSeek),
            Count(s, RLCostMetric::kRunSeekL0));
}

}  // namespace ROCKSDB_NAMESPACE

int main(int argc, char** argv) {
  ROCKSDB_NAMESPACE::port::InstallStackTraceHandler();
  ::testing::InitGoogleTest(&argc, argv);
  RegisterCustomObjects(argc, argv);
  return RUN_ALL_TESTS();
}
