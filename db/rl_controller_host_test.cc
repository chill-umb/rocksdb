//  Copyright (c) Meta Platforms, Inc. and affiliates.
//  This source code is licensed under both the GPLv2 (found in the
//  COPYING file in the root directory) and Apache 2.0 License
//  (found in the LICENSE.Apache file in the root directory).
//
// Research fork: the controller host (implementation plan WP2-WP4, §6.2):
// the host log (operation count, job records, H samples, stamps) and the
// controller host (snapshot, counters, job callback, Apply, the drain, and
// loading a plugin). The plugin case loads the library named by
// RL_TEST_PLUGIN, which 01b_build_test_trees.sh sets to the Debug plugin it
// builds first.

#include "db/rl_controller_host.h"

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <vector>

#include "db/compaction/compaction_pressure_observer.h"
#include "db/db_test_util.h"
#include "db/rl_read_counters.h"
#include "db/rl_scan_sampler.h"
#include "port/stack_trace.h"
#include "rocksdb/statistics.h"
#include "test_util/sync_point.h"
#include "util/random.h"

namespace ROCKSDB_NAMESPACE {
namespace {

// The number after "key": in a host-log line (all its values are flat
// unsigned integers, except `levels`, `tickers`, `type`, `name`, `cause`).
uint64_t Field(const std::string& line, const std::string& key) {
  const std::string needle = "\"" + key + "\":";
  const size_t at = line.find(needle);
  EXPECT_NE(std::string::npos, at) << key << " missing from " << line;
  if (at == std::string::npos) {
    return 0;
  }
  return std::strtoull(line.c_str() + at + needle.size(), nullptr, 10);
}

// A stamp's `levels`: one [probe, pass, hit, seek, get reopen, iterator
// reopen, reopen nanos] row per level.
std::vector<std::array<uint64_t, RLReadCounters::kKinds>> Levels(
    const std::string& line) {
  std::vector<std::array<uint64_t, RLReadCounters::kKinds>> rows;
  const std::string needle = "\"levels\":[";
  size_t pos = line.find(needle);
  EXPECT_NE(std::string::npos, pos);
  if (pos == std::string::npos) {
    return rows;
  }
  pos += needle.size();
  while (pos < line.size() && line[pos] == '[') {
    std::array<uint64_t, RLReadCounters::kKinds> row{};
    const char* p = line.c_str() + pos + 1;
    for (auto& value : row) {
      char* end = nullptr;
      value = std::strtoull(p, &end, 10);
      p = end + 1;  // past ',' or the row's ']'
    }
    rows.push_back(row);
    pos = static_cast<size_t>(p - line.c_str());
    if (pos < line.size() && line[pos] == ',') {
      ++pos;
    }
  }
  return rows;
}

// Schema 4: the rows of an array of integer arrays, `"key":[[a,b,...],...]`.
std::vector<std::vector<int64_t>> Rows(const std::string& line,
                                       const std::string& key) {
  std::vector<std::vector<int64_t>> rows;
  const std::string needle = "\"" + key + "\":[";
  size_t pos = line.find(needle);
  EXPECT_NE(std::string::npos, pos) << key << " missing from " << line;
  if (pos == std::string::npos) {
    return rows;
  }
  pos += needle.size();
  while (pos < line.size() && line[pos] == '[') {
    std::vector<int64_t> row;
    const char* p = line.c_str() + pos + 1;
    while (*p != ']') {
      char* end = nullptr;
      row.push_back(std::strtoll(p, &end, 10));
      p = *end == ',' ? end + 1 : end;
    }
    rows.push_back(row);
    pos = static_cast<size_t>(p + 1 - line.c_str());
    if (pos < line.size() && line[pos] == ',') {
      ++pos;
    }
  }
  return rows;
}

// A live file as a schema-4 fact row.
std::vector<int64_t> Facts(const LiveFileMetaData& f) {
  return {f.level,
          static_cast<int64_t>(f.file_number),
          static_cast<int64_t>(f.size),
          static_cast<int64_t>(f.num_entries),
          static_cast<int64_t>(f.smallest_seqno),
          static_cast<int64_t>(f.largest_seqno),
          static_cast<int64_t>(RLScanSampler::KeyPosition(f.smallestkey)),
          static_cast<int64_t>(RLScanSampler::KeyPosition(f.largestkey))};
}

}  // namespace

class RLControllerHostTest : public DBTestBase {
 public:
  RLControllerHostTest()
      : DBTestBase("rl_controller_host_test", /*env_do_fsync=*/false),
        log_path_(dbname_ + ".host_log.jsonl") {}

  ~RLControllerHostTest() override {
    RLScanSampler::Reset();  // process-wide: no stride leaks into other tests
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
    return options;
  }

  void OpenWithHostLog(Options options, uint64_t snapshot_stride = 0) {
    stats_ = CreateDBStatistics();
    options.statistics = stats_;
    ASSERT_OK(RLHostLog::Open(log_path_, stats_, options.num_levels,
                              &host_log_, snapshot_stride));
    options.listeners.push_back(host_log_);
    RLReadCounters::Reset();
    RLScanSampler::Reset();
    DestroyAndReopen(options);
  }

  std::vector<LiveFileMetaData> LiveFiles() {
    std::vector<LiveFileMetaData> files;
    db_->GetLiveFilesMetaData(&files);
    std::sort(files.begin(), files.end(),
              [](const LiveFileMetaData& a, const LiveFileMetaData& b) {
                return a.file_number < b.file_number;
              });
    return files;
  }

  void WriteKeys(int first, int last) {
    Random rnd(first);
    for (int i = first; i < last; ++i) {
      ASSERT_OK(Put(Key(i), rnd.RandomString(100)));
    }
  }

  // Lines of the host log, in file order, of one type ("" for all).
  std::vector<std::string> Records(const std::string& type = "") {
    std::ifstream in(log_path_);
    std::vector<std::string> lines;
    std::string line;
    const std::string prefix = "{\"type\":\"" + type + "\"";
    while (std::getline(in, line)) {
      if (type.empty() || line.compare(0, prefix.size(), prefix) == 0) {
        lines.push_back(line);
      }
    }
    return lines;
  }

  std::string JobRecord(const std::string& type, uint64_t job) {
    for (const auto& line : Records(type)) {
      if (Field(line, "job") == job) {
        return line;
      }
    }
    ADD_FAILURE() << "no " << type << " for job " << job;
    return "";
  }

  std::map<int, uint64_t> LevelBytes() {
    std::vector<LiveFileMetaData> files;
    db_->GetLiveFilesMetaData(&files);
    std::map<int, uint64_t> bytes;
    for (const auto& file : files) {
      bytes[file.level] += file.size;
    }
    return bytes;
  }

  uint64_t LiveSstBytes() {
    uint64_t bytes = 0;
    EXPECT_TRUE(db_->GetIntProperty(DB::Properties::kLiveSstFilesSize, &bytes));
    return bytes;
  }

  const std::string log_path_;
  std::shared_ptr<Statistics> stats_;
  std::shared_ptr<RLHostLog> host_log_;
};

TEST_F(RLControllerHostTest, OpenRefusesMissingStatisticsAndBadPath) {
  std::shared_ptr<RLHostLog> log;
  EXPECT_TRUE(RLHostLog::Open(log_path_, nullptr, 4, &log).IsInvalidArgument());
  EXPECT_TRUE(RLHostLog::Open(dbname_ + "/no/such/dir/host_log.jsonl",
                              CreateDBStatistics(), 4, &log)
                  .IsIOError());
  EXPECT_EQ(nullptr, log);
}

TEST_F(RLControllerHostTest, HeaderComesFirst) {
  OpenWithHostLog(BaseOptions());
  const auto lines = Records();
  ASSERT_FALSE(lines.empty());
  EXPECT_EQ(0u, lines[0].rfind("{\"type\":\"header\"", 0));
  // Schema 3 (D-23 §3(a), D-24 §2): the fg names and the snapshot stride.
  EXPECT_EQ(5u, Field(lines[0], "schema"));  // schema 5, 2026-12-15
  EXPECT_EQ(4u, Field(lines[0], "num_levels"));
  EXPECT_NE(std::string::npos,
            lines[0].find("\"fg\":[\"rocksdb.point.sst.probe\","
                          "\"rocksdb.bloom.filter.full.positive\","
                          "\"rocksdb.sorted.run.seek\","
                          "\"rocksdb.read.table.reopen\","
                          "\"rocksdb.number.db.next.found\","
                          "\"rocksdb.number.iter.skip\","
                          "\"rocksdb.number.keys.read\","
                          "\"rocksdb.number.db.seek\","
                          "\"rocksdb.number.keys.written\","
                          "\"rocksdb.read.table.reopen.nanos\","
                          "\"rocksdb.rl.scan.setup.nanos\"]"))
      << lines[0];
  EXPECT_EQ(0u, Field(lines[0], "stride"));
  EXPECT_GT(Field(lines[0], "t_us"), 0u);
  EXPECT_GT(Field(lines[0], "wall_us"), 0u);
}

// D-23 §3(a): a flush writes flush_begin, then flush_end and its h sample,
// with its file's bytes; job records and flush records carry the fg
// counters, which never decrease.
TEST_F(RLControllerHostTest, FlushRecordsAndForegroundCounters) {
  OpenWithHostLog(BaseOptions());
  WriteKeys(0, 50);
  ASSERT_OK(Flush());
  const auto lines = Records();
  int begin = -1, end = -1, h = -1;
  for (int i = 0; i < static_cast<int>(lines.size()); ++i) {
    if (lines[i].rfind("{\"type\":\"flush_begin\"", 0) == 0) {
      begin = i;
    } else if (lines[i].rfind("{\"type\":\"flush_end\"", 0) == 0) {
      end = i;
    } else if (lines[i].rfind("{\"type\":\"h\"", 0) == 0 && end >= 0 &&
               h < 0) {
      h = i;
    }
  }
  ASSERT_GE(begin, 0);
  ASSERT_GT(end, begin);
  ASSERT_EQ(end + 1, h);
  EXPECT_EQ(Field(lines[begin], "job"), Field(lines[end], "job"));
  EXPECT_EQ(Field(lines[end], "job"), Field(lines[h], "job"));
  EXPECT_EQ(1u, Field(lines[end], "files"));
  EXPECT_EQ(LiveSstBytes(), Field(lines[end], "x"));
  EXPECT_EQ(50u, Field(lines[end], "op"));
  // fg: 11 entries; entry 8 is the Puts, equal to op here.
  for (int i : {begin, end}) {
    const size_t at = lines[i].find("\"fg\":[");
    ASSERT_NE(std::string::npos, at);
    const std::string list =
        lines[i].substr(at + 6, lines[i].find(']', at) - at - 6);
    EXPECT_EQ(10, std::count(list.begin(), list.end(), ',')) << list;
  }
  const std::string fg_end =
      lines[end].substr(lines[end].find("\"fg\":["));
  int commas = 0;
  size_t pos = 6;
  while (commas < 8) {
    pos = fg_end.find(',', pos) + 1;
    ++commas;
  }
  EXPECT_EQ(50u, std::strtoull(fg_end.c_str() + pos, nullptr, 10));
}

// D-23 §3(a): with a stride, a snap whenever the operation count has advanced
// by at least the stride; with none, no snap.
TEST_F(RLControllerHostTest, SnapshotsFollowTheStride) {
  OpenWithHostLog(BaseOptions(), /*snapshot_stride=*/100);
  EXPECT_EQ(100u, Field(Records("header")[0], "stride"));
  for (int batch = 0; batch < 10; ++batch) {
    WriteKeys(batch * 100, (batch + 1) * 100);
    // The poller wakes every millisecond.
    env_->SleepForMicroseconds(20000);
  }
  const auto snaps = Records("snap");
  ASSERT_GE(snaps.size(), 9u);
  uint64_t last = 0;
  for (const auto& line : snaps) {
    const uint64_t op = Field(line, "op");
    EXPECT_GE(op, last + 100) << line;
    EXPECT_NE(std::string::npos, line.find("\"fg\":[")) << line;
    last = op;
  }
  host_log_.reset();  // joins the poller
}

TEST_F(RLControllerHostTest, NoSnapshotsWithoutAStride) {
  OpenWithHostLog(BaseOptions());
  WriteKeys(0, 300);
  env_->SleepForMicroseconds(20000);
  EXPECT_TRUE(Records("snap").empty());
}

TEST_F(RLControllerHostTest, OperationCountIsKeysWrittenGetsAndSeeks) {
  OpenWithHostLog(BaseOptions());
  EXPECT_EQ(0u, RLOperationCount(*stats_));
  for (int i = 0; i < 10; ++i) {
    ASSERT_OK(Put(Key(i), "v"));
  }
  for (int i = 0; i < 7; ++i) {
    Get(Key(i * 3));  // found or not, each Get is one operation
  }
  std::unique_ptr<Iterator> it(db_->NewIterator(ReadOptions()));
  it->Seek(Key(3));
  it->SeekForPrev(Key(5));
  it->Seek(Key(8));
  for (int i = 0; i < 4 && it->Valid(); ++i) {
    it->Next();  // a scan's steps are not operations
  }
  ASSERT_OK(it->status());
  EXPECT_EQ(10u + 7u + 3u, RLOperationCount(*stats_));
}

TEST_F(RLControllerHostTest, MergeRecordCarriesSourceOverlapAndOutputBytes) {
  OpenWithHostLog(BaseOptions());
  WriteKeys(0, 100);
  ASSERT_OK(Flush());
  MoveFilesToLevel(2);
  WriteKeys(50, 150);
  ASSERT_OK(Flush());
  MoveFilesToLevel(1);
  ASSERT_EQ("0,1,1", FilesPerLevel());
  auto before = LevelBytes();

  ASSERT_OK(dbfull()->TEST_CompactRange(1, nullptr, nullptr, nullptr,
                                        /*disallow_trivial_move=*/true));
  ASSERT_EQ("0,0,1", FilesPerLevel());
  const uint64_t output = LevelBytes()[2];

  const std::string end = Records("job_end").back();
  const uint64_t job = Field(end, "job");
  const std::string begin = JobRecord("job_begin", job);
  for (const auto& line : {begin, end}) {
    SCOPED_TRACE(line);
    EXPECT_EQ(1u, Field(line, "start_level"));
    EXPECT_EQ(2u, Field(line, "output_level"));
    EXPECT_EQ(0u, Field(line, "trivial"));
    EXPECT_EQ(before[1], Field(line, "s"));
    EXPECT_EQ(before[2], Field(line, "o"));
    EXPECT_EQ(0u, Field(line, "due_since_us"));  // manual
  }
  EXPECT_EQ(output, Field(end, "x"));
  EXPECT_EQ(1u, Field(end, "ok"));
  EXPECT_LE(Field(begin, "t_us"), Field(end, "t_us"));
  EXPECT_LE(Field(begin, "op"), Field(end, "op"));
}

TEST_F(RLControllerHostTest, TrivialMoveIsFlaggedWithTheBytesItMoves) {
  OpenWithHostLog(BaseOptions());
  WriteKeys(0, 100);
  ASSERT_OK(Flush());
  const uint64_t moved = LevelBytes()[0];
  ASSERT_GT(moved, 0u);

  ASSERT_OK(dbfull()->TEST_CompactRange(0, nullptr, nullptr));
  ASSERT_EQ("0,1", FilesPerLevel());

  const std::string end = Records("job_end").back();
  const std::string begin = JobRecord("job_begin", Field(end, "job"));
  for (const auto& line : {begin, end}) {
    SCOPED_TRACE(line);
    EXPECT_EQ(0u, Field(line, "start_level"));
    EXPECT_EQ(1u, Field(line, "output_level"));
    EXPECT_EQ(1u, Field(line, "trivial"));
    EXPECT_EQ(moved, Field(line, "s"));
    EXPECT_EQ(0u, Field(line, "o"));
  }
  EXPECT_EQ(0u, Field(end, "x"));
  EXPECT_EQ(1u, Field(end, "ok"));
  EXPECT_EQ(moved, LevelBytes()[1]);
}

TEST_F(RLControllerHostTest, AutomaticJobRecordsWhenItsLevelBecameDue) {
  Options options = BaseOptions();
  options.disable_auto_compactions = false;
  options.level0_file_num_compaction_trigger = 2;
  OpenWithHostLog(options);
  WriteKeys(0, 50);
  ASSERT_OK(Flush());
  WriteKeys(25, 75);
  ASSERT_OK(Flush());  // L0 reaches its trigger: score 1, due
  ASSERT_OK(dbfull()->TEST_WaitForCompact());

  const uint64_t opened = Field(Records("header")[0], "t_us");
  std::vector<std::string> from_l0;
  for (const auto& line : Records("job_begin")) {
    if (Field(line, "start_level") == 0) {
      from_l0.push_back(line);
    }
  }
  ASSERT_FALSE(from_l0.empty());
  const std::string& begin = from_l0.front();
  SCOPED_TRACE(begin);
  EXPECT_GE(Field(begin, "due_since_us"), opened);
  EXPECT_LE(Field(begin, "due_since_us"), Field(begin, "t_us"));
}

TEST_F(RLControllerHostTest, HSamplesFollowInstallsAndEndAtLiveSstBytes) {
  Options options = BaseOptions();
  options.disable_auto_compactions = false;
  options.level0_file_num_compaction_trigger = 2;
  OpenWithHostLog(options);
  for (int round = 0; round < 4; ++round) {
    WriteKeys(round * 30, round * 30 + 60);  // overlapping runs
    ASSERT_OK(Flush());
  }
  ASSERT_OK(dbfull()->TEST_WaitForCompact());

  int flushes = 0;
  int compactions = 0;
  for (const auto& line : Records("h")) {
    if (line.find("\"cause\":\"flush\"") != std::string::npos) {
      ++flushes;
    } else if (line.find("\"cause\":\"compaction\"") != std::string::npos) {
      ++compactions;
    }
  }
  int completed = 0;
  for (const auto& line : Records("job_end")) {
    completed += Field(line, "ok") == 1 ? 1 : 0;
  }
  EXPECT_EQ(4, flushes);
  EXPECT_GT(completed, 0);
  EXPECT_EQ(completed, compactions);
  EXPECT_EQ(Records("job_begin").size(), Records("job_end").size());
  EXPECT_EQ(LiveSstBytes(), Field(Records("h").back(), "h"));
  // Every h record carries "zo", one entry per level; the last one is the
  // current version's rocksdb.rl-zero-overlap-bytes (2026-11-04).
  for (const auto& line : Records("h")) {
    EXPECT_NE(std::string::npos, line.find("\"zo\":[")) << line;
  }
  {
    std::string zo;
    ASSERT_TRUE(db_->GetProperty(DB::Properties::kRLZeroOverlapBytes, &zo));
    EXPECT_NE(std::string::npos,
              Records("h").back().find("\"zo\":[" + zo + "]"))
        << Records("h").back();
  }

  uint64_t last_op = 0;
  for (const auto& line : Records()) {
    if (line.rfind("{\"type\":\"header\"", 0) == 0) {
      continue;
    }
    const uint64_t op = Field(line, "op");
    EXPECT_LE(last_op, op) << line;
    last_op = op;
  }
  EXPECT_EQ(RLOperationCount(*stats_), last_op);
}

TEST_F(RLControllerHostTest, StampCarriesCountersTickersAndStall) {
  // A table cache of one table (max_open_files 11, set back by a sync point
  // after SanitizeOptions raises it to 20; Debug builds only), closed before
  // the reads, so that the stamp's reopen columns are not all zero.
  Options options = BaseOptions();
  options.max_open_files = 11;
  SyncPoint::GetInstance()->SetCallBack(
      "SanitizeOptions::AfterChangeMaxOpenFiles",
      [](void* arg) { *static_cast<int*>(arg) = 11; });
  SyncPoint::GetInstance()->EnableProcessing();
  OpenWithHostLog(options);
  SyncPoint::GetInstance()->DisableProcessing();
  SyncPoint::GetInstance()->ClearAllCallBacks();
  WriteKeys(0, 100);
  ASSERT_OK(Flush());
  dbfull()->TEST_table_cache()->EraseUnRefEntries();
  for (int i = 0; i < 150; i += 7) {
    Get(Key(i));
  }
  {
    std::unique_ptr<Iterator> it(db_->NewIterator(ReadOptions()));
    it->Seek(Key(40));
    ASSERT_OK(it->status());
  }
  ASSERT_OK(host_log_->Stamp(db_.get(), "check", ",\"ok\":1"));

  const std::string line = Records("stamp").back();
  EXPECT_NE(std::string::npos, line.find("\"name\":\"check\""));
  EXPECT_EQ(1u, Field(line, "ok"));
  EXPECT_EQ(RLOperationCount(*stats_), Field(line, "op"));
  EXPECT_EQ(LiveSstBytes(), Field(line, "h"));
  std::map<std::string, std::string> db_stats;
  ASSERT_TRUE(db_->GetMapProperty(DB::Properties::kDBStats, &db_stats));
  EXPECT_EQ(std::strtoull(db_stats["db.user_write_stall_micros"].c_str(),
                          nullptr, 10),
            Field(line, "stall_micros"));

  const auto levels = Levels(line);
  ASSERT_EQ(4u, levels.size());
  const std::pair<RLReadCounter, Tickers> pairs[] = {
      {RLReadCounter::kProbe, POINT_SST_PROBE},
      {RLReadCounter::kFilterPass, BLOOM_FILTER_FULL_POSITIVE},
      {RLReadCounter::kFilterHit, BLOOM_FILTER_FULL_TRUE_POSITIVE},
      {RLReadCounter::kSeek, SORTED_RUN_SEEK},
      {RLReadCounter::kGetReopen, READ_TABLE_REOPEN},
      {RLReadCounter::kReopenNanos, READ_TABLE_REOPEN_NANOS},
  };
  for (const auto& [kind, ticker] : pairs) {
    uint64_t sum = 0;
    for (const auto& row : levels) {
      sum += row[static_cast<int>(kind)];
      // One ticker counts both kinds of reopen.
      if (kind == RLReadCounter::kGetReopen) {
        sum += row[static_cast<int>(RLReadCounter::kIterReopen)];
      }
    }
    std::string name;
    for (const auto& entry : TickersNameMap) {
      if (entry.first == ticker) {
        name = entry.second;
      }
    }
    SCOPED_TRACE(name);
    EXPECT_EQ(stats_->getTickerCount(ticker), Field(line, name));
    EXPECT_EQ(Field(line, name), sum);
  }
  EXPECT_GT(levels[0][static_cast<int>(RLReadCounter::kProbe)], 0u);
  EXPECT_GT(levels[0][static_cast<int>(RLReadCounter::kSeek)], 0u);
  EXPECT_GT(levels[0][static_cast<int>(RLReadCounter::kGetReopen)], 0u);
  EXPECT_GT(levels[0][static_cast<int>(RLReadCounter::kReopenNanos)], 0u);
}

// 2026-11-04: merge records count their input files per level and, at the
// end, the files they wrote; a trivial move writes none.
TEST_F(RLControllerHostTest, MergeRecordsCountTheirFiles) {
  OpenWithHostLog(BaseOptions());
  WriteKeys(0, 200);
  ASSERT_OK(Flush());
  MoveFilesToLevel(1);
  for (int round = 0; round < 3; ++round) {
    WriteKeys(round * 50, round * 50 + 80);  // overlapping L0 files
    ASSERT_OK(Flush());
  }
  ASSERT_EQ("3,1", FilesPerLevel());

  ASSERT_OK(dbfull()->TEST_CompactRange(0, nullptr, nullptr, nullptr,
                                        /*disallow_trivial_move=*/true));
  const std::string end = Records("job_end").back();
  const std::string begin = JobRecord("job_begin", Field(end, "job"));
  for (const auto& line : {begin, end}) {
    SCOPED_TRACE(line);
    EXPECT_EQ(0u, Field(line, "start_level"));
    EXPECT_EQ(3u, Field(line, "sn"));
    EXPECT_EQ(1u, Field(line, "on"));
  }
  EXPECT_EQ(static_cast<uint64_t>(NumTableFilesAtLevel(1)), Field(end, "xn"));
  EXPECT_EQ(std::string::npos, begin.find("\"xn\":"));

  // A trivial move: one input file at the start level, nothing written.
  WriteKeys(1000, 1050);
  ASSERT_OK(Flush());
  ASSERT_OK(dbfull()->TEST_CompactRange(0, nullptr, nullptr));
  const std::string moved = Records("job_end").back();
  SCOPED_TRACE(moved);
  EXPECT_EQ(1u, Field(moved, "trivial"));
  EXPECT_EQ(1u, Field(moved, "sn"));
  EXPECT_EQ(0u, Field(moved, "on"));
  EXPECT_EQ(0u, Field(moved, "xn"));
}

// 2026-11-04: every stamp carries the run's options, the values the
// controller host gives the plugin (RLReadHostOptions).
TEST_F(RLControllerHostTest, StampCarriesTheRunsOptions) {
  Options options = BaseOptions();
  options.soft_pending_compaction_bytes_limit = 3ull << 30;
  options.hard_pending_compaction_bytes_limit = 7ull << 30;
  options.delayed_write_rate = 5 << 20;
  options.target_file_size_base = 3 << 20;
  options.max_background_jobs = 8;
  OpenWithHostLog(options);
  ASSERT_OK(Put(Key(1), "v"));
  ASSERT_OK(host_log_->Stamp(db_.get(), "measure_start"));
  const std::string stamp = Records("stamp").back();
  SCOPED_TRACE(stamp);
  ASSERT_NE(std::string::npos, stamp.find("\"options\":{"));
  RLHostOptions o;
  ASSERT_OK(RLReadHostOptions(db_.get(), &o));
  EXPECT_EQ(3ull << 30, o.soft_pending_bytes_limit);
  EXPECT_EQ(o.soft_pending_bytes_limit,
            Field(stamp, "soft_pending_bytes_limit"));
  EXPECT_EQ(o.hard_pending_bytes_limit,
            Field(stamp, "hard_pending_bytes_limit"));
  EXPECT_EQ(5u << 20, Field(stamp, "delayed_write_rate"));
  EXPECT_EQ(3u << 20, Field(stamp, "target_file_size_base"));
  EXPECT_EQ(o.max_compaction_bytes, Field(stamp, "max_compaction_bytes"));
  EXPECT_EQ(4u, Field(stamp, "num_levels"));
  EXPECT_EQ(static_cast<uint64_t>(o.l0_slowdown_trigger),
            Field(stamp, "l0_slowdown_trigger"));
  EXPECT_EQ(2u, Field(stamp, "max_flushes"));
  EXPECT_EQ(1u, Field(stamp, "max_compactions"));
  EXPECT_EQ(6u, Field(stamp, "max_compactions_speedup"));
  EXPECT_EQ(static_cast<uint64_t>(options.compaction_pri),
            Field(stamp, "compaction_pri"));
  EXPECT_EQ(0u, Field(stamp, "dynamic_level_bytes"));
}

// 2026-11-04: h records carry the keys and bytes written and the write
// controller's state; snaps carry the bytes written.
TEST_F(RLControllerHostTest, HAndSnapRecordsCarryTheWriteState) {
  OpenWithHostLog(BaseOptions(), /*snapshot_stride=*/10);
  WriteKeys(0, 100);
  ASSERT_OK(Flush());
  const std::string h = Records("h").back();
  SCOPED_TRACE(h);
  EXPECT_EQ(stats_->getTickerCount(NUMBER_KEYS_WRITTEN), Field(h, "kw"));
  EXPECT_EQ(stats_->getTickerCount(BYTES_WRITTEN), Field(h, "bw"));
  EXPECT_EQ(0u, Field(h, "ws"));
  EXPECT_EQ(0u, Field(h, "wd"));
  EXPECT_EQ(0u, Field(h, "sp"));
  // No delay yet: the rate state is the cap.
  EXPECT_EQ(dbfull()->GetDBOptions().delayed_write_rate, Field(h, "dr"));
  // Wait for a snap that follows the last write.
  for (int i = 0; i < 2000 && Records("snap").empty(); ++i) {
    env_->SleepForMicroseconds(1000);
  }
  ASSERT_FALSE(Records("snap").empty());
  uint64_t last_bw = 0;
  for (const auto& snap : Records("snap")) {
    EXPECT_LE(last_bw, Field(snap, "bw")) << snap;
    last_bw = Field(snap, "bw");
  }
  EXPECT_LE(last_bw, stats_->getTickerCount(BYTES_WRITTEN));
  EXPECT_GT(last_bw, 0u);
}

// The controller host (plan WP2), registered as a listener when the DB
// opens and attached afterwards, as db_bench does.
// Schema 4 (2026-11-29): a flush_end carries its file's facts.
TEST_F(RLControllerHostTest, FlushEndCarriesItsFilesFacts) {
  OpenWithHostLog(BaseOptions());
  WriteKeys(0, 100);
  ASSERT_OK(Flush());
  const std::vector<LiveFileMetaData> files = LiveFiles();
  ASSERT_EQ(1u, files.size());
  const std::string end = Records("flush_end").back();
  SCOPED_TRACE(end);
  const auto out = Rows(end, "out");
  ASSERT_EQ(1u, out.size());
  EXPECT_EQ(Facts(files[0]), out[0]);
  EXPECT_EQ(100, out[0][3]);
  EXPECT_EQ(static_cast<int64_t>(RLScanSampler::KeyPosition(Key(0))),
            out[0][6]);
}

// Schema 4: a merge's job_end carries its records in and out, its inputs by
// level and the facts of the files it adds; a trivial move's "out" is the
// relinked file one level down, with its records.
TEST_F(RLControllerHostTest, MergeEndCarriesInputsRecordsAndOutputs) {
  OpenWithHostLog(BaseOptions());
  WriteKeys(0, 200);
  ASSERT_OK(Flush());
  MoveFilesToLevel(1);
  for (int round = 0; round < 3; ++round) {
    WriteKeys(round * 50, round * 50 + 80);  // overlapping L0 files
    ASSERT_OK(Flush());
  }
  ASSERT_EQ("3,1", FilesPerLevel());
  std::map<uint64_t, LiveFileMetaData> inputs;
  for (const auto& f : LiveFiles()) {
    inputs[f.file_number] = f;
  }

  ASSERT_OK(dbfull()->TEST_CompactRange(0, nullptr, nullptr, nullptr,
                                        /*disallow_trivial_move=*/true));
  const std::string end = Records("job_end").back();
  SCOPED_TRACE(end);
  uint64_t rin = 0;
  const auto in = Rows(end, "in");
  ASSERT_EQ(4u, in.size());
  for (const auto& row : in) {
    ASSERT_EQ(2u, row.size());
    const LiveFileMetaData& f = inputs.at(static_cast<uint64_t>(row[1]));
    EXPECT_EQ(f.level, row[0]);
    rin += f.num_entries;
  }
  EXPECT_EQ(rin, Field(end, "rin"));
  EXPECT_EQ(200u, Field(end, "rout"));  // 200 distinct keys survive
  const std::vector<LiveFileMetaData> now = LiveFiles();
  const auto out = Rows(end, "out");
  ASSERT_EQ(now.size(), out.size());
  for (size_t k = 0; k < now.size(); ++k) {
    EXPECT_EQ(Facts(now[k]), out[k]);
  }

  WriteKeys(1000, 1050);
  ASSERT_OK(Flush());
  const LiveFileMetaData moved = LiveFiles().back();
  ASSERT_EQ(0, moved.level);
  ASSERT_OK(dbfull()->TEST_CompactRange(0, nullptr, nullptr));
  const std::string triv = Records("job_end").back();
  SCOPED_TRACE(triv);
  EXPECT_EQ(1u, Field(triv, "trivial"));
  EXPECT_EQ(0u, Field(triv, "rin"));
  const auto tout = Rows(triv, "out");
  ASSERT_EQ(1u, tout.size());
  std::vector<int64_t> expect = Facts(moved);
  expect[0] = 1;
  EXPECT_EQ(expect, tout[0]);
}

// Schema 4: a stamp carries every live file's facts.
TEST_F(RLControllerHostTest, StampCarriesTheTree) {
  OpenWithHostLog(BaseOptions());
  WriteKeys(0, 100);
  ASSERT_OK(Flush());
  MoveFilesToLevel(2);
  WriteKeys(50, 120);
  ASSERT_OK(Flush());
  ASSERT_OK(host_log_->Stamp(db_.get(), "t", ""));
  const std::string stamp = Records("stamp").back();
  SCOPED_TRACE(stamp);
  auto tree = Rows(stamp, "tree");
  std::sort(tree.begin(), tree.end(),
            [](const std::vector<int64_t>& a, const std::vector<int64_t>& b) {
              return a[1] < b[1];
            });
  const std::vector<LiveFileMetaData> files = LiveFiles();
  ASSERT_EQ(files.size(), tree.size());
  for (size_t k = 0; k < files.size(); ++k) {
    EXPECT_EQ(Facts(files[k]), tree[k]);
  }
}

// Schema 4: one in `stride` forward seeks is followed; each sample's hidden
// steps are the scan's own share of the per-level hidden-step counters.
TEST_F(RLControllerHostTest, ScansAreSampledAtTheStride) {
  OpenWithHostLog(BaseOptions());
  // Keys whose first 8 bytes differ, so that their key positions do.
  auto K = [](int i) {
    char buffer[16];
    snprintf(buffer, sizeof(buffer), "%08d", i);
    return std::string(buffer);
  };
  for (int i = 0; i < 100; ++i) {
    ASSERT_OK(Put(K(i), "v"));
  }
  ASSERT_OK(Flush());
  for (int i = 10; i < 20; ++i) {
    ASSERT_OK(Put(K(i), "w"));  // newer copies in the memtable hide the file's
  }
  auto hidden_steps = [] {
    uint64_t total = 0;
    for (int level = 0; level < RLReadCounters::kMaxLevels; ++level) {
      total += RLReadCounters::Get(level, RLReadCounter::kHiddenStep);
    }
    return total;
  };

  RLScanSampler::SetStride(1);
  const uint64_t hidden_before = hidden_steps();
  {
    std::unique_ptr<Iterator> it(db_->NewIterator(ReadOptions()));
    it->Seek(K(10));
    for (int i = 0; i < 4; ++i) {
      ASSERT_TRUE(it->Valid());
      it->Next();
    }
    ASSERT_TRUE(it->Valid());
    it->Seek(K(50));
    it->Next();
    it->Next();
    ASSERT_TRUE(it->Valid());
  }
  const uint64_t hidden = hidden_steps() - hidden_before;
  RLScanSampler::SetStride(2);
  {
    std::unique_ptr<Iterator> it(db_->NewIterator(ReadOptions()));
    for (int k = 0; k < 4; ++k) {
      it->Seek(K(60 + k));
    }
  }
  ASSERT_OK(host_log_->Stamp(db_.get(), "t", ""));
  const std::vector<std::string> lines = Records("scans");
  ASSERT_EQ(1u, lines.size());
  SCOPED_TRACE(lines[0]);
  EXPECT_EQ(0u, Field(lines[0], "dropped"));
  const auto s = Rows(lines[0], "s");
  ASSERT_EQ(4u, s.size());
  auto pos = [&K](int i) {
    return static_cast<int64_t>(RLScanSampler::KeyPosition(K(i)));
  };
  EXPECT_EQ((std::vector<int64_t>{pos(10), pos(14), 5}),
            std::vector<int64_t>(s[0].begin(), s[0].begin() + 3));
  EXPECT_EQ((std::vector<int64_t>{pos(50), pos(52), 3, 0}), s[1]);
  EXPECT_GT(s[0][3], 0);
  EXPECT_EQ(static_cast<int64_t>(hidden), s[0][3] + s[1][3]);
  // Stride 2: two of the four seeks, each ending on the key it found.
  EXPECT_EQ((std::vector<int64_t>{pos(60), pos(60), 1, 0}), s[2]);
  EXPECT_EQ((std::vector<int64_t>{pos(62), pos(62), 1, 0}), s[3]);

  // Stride 0 samples nothing and writes no scans line.
  RLScanSampler::SetStride(0);
  {
    std::unique_ptr<Iterator> it(db_->NewIterator(ReadOptions()));
    it->Seek(K(0));
  }
  ASSERT_OK(host_log_->Stamp(db_.get(), "t2", ""));
  EXPECT_EQ(1u, Records("scans").size());
}

class RLControllerHostImplTest : public RLControllerHostTest {
 public:
  void OpenWithHost(Options options) {
    stats_ = CreateDBStatistics();
    options.statistics = stats_;
    host_ = std::make_shared<RLControllerHostImpl>(stats_);
    options.listeners.push_back(host_);
    RLReadCounters::Reset();
    DestroyAndReopen(options);
    ASSERT_OK(host_->Attach(db_.get()));
  }

  // A tree with files at L0, L1 and L2.
  void BuildTree() {
    WriteKeys(0, 100);
    ASSERT_OK(Flush());
    MoveFilesToLevel(2);
    WriteKeys(50, 150);
    ASSERT_OK(Flush());
    MoveFilesToLevel(1);
    WriteKeys(200, 260);
    ASSERT_OK(Flush());
    ASSERT_EQ("1,1,1", FilesPerLevel());
  }

  // The host and the host log on one DB, as db_bench runs a controller arm.
  void OpenWithHostAndLog(Options options) {
    stats_ = CreateDBStatistics();
    options.statistics = stats_;
    ASSERT_OK(
        RLHostLog::Open(log_path_, stats_, options.num_levels, &host_log_));
    host_ = std::make_shared<RLControllerHostImpl>(stats_);
    options.listeners.push_back(host_log_);
    options.listeners.push_back(host_);
    RLReadCounters::Reset();
    DestroyAndReopen(options);
    ASSERT_OK(host_->Attach(db_.get()));
  }

  // The property rocksdb.rl-zero-overlap-bytes, one value per level.
  std::vector<uint64_t> ZeroOverlapProperty() {
    std::string text;
    EXPECT_TRUE(db_->GetProperty(DB::Properties::kRLZeroOverlapBytes, &text));
    std::vector<uint64_t> values;
    std::stringstream in(text);
    for (std::string item; std::getline(in, item, ',');) {
      values.push_back(std::strtoull(item.c_str(), nullptr, 10));
    }
    return values;
  }

  std::shared_ptr<RLControllerHostImpl> host_;
};

TEST_F(RLControllerHostImplTest, AttachNeedsStatisticsAndRunsOnce) {
  RLControllerHostImpl without(nullptr);
  EXPECT_TRUE(without.Attach(db_.get()).IsInvalidArgument());
  OpenWithHost(BaseOptions());
  EXPECT_TRUE(host_->Attach(db_.get()).IsInvalidArgument());
}

TEST_F(RLControllerHostImplTest, OptionsAreTheRunsOwn) {
  Options options = BaseOptions();
  options.max_bytes_for_level_multiplier = 6;
  options.max_bytes_for_level_base = 16 << 20;
  options.level0_file_num_compaction_trigger = 3;
  options.level0_slowdown_writes_trigger = 17;
  options.level0_stop_writes_trigger = 30;
  OpenWithHost(options);
  const RLHostOptions o = host_->Options();
  EXPECT_EQ(4, o.num_levels);
  EXPECT_EQ(6.0, o.level_multiplier);
  EXPECT_EQ(std::vector<int>(4, 1), o.level_multiplier_additional);
  EXPECT_EQ(16u << 20, o.base_level_bytes);
  EXPECT_EQ(64u << 20, o.write_buffer_size);
  EXPECT_EQ(3, o.l0_trigger);
  EXPECT_EQ(17, o.l0_slowdown_trigger);
  EXPECT_EQ(30, o.l0_stop_trigger);
}

TEST_F(RLControllerHostImplTest, SnapshotDescribesTheTree) {
  OpenWithHost(BaseOptions());
  BuildTree();
  ASSERT_OK(Put(Key(1000), "in the memtable"));
  const auto bytes = LevelBytes();
  const auto snapshot = host_->Snapshot();
  ASSERT_EQ(4u, snapshot->levels.size());
  for (int level = 0; level < 4; ++level) {
    SCOPED_TRACE(level);
    const RLLevelSnapshot& l = snapshot->levels[level];
    EXPECT_EQ(bytes.count(level) ? bytes.at(level) : 0u, l.bytes);
    EXPECT_EQ(NumTableFilesAtLevel(level), l.num_files);
    EXPECT_EQ(0u, l.bytes_compacting);
    EXPECT_EQ(0, l.num_files_compacting);
  }
  // Static ladder: C_1 = max_bytes_for_level_base, C_i = C_1 T^(i-1).
  const uint64_t base = Options().max_bytes_for_level_base;
  EXPECT_EQ(base, snapshot->levels[1].target_bytes);
  EXPECT_EQ(base * 10, snapshot->levels[2].target_bytes);
  // L0's score is its file count over the trigger.
  EXPECT_EQ(1.0 / Options().level0_file_num_compaction_trigger,
            snapshot->levels[0].score);
  EXPECT_EQ(0u, snapshot->levels[0].due_since_micros);
  EXPECT_EQ(3u, snapshot->score_order.size());
  EXPECT_EQ(0, snapshot->score_order[0]);  // the highest score
  EXPECT_EQ(LiveSstBytes(), snapshot->live_sst_bytes);
  uint64_t pending = 0;
  ASSERT_TRUE(db_->GetIntProperty(
      DB::Properties::kEstimatePendingCompactionBytes, &pending));
  EXPECT_EQ(pending, snapshot->pending_compaction_bytes);
  EXPECT_EQ(std::vector<double>(4, 1.0), snapshot->level_target_multipliers);
  EXPECT_EQ(Options().level0_file_num_compaction_trigger, snapshot->l0_trigger);
  EXPECT_EQ(-1, snapshot->running_start_level);
  uint64_t memtable = 0;
  ASSERT_TRUE(
      db_->GetIntProperty(DB::Properties::kCurSizeActiveMemTable, &memtable));
  EXPECT_EQ(memtable, snapshot->active_memtable_bytes);
  EXPECT_GT(snapshot->active_memtable_bytes, 0u);
  EXPECT_FALSE(snapshot->write_stopped);
  EXPECT_GT(snapshot->generation, 0u);

  // A later install publishes a later snapshot.
  ASSERT_OK(Flush());
  EXPECT_GT(host_->Snapshot()->generation, snapshot->generation);
  EXPECT_EQ(2, host_->Snapshot()->levels[0].num_files);
}

// A tree whose highest score is L1's, over its target: the order is by score,
// not by level; L1 is due since the install that made it due; the pending
// estimate is the property's and not zero.
TEST_F(RLControllerHostImplTest, SnapshotRanksByScoreAndMarksDueLevels) {
  Options options = BaseOptions();
  // L1 (800 keys, ~90 KiB) is over its target; L0 (one ~7 KiB file) scores
  // by its file count, 1/4; L2 (100 keys) is far below its 640 KiB.
  options.max_bytes_for_level_base = 64 << 10;
  OpenWithHost(options);
  const uint64_t start = CompactionPressureObserver::NowMicros();
  WriteKeys(0, 100);
  ASSERT_OK(Flush());
  MoveFilesToLevel(2);
  WriteKeys(1000, 1800);
  ASSERT_OK(Flush());
  MoveFilesToLevel(1);
  WriteKeys(200, 260);
  ASSERT_OK(Flush());
  ASSERT_EQ("1,1,1", FilesPerLevel());

  const auto snapshot = host_->Snapshot();
  ASSERT_EQ(4u, snapshot->levels.size());
  EXPECT_GT(snapshot->levels[1].score, 1.0);
  EXPECT_EQ(0.25, snapshot->levels[0].score);
  EXPECT_LT(snapshot->levels[2].score, 0.25);
  EXPECT_EQ(std::vector<int>({1, 0, 2}), snapshot->score_order);
  EXPECT_GE(snapshot->levels[1].due_since_micros, start);
  EXPECT_LE(snapshot->levels[1].due_since_micros, snapshot->t_micros);
  EXPECT_EQ(0u, snapshot->levels[0].due_since_micros);
  EXPECT_EQ(0u, snapshot->levels[2].due_since_micros);
  uint64_t pending = 0;
  ASSERT_TRUE(db_->GetIntProperty(
      DB::Properties::kEstimatePendingCompactionBytes, &pending));
  EXPECT_GT(pending, 0u);
  EXPECT_EQ(pending, snapshot->pending_compaction_bytes);
}

TEST_F(RLControllerHostImplTest, CountersAreTheTickers) {
  OpenWithHost(BaseOptions());
  BuildTree();
  for (int i = 0; i < 300; i += 7) {
    Get(Key(i));
  }
  {
    std::unique_ptr<Iterator> it(db_->NewIterator(ReadOptions()));
    it->Seek(Key(40));
    ASSERT_OK(it->status());
  }
  const RLOpCounts ops = host_->OpCounts();
  EXPECT_EQ(RLOperationCount(*stats_), ops.total());
  EXPECT_EQ(RLOperationCount(*stats_), host_->OpCount());
  EXPECT_EQ(stats_->getTickerCount(NUMBER_KEYS_WRITTEN), ops.keys_written);
  EXPECT_EQ(stats_->getTickerCount(NUMBER_KEYS_READ), ops.keys_read);
  EXPECT_EQ(stats_->getTickerCount(NUMBER_DB_SEEK), ops.seeks);
  EXPECT_EQ(stats_->getTickerCount(BYTES_WRITTEN), ops.bytes_written);

  std::vector<RLLevelReadCounts> reads;
  host_->ReadCounters(&reads);
  ASSERT_EQ(4u, reads.size());
  RLLevelReadCounts sum;
  for (const auto& level : reads) {
    sum.probes += level.probes;
    sum.filter_passes += level.filter_passes;
    sum.filter_hits += level.filter_hits;
    sum.seeks += level.seeks;
  }
  EXPECT_EQ(stats_->getTickerCount(POINT_SST_PROBE), sum.probes);
  EXPECT_EQ(stats_->getTickerCount(BLOOM_FILTER_FULL_POSITIVE),
            sum.filter_passes);
  EXPECT_EQ(stats_->getTickerCount(BLOOM_FILTER_FULL_TRUE_POSITIVE),
            sum.filter_hits);
  EXPECT_EQ(stats_->getTickerCount(SORTED_RUN_SEEK), sum.seeks);
  EXPECT_GT(sum.probes, 0u);
  EXPECT_GT(sum.seeks, 0u);
}

TEST_F(RLControllerHostImplTest, JobRecordsReachTheCallbackUntilRemoved) {
  OpenWithHost(BaseOptions());
  std::vector<RLJobRecord> records;
  std::mutex mu;
  host_->SetJobCallback([&](const RLJobRecord& record) {
    std::lock_guard<std::mutex> lock(mu);
    records.push_back(record);
  });
  // Read inside the merge: the picker's score recompute has published its
  // inputs as being compacted.
  std::shared_ptr<const RLTreeSnapshot> inside_job;
  SyncPoint::GetInstance()->SetCallBack(
      "CompactionJob::Run():Start",
      [&](void* /*arg*/) { inside_job = host_->Snapshot(); });
  SyncPoint::GetInstance()->EnableProcessing();

  BuildTree();  // three flushes and three trivial moves
  const uint64_t l0_file = LevelBytes()[0];
  auto before = LevelBytes();
  ASSERT_OK(dbfull()->TEST_CompactRange(1, nullptr, nullptr, nullptr,
                                        /*disallow_trivial_move=*/true));
  const uint64_t output = LevelBytes()[2];
  SyncPoint::GetInstance()->DisableProcessing();
  SyncPoint::GetInstance()->ClearAllCallBacks();
  ASSERT_NE(nullptr, inside_job);
  EXPECT_EQ(1, inside_job->running_start_level);
  EXPECT_EQ(before[1], inside_job->levels[1].bytes_compacting);
  EXPECT_EQ(before[2], inside_job->levels[2].bytes_compacting);
  EXPECT_EQ(1, inside_job->levels[1].num_files_compacting);
  EXPECT_EQ(1, inside_job->levels[2].num_files_compacting);
  EXPECT_EQ(0u, inside_job->levels[0].bytes_compacting);
  const auto after_job = host_->Snapshot();
  EXPECT_EQ(-1, after_job->running_start_level);
  EXPECT_EQ(0u, after_job->levels[2].bytes_compacting);

  // D-23 §3(a): a flush sends a begin record too.
  std::vector<RLJobRecord> flush_begins, flushes, begins, ends;
  {
    std::lock_guard<std::mutex> lock(mu);
    for (const auto& r : records) {
      (r.kind == RLJobRecord::Kind::kFlushBegin        ? flush_begins
       : r.kind == RLJobRecord::Kind::kFlushEnd        ? flushes
       : r.kind == RLJobRecord::Kind::kCompactionBegin ? begins
                                                       : ends)
          .push_back(r);
    }
  }
  ASSERT_EQ(3u, flush_begins.size());
  ASSERT_EQ(3u, flushes.size());
  for (int i = 0; i < 3; ++i) {
    EXPECT_EQ(flush_begins[i].job_id, flushes[i].job_id);
    EXPECT_LE(flush_begins[i].op, flushes[i].op);
    EXPECT_LE(flush_begins[i].steps.puts, flushes[i].steps.puts);
  }
  EXPECT_EQ(l0_file, flushes.back().x);  // the flushed file's bytes
  for (const auto& r : flushes) {
    EXPECT_EQ(-1, r.start_level);
    EXPECT_EQ(0, r.output_level);
    EXPECT_GT(r.x, 0u);
    EXPECT_TRUE(r.ok);
  }
  ASSERT_EQ(4u, begins.size());
  ASSERT_EQ(4u, ends.size());
  for (int i = 0; i < 3; ++i) {
    EXPECT_TRUE(begins[i].trivial);
    EXPECT_TRUE(ends[i].trivial);
    EXPECT_EQ(begins[i].job_id, ends[i].job_id);
  }
  const RLJobRecord& merge = ends[3];
  EXPECT_EQ(begins[3].job_id, merge.job_id);
  EXPECT_FALSE(merge.trivial);
  EXPECT_EQ(1, merge.start_level);
  EXPECT_EQ(2, merge.output_level);
  EXPECT_EQ(before[1], merge.s);
  EXPECT_EQ(before[2], merge.o);
  EXPECT_EQ(output, merge.x);
  EXPECT_TRUE(merge.ok);
  EXPECT_EQ(0u, merge.due_since_micros);  // manual
  EXPECT_LE(begins[3].op, merge.op);
  EXPECT_LE(begins[3].t_micros, merge.t_micros);
  EXPECT_EQ(RLOperationCount(*stats_), merge.op);
  // The step counters, read at the same event as op.
  EXPECT_EQ(merge.op,
            merge.steps.puts + merge.steps.gets + merge.steps.scans);
  EXPECT_EQ(stats_->getTickerCount(NUMBER_KEYS_WRITTEN), merge.steps.puts);

  host_->SetJobCallback(nullptr);
  ASSERT_OK(Put(Key(500), "v"));
  ASSERT_OK(Flush());
  std::lock_guard<std::mutex> lock(mu);
  EXPECT_EQ(14u, records.size());
}

// D-23 §3(a): StepCounts() is the fg tickers, read now; the per-level
// counters carry the hidden steps.
TEST_F(RLControllerHostImplTest, StepCountsAreTheForegroundTickers) {
  OpenWithHost(BaseOptions());
  BuildTree();
  ASSERT_NE("NOT_FOUND", Get(Key(0)));
  {
    std::unique_ptr<Iterator> it(db_->NewIterator(ReadOptions()));
    int n = 0;
    for (it->SeekToFirst(); it->Valid() && n < 10; it->Next()) {
      ++n;
    }
  }
  const RLStepCounts steps = host_->StepCounts();
  EXPECT_EQ(stats_->getTickerCount(POINT_SST_PROBE), steps.probes);
  EXPECT_EQ(stats_->getTickerCount(BLOOM_FILTER_FULL_POSITIVE),
            steps.block_probes);
  EXPECT_EQ(stats_->getTickerCount(SORTED_RUN_SEEK), steps.run_seeks);
  EXPECT_EQ(stats_->getTickerCount(READ_TABLE_REOPEN), steps.reopens);
  EXPECT_EQ(stats_->getTickerCount(NUMBER_DB_NEXT_FOUND), steps.nexts_found);
  EXPECT_EQ(stats_->getTickerCount(NUMBER_ITER_SKIP), steps.iter_skips);
  EXPECT_EQ(stats_->getTickerCount(NUMBER_KEYS_READ), steps.gets);
  EXPECT_EQ(stats_->getTickerCount(NUMBER_DB_SEEK), steps.scans);
  EXPECT_EQ(stats_->getTickerCount(NUMBER_KEYS_WRITTEN), steps.puts);
  EXPECT_GT(steps.puts, 0u);
  EXPECT_GT(steps.nexts_found, 0u);
  std::vector<RLLevelReadCounts> counts;
  host_->ReadCounters(&counts);
  uint64_t hidden = 0;
  for (const auto& level : counts) {
    hidden += level.hidden_steps;
  }
  EXPECT_LE(hidden, steps.iter_skips);
}

TEST_F(RLControllerHostImplTest, ApplyIsOneSetOptionsSeenInTheNextSnapshot) {
  OpenWithHost(BaseOptions());
  BuildTree();
  const uint64_t generation = host_->Snapshot()->generation;
  // 4/3 needs all 17 digits: six (std::to_string) would not read back as it.
  const double m1 = 4.0 / 3;
  std::string error;
  ASSERT_TRUE(host_->Apply({1.0, m1, 1.5, 2.0}, 3, &error)) << error;
  const Options in_effect = db_->GetOptions();
  EXPECT_EQ(std::vector<double>({1.0, m1, 1.5, 2.0}),
            in_effect.level_target_multipliers);
  EXPECT_EQ(3, in_effect.level0_file_num_compaction_trigger);

  const auto snapshot = host_->Snapshot();
  EXPECT_GT(snapshot->generation, generation);
  EXPECT_EQ(in_effect.level_target_multipliers,
            snapshot->level_target_multipliers);
  EXPECT_EQ(3, snapshot->l0_trigger);
  const uint64_t base = Options().max_bytes_for_level_base;
  EXPECT_EQ(static_cast<uint64_t>(static_cast<long double>(base) * m1),
            snapshot->levels[1].target_bytes);
  EXPECT_EQ(1.0 / 3, snapshot->levels[0].score);

  // Refused, with the options in effect unchanged: a wrong length, and a
  // vector the fork's validation rejects (entry 0 must be 1).
  EXPECT_FALSE(host_->Apply({1.0, 1.0}, 4, &error));
  EXPECT_NE(std::string::npos, error.find("2 multipliers for 4 levels"));
  error.clear();
  EXPECT_FALSE(host_->Apply({0.9, 1.0, 1.0, 1.0}, 4, &error));
  EXPECT_FALSE(error.empty());
  EXPECT_EQ(in_effect.level_target_multipliers,
            db_->GetOptions().level_target_multipliers);
  EXPECT_FALSE(host_->Draining());
}

TEST_F(RLControllerHostImplTest, TheDrainRestoresNativeAndRefusesApply) {
  OpenWithHost(BaseOptions());
  std::string error;
  ASSERT_TRUE(host_->Apply({1.0, 1.5, 1.0, 1.0}, 6, &error)) << error;
  ASSERT_OK(host_->BeginDrain());
  EXPECT_TRUE(host_->Draining());
  const Options in_effect = db_->GetOptions();
  EXPECT_EQ(std::vector<double>(4, 1.0), in_effect.level_target_multipliers);
  EXPECT_EQ(Options().level0_file_num_compaction_trigger,
            in_effect.level0_file_num_compaction_trigger);
  EXPECT_EQ(std::vector<double>(4, 1.0),
            host_->Snapshot()->level_target_multipliers);
  EXPECT_FALSE(host_->Apply({1.0, 1.5, 1.0, 1.0}, 6, &error));
  EXPECT_NE(std::string::npos, error.find("drain"));
  EXPECT_EQ(std::vector<double>(4, 1.0),
            db_->GetOptions().level_target_multipliers);
}

TEST_F(RLControllerHostImplTest, ANativeDrainMakesNoSetOptionsCall) {
  OpenWithHost(BaseOptions());
  // Every SetOptions writes a new OPTIONS file (A-Impl-5).
  const uint64_t options_file =
      dbfull()->GetVersionSet()->options_file_number();
  std::string error;
  ASSERT_TRUE(host_->Apply({1.0, 1.0, 1.0, 1.0}, 4, &error)) << error;
  const uint64_t after_apply = dbfull()->GetVersionSet()->options_file_number();
  EXPECT_GT(after_apply, options_file);
  ASSERT_OK(host_->BeginDrain());
  EXPECT_FALSE(host_->Apply({1.0, 1.5, 1.0, 1.0}, 6, &error));
  EXPECT_EQ(after_apply, dbfull()->GetVersionSet()->options_file_number());
}

// 2026-11-04: the engine settings the propagation law reads, as the DB
// sanitized them; the job slots are DBImpl::GetBGJobLimits'.
TEST_F(RLControllerHostImplTest, OptionsCarryTheLawsEngineSettings) {
  Options options = BaseOptions();
  options.soft_pending_compaction_bytes_limit = 64ull << 30;
  options.hard_pending_compaction_bytes_limit = 128ull << 30;
  options.delayed_write_rate = 8 << 20;
  options.max_write_buffer_number = 3;
  options.min_write_buffer_number_to_merge = 2;
  options.target_file_size_base = 4 << 20;
  options.target_file_size_multiplier = 2;
  options.max_compaction_bytes = 50 << 20;
  options.compaction_pri = kMinOverlappingRatio;
  options.max_background_jobs = 2;
  OpenWithHost(options);
  const RLHostOptions o = host_->Options();
  EXPECT_EQ(64ull << 30, o.soft_pending_bytes_limit);
  EXPECT_EQ(128ull << 30, o.hard_pending_bytes_limit);
  EXPECT_EQ(8u << 20, o.delayed_write_rate);
  EXPECT_EQ(3, o.max_write_buffer_number);
  EXPECT_EQ(2, o.min_write_buffer_number_to_merge);
  EXPECT_EQ(4u << 20, o.target_file_size_base);
  EXPECT_EQ(2, o.target_file_size_multiplier);
  EXPECT_EQ(50u << 20, o.max_compaction_bytes);
  EXPECT_EQ(static_cast<int>(kMinOverlappingRatio), o.compaction_pri);
  EXPECT_FALSE(o.dynamic_level_bytes);
  // Two jobs: one flush and one compaction, sped up or not (the runs').
  EXPECT_EQ(1, o.max_flushes);
  EXPECT_EQ(1, o.max_compactions);
  EXPECT_EQ(1, o.max_compactions_speedup);

  // 0 = unset: the sanitized value, the write controller's cap.
  Options unset = BaseOptions();
  unset.delayed_write_rate = 0;
  unset.max_background_jobs = 8;
  host_.reset();
  OpenWithHost(unset);
  const RLHostOptions u = host_->Options();
  EXPECT_EQ(dbfull()->GetDBOptions().delayed_write_rate, u.delayed_write_rate);
  EXPECT_EQ(16u << 20, u.delayed_write_rate);
  EXPECT_EQ(2, u.max_flushes);
  EXPECT_EQ(1, u.max_compactions);
  EXPECT_EQ(6, u.max_compactions_speedup);
}

// 2026-11-04: each level's zero-overlap bytes in the snapshot are the
// property's and the h records' "zo".
TEST_F(RLControllerHostImplTest, SnapshotCarriesZeroOverlapBytes) {
  OpenWithHostAndLog(BaseOptions());
  WriteKeys(0, 100);
  ASSERT_OK(Flush());
  MoveFilesToLevel(2);
  WriteKeys(300, 400);  // meets nothing in L2
  ASSERT_OK(Flush());
  MoveFilesToLevel(1);
  WriteKeys(50, 80);
  ASSERT_OK(Flush());
  ASSERT_EQ("1,1,1", FilesPerLevel());
  const auto snapshot = host_->Snapshot();
  const auto property = ZeroOverlapProperty();
  ASSERT_EQ(4u, property.size());
  for (int level = 0; level < 4; ++level) {
    SCOPED_TRACE(level);
    EXPECT_EQ(property[level], snapshot->levels[level].zero_overlap_bytes);
  }
  EXPECT_EQ(LevelBytes()[1], snapshot->levels[1].zero_overlap_bytes);
  EXPECT_EQ(0u, snapshot->levels[0].zero_overlap_bytes);
  EXPECT_EQ(0u, snapshot->levels[3].zero_overlap_bytes);
  std::string zo;
  for (size_t i = 0; i < property.size(); ++i) {
    zo += (i == 0 ? "" : ",") + std::to_string(property[i]);
  }
  EXPECT_NE(std::string::npos, Records("h").back().find("\"zo\":[" + zo + "]"));
}

// 2026-11-04: while L0 holds the slowdown trigger's files and no compaction
// can run, the snapshot, the h record and the property agree: writes are
// delayed, at a rate no higher than the cap, and compaction is sped up.
TEST_F(RLControllerHostImplTest, SnapshotShowsTheWriteDelay) {
  Options options = BaseOptions();
  options.disable_auto_compactions = false;
  options.level0_file_num_compaction_trigger = 2;
  options.level0_slowdown_writes_trigger = 2;
  options.level0_stop_writes_trigger = 20;
  options.delayed_write_rate = 4 << 20;
  env_->SetBackgroundThreads(1, Env::LOW);
  OpenWithHostAndLog(options);
  const auto before = host_->Snapshot();
  EXPECT_FALSE(before->write_delayed);
  EXPECT_FALSE(before->compaction_speedup);
  EXPECT_EQ(4u << 20, before->delayed_write_rate);  // the cap, no delay yet

  test::SleepingBackgroundTask blocker;
  env_->Schedule(&test::SleepingBackgroundTask::DoSleepTask, &blocker,
                 Env::Priority::LOW);
  blocker.WaitUntilSleeping();
  for (int round = 0; round < 2; ++round) {
    WriteKeys(round * 50, round * 50 + 60);
    ASSERT_OK(Flush());
  }
  const auto during = host_->Snapshot();
  uint64_t actual = 0;
  ASSERT_TRUE(
      db_->GetIntProperty(DB::Properties::kActualDelayedWriteRate, &actual));
  EXPECT_TRUE(during->write_delayed);
  EXPECT_FALSE(during->write_stopped);
  EXPECT_TRUE(during->compaction_speedup);
  EXPECT_GT(actual, 0u);
  EXPECT_EQ(actual, during->delayed_write_rate);
  EXPECT_LE(during->delayed_write_rate, host_->Options().delayed_write_rate);
  const std::string h = Records("h").back();
  SCOPED_TRACE(h);
  EXPECT_EQ(1u, Field(h, "wd"));
  EXPECT_EQ(0u, Field(h, "ws"));
  EXPECT_EQ(1u, Field(h, "sp"));
  EXPECT_EQ(actual, Field(h, "dr"));

  blocker.WakeUp();
  blocker.WaitUntilDone();
  ASSERT_OK(dbfull()->TEST_WaitForCompact());
  const auto after = host_->Snapshot();
  EXPECT_FALSE(after->write_delayed);
  ASSERT_TRUE(
      db_->GetIntProperty(DB::Properties::kActualDelayedWriteRate, &actual));
  EXPECT_EQ(0u, actual);
  // The state carried past the delay: RocksDB raises it by 1.4 on recovery,
  // never above the cap.
  EXPECT_GE(after->delayed_write_rate, during->delayed_write_rate);
  EXPECT_LE(after->delayed_write_rate, host_->Options().delayed_write_rate);
  EXPECT_EQ(0u, Field(Records("h").back(), "wd"));
}

// 2026-11-04: job records count files; the host log's records agree.
TEST_F(RLControllerHostImplTest, JobRecordsCountFilesAsTheHostLog) {
  OpenWithHostAndLog(BaseOptions());
  std::vector<RLJobRecord> records;
  std::mutex mu;
  host_->SetJobCallback([&](const RLJobRecord& record) {
    std::lock_guard<std::mutex> lock(mu);
    records.push_back(record);
  });
  WriteKeys(0, 200);
  ASSERT_OK(Flush());
  MoveFilesToLevel(1);
  for (int round = 0; round < 3; ++round) {
    WriteKeys(round * 50, round * 50 + 80);
    ASSERT_OK(Flush());
  }
  ASSERT_OK(dbfull()->TEST_CompactRange(0, nullptr, nullptr, nullptr,
                                        /*disallow_trivial_move=*/true));
  host_->SetJobCallback(nullptr);
  std::lock_guard<std::mutex> lock(mu);
  int flushes = 0;
  for (const auto& r : records) {
    if (r.kind == RLJobRecord::Kind::kFlushEnd) {
      EXPECT_EQ(1, r.x_files);
      ++flushes;
    } else if (r.kind == RLJobRecord::Kind::kFlushBegin) {
      EXPECT_EQ(0, r.x_files);
    }
  }
  EXPECT_EQ(4, flushes);
  const RLJobRecord& end = records.back();
  ASSERT_EQ(RLJobRecord::Kind::kCompactionEnd, end.kind);
  EXPECT_EQ(0, end.start_level);
  EXPECT_EQ(3, end.s_files);
  EXPECT_EQ(1, end.o_files);
  EXPECT_EQ(NumTableFilesAtLevel(1), end.x_files);
  const std::string line = JobRecord("job_end", end.job_id);
  EXPECT_EQ(static_cast<uint64_t>(end.s_files), Field(line, "sn"));
  EXPECT_EQ(static_cast<uint64_t>(end.o_files), Field(line, "on"));
  EXPECT_EQ(static_cast<uint64_t>(end.x_files), Field(line, "xn"));
  for (const auto& r : records) {
    if (r.kind == RLJobRecord::Kind::kCompactionBegin &&
        r.job_id == end.job_id) {
      EXPECT_EQ(3, r.s_files);
      EXPECT_EQ(1, r.o_files);
      EXPECT_EQ(0, r.x_files);
    }
  }
}

// 2026-11-04: Files() is the current version (GetLiveFilesMetaData's files),
// with each file's next-level run equal to a brute-force scan, and the files
// with an empty run summing to the zero-overlap bytes.
TEST_F(RLControllerHostImplTest, FilesListTheVersionWithNextLevelRuns) {
  Options options = BaseOptions();
  options.target_file_size_base = 16 << 10;  // several files per level
  OpenWithHost(options);
  WriteKeys(0, 2000);
  ASSERT_OK(Flush());
  ASSERT_OK(dbfull()->TEST_CompactRange(0, nullptr, nullptr, nullptr,
                                        /*disallow_trivial_move=*/true));
  MoveFilesToLevel(2);
  WriteKeys(500, 800);
  WriteKeys(1500, 1560);
  WriteKeys(3000, 3100);  // past every L2 key
  ASSERT_OK(Flush());
  ASSERT_OK(dbfull()->TEST_CompactRange(0, nullptr, nullptr, nullptr,
                                        /*disallow_trivial_move=*/true));
  WriteKeys(100, 140);
  ASSERT_OK(Flush());
  ASSERT_GT(NumTableFilesAtLevel(2), 3);
  ASSERT_GT(NumTableFilesAtLevel(1), 1);
  ASSERT_EQ(1, NumTableFilesAtLevel(0));

  std::vector<std::vector<RLFileMeta>> files;
  host_->Files(&files);
  ASSERT_EQ(4u, files.size());
  std::vector<LiveFileMetaData> live;
  db_->GetLiveFilesMetaData(&live);
  std::map<uint64_t, LiveFileMetaData> by_number;
  for (const auto& f : live) {
    by_number[f.file_number] = f;
  }
  size_t listed = 0;
  for (int level = 0; level < 4; ++level) {
    SCOPED_TRACE(level);
    ASSERT_EQ(static_cast<size_t>(NumTableFilesAtLevel(level)),
              files[level].size());
    for (const RLFileMeta& f : files[level]) {
      ASSERT_EQ(1u, by_number.count(f.number));
      const LiveFileMetaData& m = by_number[f.number];
      EXPECT_EQ(level, m.level);
      EXPECT_EQ(m.size, f.bytes);
      EXPECT_EQ(m.smallestkey, f.smallest);
      EXPECT_EQ(m.largestkey, f.largest);
      EXPECT_FALSE(f.being_compacted);
      ++listed;
    }
  }
  EXPECT_EQ(live.size(), listed);

  const auto zero = ZeroOverlapProperty();
  int empty_runs = 0;
  int long_runs = 0;
  for (int level = 0; level < 4; ++level) {
    SCOPED_TRACE(level);
    uint64_t no_overlap = 0;
    for (const RLFileMeta& f : files[level]) {
      int begin = -1;
      int end = -1;
      uint64_t bytes = 0;
      if (level + 1 < 4) {
        const auto& next = files[level + 1];
        for (int k = 0; k < static_cast<int>(next.size()); ++k) {
          const bool meets =
              !(next[k].largest < f.smallest || next[k].smallest > f.largest);
          if (meets) {
            EXPECT_TRUE(end == -1 || end == k) << "not one run";
            begin = begin == -1 ? k : begin;
            end = k + 1;
            bytes += next[k].bytes;
          }
        }
      }
      if (begin == -1) {
        EXPECT_EQ(f.next_begin, f.next_end);
        EXPECT_EQ(0u, f.next_overlap_bytes);
        no_overlap += f.bytes;
        ++empty_runs;
      } else {
        EXPECT_EQ(begin, f.next_begin);
        EXPECT_EQ(end, f.next_end);
        EXPECT_EQ(bytes, f.next_overlap_bytes);
        long_runs += end - begin > 1 ? 1 : 0;
      }
    }
    if (level >= 1 && level + 1 < 4) {
      EXPECT_EQ(zero[level], no_overlap);
    }
  }
  EXPECT_GT(empty_runs, 0);
  EXPECT_GT(long_runs, 0);
}

// 2026-11-04: inside a merge, Files() marks its inputs as being compacted.
TEST_F(RLControllerHostImplTest, FilesMarkAMergesInputs) {
  OpenWithHost(BaseOptions());
  BuildTree();
  std::vector<std::vector<RLFileMeta>> inside;
  SyncPoint::GetInstance()->SetCallBack(
      "CompactionJob::Run():Start",
      [&](void* /*arg*/) { host_->Files(&inside); });
  SyncPoint::GetInstance()->EnableProcessing();
  ASSERT_OK(dbfull()->TEST_CompactRange(1, nullptr, nullptr, nullptr,
                                        /*disallow_trivial_move=*/true));
  SyncPoint::GetInstance()->DisableProcessing();
  SyncPoint::GetInstance()->ClearAllCallBacks();
  ASSERT_EQ(4u, inside.size());
  ASSERT_EQ(1u, inside[1].size());
  ASSERT_EQ(1u, inside[2].size());
  EXPECT_TRUE(inside[1][0].being_compacted);
  EXPECT_TRUE(inside[2][0].being_compacted);
  ASSERT_EQ(1u, inside[0].size());
  EXPECT_FALSE(inside[0][0].being_compacted);
  std::vector<std::vector<RLFileMeta>> after;
  host_->Files(&after);
  EXPECT_TRUE(after[1].empty());
}

TEST_F(RLControllerHostImplTest, APluginLoadsRunsHoldOnlyAndUnloads) {
  // Fails rather than skips, so tier 2 cannot pass without loading a plugin.
  const char* plugin = std::getenv("RL_TEST_PLUGIN");
  ASSERT_TRUE(plugin != nullptr && *plugin != '\0')
      << "RL_TEST_PLUGIN is not set (01b_build_test_trees.sh sets it to the "
         "Debug librl_controller.so)";
  std::unique_ptr<RLControllerPlugin> loaded;
  EXPECT_TRUE(RLControllerPlugin::Load(dbname_ + "/no_such_plugin.so", "",
                                       nullptr, &loaded)
                  .IsIOError());
  // A library without the entry points.
  EXPECT_TRUE(RLControllerPlugin::Load("libc.so.6", "", nullptr, &loaded)
                  .IsInvalidArgument());
  EXPECT_EQ(nullptr, loaded);

  OpenWithHost(BaseOptions());
  const std::string config = dbname_ + ".plugin.json";
  const std::string decisions = dbname_ + ".decisions.jsonl";
  const std::string transitions = dbname_ + ".transitions.jsonl";
  {
    std::ofstream out(config);
    out << "{\"mode\":\"hold-only\",\"cost_model\":1,"
           "\"m_min\":0.5,\"m_max\":2,\"k0_min\":2,"
           "\"k0_cap\":8,\"epsilon\":0.1,\"phi_min\":0.55,\"alpha\":1.5,"
           "\"kappa_d\":0.25,\"kappa_a\":1,\"k\":10,\"b_max\":1,"
           "\"beta_w\":1,\"beta_r\":10,\"beta_s\":1,\"c_w\":1e-9,"
           "\"c_f\":1e-9,\"c_blk\":1e-6,\"c_sk\":1e-6,\"c_open\":1e-5,"
           "\"c_s\":1e-17,"
           "\"q_bar\":1000,\"setoptions_min_interval_ms\":100,"
           "\"decision_log\":\""
        << decisions << "\",\"transition_log\":\"" << transitions << "\"}";
  }
  // Every SetOptions writes a new OPTIONS file (A-Impl-5).
  const uint64_t options_file =
      dbfull()->GetVersionSet()->options_file_number();
  ASSERT_OK(RLControllerPlugin::Load(plugin, config, host_.get(), &loaded));
  ASSERT_TRUE(loaded->created());
  BuildTree();
  for (int i = 0; i < 200; ++i) {
    Get(Key(i));
  }
  ASSERT_OK(host_->BeginDrain());
  loaded.reset();  // destroys the controller, then unloads the library

  std::ifstream in(decisions);
  std::vector<std::string> lines;
  for (std::string line; std::getline(in, line);) {
    lines.push_back(line);
  }
  ASSERT_GE(lines.size(), 2u);
  EXPECT_EQ(0u, lines.front().rfind("{\"type\":\"start\"", 0));
  EXPECT_EQ(0u, lines.back().rfind("{\"type\":\"stop\"", 0));
  for (const auto& line : lines) {
    EXPECT_EQ(std::string::npos, line.find("\"type\":\"apply\"")) << line;
    EXPECT_EQ(std::string::npos, line.find("\"type\":\"fallback\"")) << line;
  }
  // Hold-only and a native drain changed nothing: the option is still the
  // empty vector the DB opened with, and no OPTIONS file was written.
  EXPECT_TRUE(db_->GetOptions().level_target_multipliers.empty());
  EXPECT_EQ(options_file, dbfull()->GetVersionSet()->options_file_number());

  // A config the plugin refuses (epsilon must be below 1) still makes a
  // controller, which falls back (A-Impl-8) and says so in its log.
  {
    std::ifstream good(config);
    std::stringstream text;
    text << good.rdbuf();
    std::string bad = text.str();
    bad.replace(bad.find("\"epsilon\":0.1"), 13, "\"epsilon\":2.0");
    std::ofstream(config) << bad;
  }
  ASSERT_OK(RLControllerPlugin::Load(plugin, config, host_.get(), &loaded));
  ASSERT_TRUE(loaded->created());
  loaded.reset();
  std::ifstream fallback_log(decisions);
  bool fell_back = false;
  for (std::string line; std::getline(fallback_log, line);) {
    fell_back = fell_back || line.rfind("{\"type\":\"fallback\"", 0) == 0;
  }
  EXPECT_TRUE(fell_back);
  std::remove(config.c_str());
  std::remove(decisions.c_str());
  std::remove(transitions.c_str());
}

}  // namespace ROCKSDB_NAMESPACE

int main(int argc, char** argv) {
  ROCKSDB_NAMESPACE::port::InstallStackTraceHandler();
  ::testing::InitGoogleTest(&argc, argv);
  return RUN_ALL_TESTS();
}
