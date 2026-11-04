//  Copyright (c) Meta Platforms, Inc. and affiliates.
//  This source code is licensed under both the GPLv2 (found in the
//  COPYING file in the root directory) and Apache 2.0 License
//  (found in the LICENSE.Apache file in the root directory).
//
// Research fork: the rocksdb.rl-zero-overlap-bytes property (2026-11-04). Per
// level, the bytes of the level's files whose user-key range overlaps no file
// of the next level; the host log writes it into every "h" record ("zo").

#include <cstdlib>
#include <ctime>
#include <string>
#include <vector>

#include "db/db_test_util.h"
#include "port/stack_trace.h"
#include "rocksdb/metadata.h"
#include "util/random.h"

namespace ROCKSDB_NAMESPACE {

class RLZeroOverlapTest : public DBTestBase {
 public:
  RLZeroOverlapTest()
      : DBTestBase("rl_zero_overlap_test", /*env_do_fsync=*/false) {}

  static constexpr int kLevels = 4;

  Options BaseOptions() {
    Options options = CurrentOptions();
    options.create_if_missing = true;
    options.num_levels = kLevels;
    options.compaction_style = kCompactionStyleLevel;
    options.level_compaction_dynamic_level_bytes = false;
    options.disable_auto_compactions = true;
    options.compression = kNoCompression;
    return options;
  }

  // One file with keys lo..hi, moved down to `level` (levels above it are
  // compacted into it on the way, as DBTestBase::MoveFilesToLevel does).
  void PutFile(int lo, int hi, int level) {
    for (int k = lo; k <= hi; ++k) {
      ASSERT_OK(Put(Key(k), "v" + std::to_string(k)));
    }
    ASSERT_OK(Flush());
    MoveFilesToLevel(level);
  }

  std::vector<uint64_t> Property() {
    std::string s;
    EXPECT_TRUE(db_->GetProperty(DB::Properties::kRLZeroOverlapBytes, &s));
    std::vector<uint64_t> out;
    size_t pos = 0;
    while (pos <= s.size()) {
      size_t comma = s.find(',', pos);
      if (comma == std::string::npos) {
        comma = s.size();
      }
      out.push_back(std::stoull(s.substr(pos, comma - pos)));
      pos = comma + 1;
    }
    return out;
  }

  // The same quantity from the public metadata, by comparing every pair.
  std::vector<uint64_t> BruteForce() {
    ColumnFamilyMetaData meta;
    db_->GetColumnFamilyMetaData(&meta);
    const Comparator* ucmp = BytewiseComparator();
    std::vector<uint64_t> out(meta.levels.size(), 0);
    for (size_t i = 1; i + 1 < meta.levels.size(); ++i) {
      for (const auto& f : meta.levels[i].files) {
        bool overlaps = false;
        for (const auto& g : meta.levels[i + 1].files) {
          if (ucmp->Compare(g.largestkey, f.smallestkey) >= 0 &&
              ucmp->Compare(g.smallestkey, f.largestkey) <= 0) {
            overlaps = true;
            break;
          }
        }
        if (!overlaps) {
          out[i] += f.size;
        }
      }
    }
    return out;
  }

  // Size of the file at `level` whose smallest key is Key(lo).
  uint64_t FileSize(int level, int lo) {
    ColumnFamilyMetaData meta;
    db_->GetColumnFamilyMetaData(&meta);
    for (const auto& f : meta.levels[level].files) {
      if (f.smallestkey == Key(lo)) {
        return f.size;
      }
    }
    ADD_FAILURE() << "no file at L" << level << " starting at " << Key(lo);
    return 0;
  }
};

TEST_F(RLZeroOverlapTest, EmptyDbIsAllZeros) {
  DestroyAndReopen(BaseOptions());
  const std::vector<uint64_t> p = Property();
  ASSERT_EQ(static_cast<size_t>(kLevels), p.size());
  for (uint64_t v : p) {
    ASSERT_EQ(0u, v);
  }
}

TEST_F(RLZeroOverlapTest, CountsOnlyFilesWithNothingBelow) {
  DestroyAndReopen(BaseOptions());
  PutFile(100, 199, 3);  // L3
  PutFile(150, 160, 2);  // L2, over L3's file
  PutFile(300, 399, 2);  // L2, nothing below
  PutFile(155, 158, 1);  // L1, over L2's first file
  PutFile(500, 599, 1);  // L1, nothing below
  ASSERT_EQ("0,2,2,1", FilesPerLevel());
  const std::vector<uint64_t> p = Property();
  ASSERT_EQ(0u, p[0]);  // L0 is never counted
  ASSERT_EQ(FileSize(1, 500), p[1]);
  ASSERT_EQ(FileSize(2, 300), p[2]);
  ASSERT_EQ(0u, p[3]);  // the last level has no level below
  ASSERT_EQ(BruteForce(), p);
}

TEST_F(RLZeroOverlapTest, SharedBoundaryKeyCountsAsOverlap) {
  DestroyAndReopen(BaseOptions());
  PutFile(200, 299, 2);  // L2
  PutFile(100, 200, 1);  // L1, its largest key is L2's smallest: overlaps
  PutFile(300, 310, 1);  // L1, starts right after L2's largest: no overlap
  ASSERT_EQ("0,2,1", FilesPerLevel());
  const std::vector<uint64_t> p = Property();
  ASSERT_EQ(FileSize(1, 300), p[1]);
  ASSERT_EQ(FileSize(2, 200), p[2]);  // L3 is empty
  ASSERT_EQ(BruteForce(), p);
}

TEST_F(RLZeroOverlapTest, RandomLayoutsMatchBruteForceAndSurviveReopen) {
  const uint32_t seed = static_cast<uint32_t>(time(nullptr));
  SCOPED_TRACE("seed=" + std::to_string(seed));
  Random rnd(seed);
  Options options = BaseOptions();
  DestroyAndReopen(options);
  for (int i = 0; i < 40; ++i) {
    const int lo = static_cast<int>(rnd.Uniform(2000));
    const int hi = lo + 1 + static_cast<int>(rnd.Uniform(60));
    const int level = 1 + static_cast<int>(rnd.Uniform(kLevels - 1));
    PutFile(lo, hi, level);
    ASSERT_EQ(BruteForce(), Property()) << "after file " << i;
  }
  ASSERT_OK(db_->CompactRange(CompactRangeOptions(), nullptr, nullptr));
  ASSERT_EQ(BruteForce(), Property());
  Reopen(options);  // recovery builds the version again
  ASSERT_EQ(BruteForce(), Property());
}

}  // namespace ROCKSDB_NAMESPACE

int main(int argc, char** argv) {
  ROCKSDB_NAMESPACE::port::InstallStackTraceHandler();
  ::testing::InitGoogleTest(&argc, argv);
  return RUN_ALL_TESTS();
}
