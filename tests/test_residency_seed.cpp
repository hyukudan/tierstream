#include "tierstream/residency_seed.hpp"
#include "check.hpp"

int main() {
  using namespace tierstream;
  const std::string hash(64, 'c');
  ResidencySeed seed{hash, {2, 5, 1}, {7, 1}, {3, 0, 7}};
  std::stringstream stream;
  write_residency_seed(stream, seed);
  auto copy = read_residency_seed(stream, hash, seed.units);
  CHECK(copy.hot == seed.hot && copy.pinned == seed.pinned);
  CHECK(copy.order() == std::vector<uint32_t>({3, 0, 7, 1, 2, 4, 5, 6}));
  CHECK(copy.counts.empty());
  seed.counts = {2, UINT64_MAX, 2};
  std::stringstream weighted;
  write_residency_seed(weighted, seed);
  copy = read_residency_seed(weighted, hash, seed.units);
  CHECK(copy.counts == seed.counts && copy.pinned == seed.pinned);
  CHECK(copy.order() == std::vector<uint32_t>({0, 3, 7, 1, 2, 4, 5, 6}));
  const auto legacy = "ds41-residency-v1 sha256=" + hash + " layers=2 experts=3 n=3\n";
  std::istringstream old(legacy + "5 3 2\n");
  auto v1 = read_residency_seed(old, hash, {3, 3});
  CHECK(v1.pinned.empty() && v1.hot == std::vector<uint32_t>({5, 3, 2}));
  const auto header = "tierstream-residency-v2 sha256=" + hash + " layers=2 experts=3 n=1\n";
  std::istringstream simple(header + "1:2");
  CHECK(read_residency_seed(simple, hash, {3, 3}).hot.front() == 5);
  for (auto bad : {stream.str(), legacy + "5 3", legacy + "1 1 1", header + "0:3", header + "0:1:-2", header + "0:1:18446744073709551616",
                   header + "2:0", header + "0:2 0:1", header + "-1:2",
                   "tierstream-residency-v2 sha256=" + std::string(64, 'a') + " layers=2 experts=3 n=1\n0:0"}) {
    std::istringstream input(bad);
    try {
      read_residency_seed(input, hash, {3, 3});
      CHECK(false);
    } catch (const std::invalid_argument&) {}
  }
  return sstest::failures();
}
