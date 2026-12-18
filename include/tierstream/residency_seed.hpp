#pragma once
#include <algorithm>
#include <charconv>
#include <cstdint>
#include <istream>
#include <ostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <vector>

namespace tierstream {
// IDs are flattened in descriptor order. Pinned IDs name permanent device
// residents and may also occur in the ranking. A partial ranking is valid.
struct ResidencySeed {
  std::string sha256;
  std::vector<uint32_t> units;
  std::vector<uint32_t> pinned, hot;
  // Optional parallel usage counts. Stable ties preserve the supplied ranking.
  std::vector<uint64_t> counts{};

  std::vector<uint32_t> order() const {
    auto result = hot;
    if (!counts.empty()) {
      if (counts.size() != hot.size()) throw std::invalid_argument("residency count mismatch");
      std::vector<size_t> indices(hot.size());
      for (size_t i = 0; i < indices.size(); ++i) indices[i] = i;
      std::stable_sort(indices.begin(), indices.end(), [&](size_t a, size_t b) { return counts[a] > counts[b]; });
      for (size_t i = 0; i < indices.size(); ++i) result[i] = hot[indices[i]];
    }
    std::unordered_set<uint32_t> seen(hot.begin(), hot.end());
    uint32_t base = 0;
    for (auto n : units) {
      for (uint32_t i = 0; i < n; ++i)
        if (!seen.count(base + i)) result.push_back(base + i);
      base += n;
    }
    return result;
  }
};

namespace seed_detail {
inline void check(bool ok) {
  if (!ok) throw std::invalid_argument("invalid residency seed or model mismatch");
}
template <typename T = uint32_t>
inline T number(const std::string& s) {
  T n = 0;
  auto end = s.data() + s.size();
  auto r = std::from_chars(s.data(), end, n);
  check(r.ec == std::errc{} && r.ptr == end);
  return n;
}
inline std::vector<uint32_t> offsets(const ResidencySeed& s) {
  check(s.sha256.size() == 64 && s.sha256.find_first_not_of("0123456789abcdefABCDEF") == std::string::npos);
  check(!s.units.empty());
  std::vector<uint32_t> base{0};
  for (auto n : s.units) {
    check(n && n <= UINT32_MAX - base.back());
    base.push_back(base.back() + n);
  }
  return base;
}
inline std::string geometry(const std::vector<uint32_t>& units) {
  std::string result = std::to_string(units.front());
  if (!std::all_of(units.begin(), units.end(), [&](auto n) { return n == units.front(); }))
    for (size_t i = 1; i < units.size(); ++i) result += "," + std::to_string(units[i]);
  return result;
}
}  // namespace seed_detail

inline void write_residency_seed(std::ostream& out, const ResidencySeed& s) {
  using namespace seed_detail;
  const auto base = offsets(s);
  check(!s.hot.empty() || !s.pinned.empty());
  check(s.counts.empty() || s.counts.size() == s.hot.size());
  std::ostringstream data;
  data << "tierstream-residency-v2 sha256=" << s.sha256 << " layers=" << s.units.size()
       << " experts=" << geometry(s.units) << " pinned=" << s.pinned.size() << " n=" << s.hot.size() << '\n';
  for (auto ids : {&s.pinned, &s.hot}) {
    std::unordered_set<uint32_t> seen;
    for (auto k : *ids) {
      check(k < base.back() && seen.insert(k).second);
      auto l = std::upper_bound(base.begin(), base.end(), k) - base.begin() - 1;
      data << l << ':' << k - base[l];
      if (ids == &s.hot && !s.counts.empty()) data << ':' << s.counts[seen.size() - 1];
      data << '\n';
    }
  }
  if (!(out << data.str())) throw std::runtime_error("cannot write residency seed");
}

inline ResidencySeed read_residency_seed(std::istream& in, const std::string& sha256,
                                         const std::vector<uint32_t>& units) {
  using namespace seed_detail;
  ResidencySeed s{sha256, units, {}, {}};
  const auto base = offsets(s);
  std::string line, version, token;
  std::getline(in, line);
  std::istringstream head(line);
  head >> version;
  const bool legacy = version == "ds41-residency-v1";
  check(legacy || version == "tierstream-residency-v2");
  const auto experts = geometry(units);
  check(!legacy || experts.find(',') == std::string::npos);
  auto field = [&](const std::string& key) {
    check(bool(head >> token) && token.compare(0, key.size(), key) == 0);
    return token.substr(key.size());
  };
  check(field("sha256=") == sha256 && number(field("layers=")) == units.size() && field("experts=") == experts);
  uint32_t pins = 0;
  head >> std::ws;
  if (!legacy && head.peek() == 'p') pins = number(field("pinned="));
  const auto n = number(field("n="));
  check(!(head >> token) && pins <= base.back() && n <= base.back() && (pins || n));
  for (auto ids : {&s.pinned, &s.hot}) {
    std::unordered_set<uint32_t> seen;
    const auto count = ids == &s.pinned ? pins : n;
    for (uint32_t i = 0; i < count; ++i) {
      check(bool(in >> token));
      uint32_t k;
      if (legacy) {
        k = number(token);
      } else {
        const auto sep = token.find(':');
        check(sep != std::string::npos);
        const auto weight = token.find(':', sep + 1);
        if (weight != std::string::npos) {
          check(ids == &s.hot);
          s.counts.push_back(number<uint64_t>(token.substr(weight + 1)));
        }
        auto l = number(token.substr(0, sep)), u = number(token.substr(sep + 1, weight - sep - 1));
        check(l < units.size() && u < units[l]);
        k = base[l] + u;
      }
      check(k < base.back() && seen.insert(k).second);
      ids->push_back(k);
    }
  }
  check(s.counts.empty() || s.counts.size() == n);
  check(!(in >> token) && in.eof() && !in.bad());
  return s;
}
}  // namespace tierstream
