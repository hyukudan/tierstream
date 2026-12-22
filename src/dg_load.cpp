#include "dg_load.hpp"
#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstring>
#include <cstdlib>
#include <deque>
#include <exception>
#include <memory>
#include <mutex>
#include <new>
#include <thread>
#include "errors.hpp"
#include "source_file.hpp"
#include "xxh64.hpp"
#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
#include <immintrin.h>
#endif
namespace ts {
namespace {
struct Span { size_t source; uint64_t offset, bytes; char* dst; uint64_t room; };
struct Batch { size_t first, count; bool resident; size_t need; };  // need: chunks published before a host read
struct Ready { size_t buffer; std::vector<DgLoadCopy> copies; };
// [F, F + n) of f (alignment al) into out, as dg_read_unit reads a part: in place (no direct I/O, or aligned offset,
// length and destination); else the aligned middle in place when the destination has the offset's misalignment and the
// rest through `bounce` in covering aligned reads, or all of it through `bounce`.
void read_range(const SourceFile& f, uint64_t al, uint64_t F, char* out, uint64_t n, void* bounce,
                uint64_t bounce_bytes, DgLoadStats* stats) {
  auto read = [&](void* dst, uint64_t len, uint64_t off) {
    const uint64_t got = f.pread(dst, len, off);
    if (stats) { stats->read_bytes += got; ++stats->read_calls; }
    return got;
  };
  if (!f.direct() || (F % al == 0 && n % al == 0 && uintptr_t(out) % al == 0)) {
    require(read(out, n, F) == n, SS_E_IO, "short read");
    return;
  }
  // [lo, hi): the aligned middle, read in place when the destination has the offset's misalignment (aligned offset,
  // length and address there); the rest through the bounce buffer, in covering aligned reads
  uint64_t lo = 0, hi = 0;
  if (uintptr_t(out) % al == F % al) {
    lo = (al - F % al) % al;
    if (n > lo) hi = lo + (n - lo) / al * al;
    if (hi <= lo) lo = hi = 0;  // no aligned middle (a range ending before the next sector): bounced whole
  }
  if (hi > lo) require(read(out + lo, hi - lo, F + lo) == hi - lo, SS_E_IO, "short read");
  const uint64_t cap = (bounce_bytes - 2 * al) / al * al;
  auto bounced = [&](uint64_t from, uint64_t to) {
    if (stats) stats->bounce_bytes += to - from;
    for (uint64_t c = from; c < to;) {
      const uint64_t len = std::min(cap, to - c);
      const uint64_t a0 = (F + c) / al * al, delta = F + c - a0, a1 = (F + c + len + al - 1) / al * al;
      require(read(bounce, a1 - a0, a0) >= delta + len, SS_E_IO, "short read");
      std::memcpy(out + c, static_cast<char*>(bounce) + delta, size_t(len));
      c += len;
    }
  };
  bounced(0, lo);
  bounced(hi > lo ? hi : 0, n);
}
}
DgLoadStats dg_load_pipeline(const Desc& d, const std::vector<DgLoadUnit>& input,
    const std::vector<char*>& buffers, uint64_t buffer_bytes, uint32_t readers,
    bool direct, bool verify, const std::function<void(size_t)>& recycle,
    const std::function<void(size_t, const std::vector<DgLoadCopy>&)>& submit,
    const std::vector<std::unique_ptr<SourceFile>>* sources, DgBlockAlloc* blocks) {
  const auto start = std::chrono::steady_clock::now();
  require(readers > 0, SS_E_INVALID, "startup loader: no readers");
  require(!sources || sources->size() == d.sources.size(), SS_E_INVALID, "startup loader: source count differs");
  const bool covering = direct || (sources && std::any_of(sources->begin(), sources->end(),
      [](const std::unique_ptr<SourceFile>& f) { return f->direct(); }));
  for (const auto& u : input)
    require(u.slot >= 0 || u.host || (blocks && u.block >= 0 && uint64_t(u.block) < blocks->total()),
            SS_E_INVALID, "startup loader: a host unit without a home");
  // Reorder I/O only: each unit retains its original slot and host home.
  auto units = input;
  std::stable_sort(units.begin(), units.end(), [](const DgLoadUnit& a, const DgLoadUnit& b) {
    if (a.layer != b.layer) return a.layer < b.layer;
    if ((a.slot >= 0) != (b.slot >= 0)) return a.slot >= 0;
    return a.unit < b.unit;
  });
  std::vector<Batch> batches;
  for (size_t i = 0; i < units.size();) {
    const auto& u = units[i];
    const uint64_t bytes = d.layers[size_t(u.layer)].unit_bytes;
    require(bytes && (u.slot < 0 || (!buffers.empty() && buffer_bytes >= bytes)), SS_E_CAPACITY,
            "startup loader: buffer smaller than one expert");
    uint64_t slack = 0;
    for (const auto& p : d.layers[size_t(u.layer)].parts) slack += 3*std::max<uint64_t>(4096, d.sources[size_t(p.source)].align);
    // Reserve worst-case covering slack per range; a one-unit tight ring still
    // works via the fallback. Host batching does not consume ring storage.
    const size_t cap = size_t(std::max<uint64_t>(1, buffer_bytes / (bytes + (covering && u.slot >= 0 ? slack : 0))));
    size_t n = 1;
    while (n < cap && i + n < units.size() && units[i+n].layer == u.layer &&
           (units[i+n].slot >= 0) == (u.slot >= 0)) ++n;
    size_t need = 0;
    for (size_t j = i; j < i + n; ++j)
      if (units[j].slot < 0 && !units[j].host) need = std::max(need, blocks->chunk_of(uint64_t(units[j].block)) + 1);
    batches.push_back({i, n, u.slot >= 0, need});
    i += n;
  }
  std::mutex mu;
  std::condition_variable cv;
  std::deque<size_t> free;
  for (size_t i = 0; i < buffers.size(); ++i) free.push_back(i);
  std::deque<Ready> ready;
  std::deque<Batch> host_batches;
  for (const auto& b : batches) if (!b.resident) host_batches.push_back(b);
  batches.erase(std::remove_if(batches.begin(), batches.end(), [](const Batch& b){ return !b.resident; }), batches.end());
  size_t next = 0, live = 0, alloc_waiters = 0;
  bool stop = false;
  std::exception_ptr error;
  DgLoadStats stats;
  auto alloc_wait_start = start;
  // The helper's publishes wake the readers (under the allocator's lock, then ours: readers never take its lock).
  struct Subscription {
    DgBlockAlloc* b;
    ~Subscription() { if (b) b->subscribe(nullptr); }
  } subscription{blocks};
  if (blocks) blocks->subscribe([&] { { std::lock_guard<std::mutex> lk(mu); } cv.notify_all(); });
  // the first host batch whose chunks are published (all are without an allocator)
  auto host_ready = [&]() -> size_t {
    const size_t r = blocks ? blocks->ready() : 0;
    for (size_t i = 0; i < host_batches.size(); ++i)
      if (host_batches[i].need <= r) return i;
    return host_batches.size();
  };
  // Fix #4: open each source once (or reuse matching context sources) and share thread-safe handles across workers.
  std::vector<std::unique_ptr<SourceFile>> owned_files;
  std::vector<const SourceFile*> files(d.sources.size(), nullptr);
  if (sources) {
    for (size_t i = 0; i < d.sources.size(); ++i) {
      if ((*sources)[i]->direct() == direct || (*sources)[i]->session()) {
        files[i] = (*sources)[i].get();
      } else {
        owned_files.push_back(open_source(d.sources[i].path, direct, nullptr, (*sources)[i]->identity()));
        files[i] = owned_files.back().get();
      }
    }
  } else {
    owned_files.reserve(d.sources.size());
    for (size_t i = 0; i < d.sources.size(); ++i) {
      owned_files.push_back(open_source(d.sources[i].path, direct, nullptr, FileIdentity()));
      files[i] = owned_files.back().get();
    }
  }
  auto worker = [&] {
    try {
      std::vector<std::unique_ptr<File>> buffered(d.sources.size());
      for (;;) {
        Batch b{}; size_t bi = 0;
        bool done = false;
        {
          std::unique_lock<std::mutex> lk(mu);
          for (;;) {
            if (stop) { done = true; break; }
            if (blocks && blocks->failed()) std::rethrow_exception(blocks->error());
            if (next < batches.size() && !free.empty()) {  // resident work first
              b = batches[next++]; bi = free.front(); free.pop_front(); break;
            }
            const size_t h = host_ready();
            if (h < host_batches.size()) {
              b = host_batches[h]; host_batches.erase(host_batches.begin() + ptrdiff_t(h)); break;
            }
            if (next == batches.size() && host_batches.empty()) { done = true; break; }
            // no resident batch left to take: this reader waits for a chunk
            const bool for_blocks = next == batches.size();
            if (for_blocks && alloc_waiters++ == 0) alloc_wait_start = std::chrono::steady_clock::now();
            cv.wait(lk);
            if (for_blocks && --alloc_waiters == 0)
              stats.alloc_wait_seconds +=
                  std::chrono::duration<double>(std::chrono::steady_clock::now() - alloc_wait_start).count();
          }
        }
        if (done) break;
        if (b.resident) recycle(bi); // event must complete before any byte in the buffer is changed
        const Layer& layer = d.layers[size_t(units[b.first].layer)];
        std::vector<Span> spans;
        std::vector<DgLoadCopy> copies;
        bool host_needs_pad = false;
        uint64_t part_base = 0;
        for (size_t p = 0; p < layer.parts.size(); ++p) {
          const Part& part = layer.parts[p];
          const auto& file = *files[size_t(part.source)];
          const uint64_t al = file.alignment(std::max<uint64_t>(4096, d.sources[size_t(part.source)].align));
          for (size_t j = 0; j < b.count; ++j) {
            const auto& u = units[b.first+j];
            char* home = b.resident ? nullptr : u.host ? u.host : blocks->block(uint64_t(u.block));
            char* dst = b.resident ? buffers[bi] + part_base * b.count + j * part.bytes : home + part_base;
            const uint64_t off = part.offset + uint64_t(u.unit) * part.stride;
            uint64_t room = 0;
            if (!b.resident) {
              const bool aligned = !file.direct() ||
                                   (off % al == 0 && part.bytes % al == 0 && uintptr_t(dst) % al == 0);
              if (!aligned) {
                room = layer.unit_bytes - part_base;
                host_needs_pad = true;
              }
            }
            spans.push_back({size_t(part.source), off, part.bytes, dst, room});
            if (b.resident) copies.push_back({u.slot, p, dst, part.bytes});
          }
          part_base += part.bytes;
        }
        std::sort(spans.begin(), spans.end(), [&](const Span& a, const Span& rhs) {
          // Host covering reads may overwrite later, unread parts in this home.
          // Visit destination order and compact immediately; never touch a prior part.
          // Aligned direct or buffered host batches never need overlap padding, so sort by (source, offset).
          if (!b.resident && host_needs_pad) return uintptr_t(a.dst) < uintptr_t(rhs.dst);
          return a.source < rhs.source || (a.source == rhs.source && a.offset < rhs.offset);
        });
        // Repack coalesced resident ranges at aligned addresses with prefix/suffix
        // slack. Copy/hash pointers address only the payload, never the padding.
        // A tightly admitted ring may lack slack; retain the compact fallback.
        for (const auto& a : spans) {
          const auto size = files[a.source]->size();
          require(a.offset <= size && a.bytes <= size-a.offset, SS_E_IO, "startup loader: source range past EOF");
        }
        std::vector<Span> ranges;
        for (const auto& span : spans) {
          if (!ranges.empty() && ranges.back().source == span.source &&
              ranges.back().offset + ranges.back().bytes == span.offset &&
              ranges.back().dst + ranges.back().bytes == span.dst &&
              ranges.back().room == 0 && span.room == 0)
            ranges.back().bytes += span.bytes;
          else ranges.push_back(span);
        }
        if (b.resident && covering) {
          uint64_t cursor = 0;
          std::vector<char*> destinations;
          for (const auto& a : ranges) {
            const uint64_t al = files[a.source]->alignment(std::max<uint64_t>(4096, d.sources[a.source].align));
            const uint64_t pad = (al - (uintptr_t(buffers[bi]) + cursor) % al) % al;
            const uint64_t delta = a.offset % al;
            const uint64_t extent = (delta + a.bytes + al - 1) / al * al;
            if (cursor > buffer_bytes || pad + extent > buffer_bytes - cursor) break;
            destinations.push_back(buffers[bi] + cursor + pad + delta);
            cursor += pad + extent;
          }
          if (destinations.size() == ranges.size()) {
            for (auto& c : copies) {
              for (size_t i = 0; i < ranges.size(); ++i) {
                const auto& a = ranges[i];
                if (c.data >= a.dst && c.data < a.dst + a.bytes) {
                  c.data = destinations[i] + (c.data - a.dst); break;
                }
              }
            }
            for (size_t i = 0; i < ranges.size(); ++i) ranges[i].dst = destinations[i];
          } else destinations.clear();
          // Nonempty means every covering range fits inside this owned buffer.
          spans = std::move(ranges);
          if (!destinations.empty()) {
            for (auto& a : spans) {
              const uint64_t al = files[a.source]->alignment(std::max<uint64_t>(4096, d.sources[a.source].align));
              const uint64_t delta = a.offset % al;
              a.dst -= delta;
              a.bytes = (delta + a.bytes + al - 1) / al * al;
              a.offset -= delta;
            }
          }
        } else spans = std::move(ranges);
        uint64_t actual = 0, calls = 0;
        for (size_t s = 0; s < spans.size();) {
          Span a = spans[s++];
          // Merge only when both disk range and destination are adjacent. Host homes
          // stay in place; resident batches are part-major to coalesce stacked tensors.
          while (s < spans.size() && spans[s].source == a.source && spans[s].offset == a.offset + a.bytes &&
                 spans[s].dst == a.dst + a.bytes && a.room == 0 && spans[s].room == 0) a.bytes += spans[s++].bytes;
          const auto& file = *files[a.source];
          require(a.offset < file.size(), SS_E_IO, "startup loader: source range past EOF");
          const uint64_t al = files[a.source]->alignment(std::max<uint64_t>(4096, d.sources[a.source].align));
          auto read = [&](void* dst, uint64_t n, uint64_t off, uint64_t need) {
            const uint64_t got = file.pread(dst,n,off);
            actual += got; ++calls;
            require(got >= need, SS_E_IO, "startup loader: short read");
          };
          if (!file.direct() || (a.offset % al == 0 && a.bytes % al == 0 && uintptr_t(a.dst) % al == 0))
            read(a.dst, a.bytes, a.offset, std::min(a.bytes, file.size()-a.offset));
          else if (a.room &&
                   (al - uintptr_t(a.dst)%al)%al + (a.offset%al+a.bytes+al-1)/al*al <= a.room) {
            const uint64_t delta = a.offset%al;
            char* aligned = a.dst + (al - uintptr_t(a.dst)%al)%al;
            const uint64_t n = (delta+a.bytes+al-1)/al*al;
            read(aligned, n, a.offset-delta, delta+a.bytes);
            std::memmove(a.dst, aligned+delta, size_t(a.bytes));
          } else {
            // Neither a permanent block nor a tight ring slot can grow to
            // accommodate sector padding. Read exact bytes into the final span.
            auto& exact = buffered[a.source];
            if (!exact) exact = File::buffered_view(d.sources[a.source].path, file.identity());
            const auto got = exact->pread(a.dst, a.bytes, a.offset);
            actual += got;
            ++calls;
            require(got == a.bytes, SS_E_IO, "startup loader: short exact read");
          }
        }
        const auto hash_start = std::chrono::steady_clock::now();
        if (verify && !layer.hash.empty()) {
          for (size_t j = 0; j < b.count; ++j) {
            Xxh64 hash; uint64_t base = 0;
            for (size_t p = 0; p < layer.parts.size(); ++p) {
              const auto& part = layer.parts[p];
              const auto& u = units[b.first+j];
              const char* src = b.resident ? copies[p*b.count+j].data
                                           : (u.host ? u.host : blocks->block(uint64_t(u.block)))+base;
              hash.update(src, size_t(part.bytes)); base += part.bytes;
            }
            require(hash.digest() == layer.hash[size_t(units[b.first+j].unit)], SS_E_HASH,
                    "startup loader: expert bytes differ from the descriptor hash");
          }
        }
        {
          std::lock_guard<std::mutex> lk(mu);
          stats.payload_bytes += uint64_t(b.count)*layer.unit_bytes;
          stats.read_bytes += actual; stats.read_calls += calls;
          stats.hash_seconds += std::chrono::duration<double>(std::chrono::steady_clock::now()-hash_start).count();
          stats.read_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
          if (b.resident) {
            stats.resident_seconds = stats.read_seconds;
            ready.push_back({bi, std::move(copies)});
          }
        }
        cv.notify_all();
      }
    } catch (...) {
      std::lock_guard<std::mutex> lk(mu);
      if (!error) error = std::current_exception();
      stop = true;
    }
    { std::lock_guard<std::mutex> lk(mu); --live; }
    cv.notify_all();
  };
  if (readers == 1 && batches.empty()) {
    // Serial startup also reads warm homes in place, without a ring or helper.
    live = 1;
    worker();
    if (error) std::rethrow_exception(error);
    return stats;
  }
  std::vector<std::thread> threads;
  auto join = [&] { for (auto& t : threads) if (t.joinable()) t.join(); };
  try {
    // Keep live stable during construction: a fast worker can finish immediately.
    for (uint32_t i = 0; i < readers; ++i) {
      std::lock_guard<std::mutex> lk(mu);
      threads.emplace_back(worker); ++live;
    }
    for (;;) {
      Ready r;
      {
        std::unique_lock<std::mutex> lk(mu);
        cv.wait(lk, [&]{return error || !ready.empty() || live == 0;});
        if (error) std::rethrow_exception(error);
        if (ready.empty() && live == 0) break;
        r = std::move(ready.front()); ready.pop_front();
      }
      submit(r.buffer, r.copies);
      { std::lock_guard<std::mutex> lk(mu); free.push_back(r.buffer); }
      cv.notify_all();
    }
  } catch (...) {
    { std::lock_guard<std::mutex> lk(mu); stop = true; }
    cv.notify_all(); join(); throw;
  }
  join();
  return stats;
}

// Do not split a complete stripe chunk below the granularity of its read-time hash.
// Partial chunks and plain files retain the requested parallelism.
static void append_subreads(std::vector<RawFile::Piece>& pieces, const SourceFile& f, char* out,
                            uint64_t off, uint64_t n, uint64_t subread) {
  const auto session = f.session();
  const StripeGrid grid = session ? session->stripe_grid() : StripeGrid{f.piece_grid(), 0};
  const bool verify = f.verify_grid() != 0;
  for (uint64_t at = 0; at < n;) {
    const uint64_t pos = off + at;
    uint64_t len = std::min(subread, n - at);
    if (grid.chunk_bytes) {
      const auto c = grid.index(pos);
      const auto remaining = grid.offset(c + 1) - pos;
      len = std::min(len, remaining);
      if (verify && pos == grid.offset(c) && n - at >= std::min(remaining, f.size() - pos))
        len = std::min(remaining, n - at);
    }
    pieces.push_back({out + at, pos, len});
    at += len;
  }
}

void dg_read_unit(const Desc& d, const std::vector<std::unique_ptr<SourceFile>>& files, int layer, int unit,
                  void* dst, void* bounce, uint64_t bounce_bytes, bool hash, uint64_t* digest, DgLoadStats* stats,
                  bool parallel, uint64_t subread, char* const* slot_parts) {
  const Layer& l = d.layers[size_t(layer)];
  auto out_of = [&](size_t i) {
    if (slot_parts) return slot_parts[i];
    uint64_t pos = 0;
    for (size_t j = 0; j < i; ++j) pos += l.parts[j].bytes;
    return static_cast<char*>(dst) + pos;
  };
  // parallel: the in-place parts of each multi-location session, issued together after the others (a session with a
  // single such part reads it as before)
  struct Batch { MFile* file; std::vector<ss_mfile_io> ios; std::vector<size_t> parts; };
  std::vector<Batch> batches;
  std::vector<uint8_t> batched(l.parts.size(), 0);
  for (size_t i = 0; parallel && !subread && i < l.parts.size(); ++i) {
    const Part& part = l.parts[i];
    const SourceFile& f = *files[size_t(part.source)];
    MFile* m = f.session().get();
    if (!m) continue;
    const uint64_t al = f.alignment(d.sources[size_t(part.source)].align);
    const uint64_t F = part.offset + uint64_t(unit) * part.stride;
    char* out = out_of(i);
    if (F + part.bytes > f.size() || F % al != 0 || part.bytes % al != 0 || uintptr_t(out) % al != 0) continue;
    auto it = std::find_if(batches.begin(), batches.end(), [&](const Batch& b) { return b.file == m; });
    if (it == batches.end()) it = batches.insert(batches.end(), Batch{m, {}, {}});
    it->ios.push_back({out, F, part.bytes});
    it->parts.push_back(i);
  }
  for (const Batch& b : batches)
    if (b.parts.size() >= 2)
      for (size_t i : b.parts) batched[i] = 1;
  // subread: every in-place part as pieces, per source, all in flight together (replaces the batches above)
  struct Cut { const SourceFile* file; std::vector<RawFile::Piece> pieces; };
  std::vector<Cut> cuts;
  for (size_t i = 0; subread && i < l.parts.size(); ++i) {
    const Part& part = l.parts[i];
    const SourceFile& f = *files[size_t(part.source)];
    const uint64_t al = f.alignment(d.sources[size_t(part.source)].align);
    const uint64_t F = part.offset + uint64_t(unit) * part.stride;
    char* out = out_of(i);
    const bool in_place = !f.direct() || (F % al == 0 && part.bytes % al == 0 && uintptr_t(out) % al == 0);
    if (!in_place || F + part.bytes > f.size()) {
      batched[i] = 0;
      continue;
    }
    auto it = std::find_if(cuts.begin(), cuts.end(), [&](const Cut& c) { return c.file == &f; });
    if (it == cuts.end()) it = cuts.insert(cuts.end(), Cut{&f, {}});
    append_subreads(it->pieces, f, out, F, part.bytes, subread);
    batched[i] = 2;
  }
  for (size_t i = 0; i < l.parts.size(); ++i) {
    const Part& part = l.parts[i];
    const SourceFile& f = *files[size_t(part.source)];
    const uint64_t al = f.alignment(d.sources[size_t(part.source)].align);
    const uint64_t F = part.offset + uint64_t(unit) * part.stride;
    char* out = out_of(i);
    require(F + part.bytes <= f.size(), SS_E_IO, "unit (" + std::to_string(layer) + ", " + std::to_string(unit) +
                                                     ") part " + part.name + " is past the end of its source");
    if (batched[i]) continue;
    read_range(f, al, F, out, part.bytes, bounce, bounce_bytes, stats);
  }
  for (const Cut& c : cuts) {  // every piece lands or it throws (after none is in flight)
    c.file->read_pieces(c.pieces);
    if (stats) {
      for (const RawFile::Piece& p : c.pieces) stats->read_bytes += p.bytes;
      stats->pieces += c.pieces.size();
      ++stats->read_calls;
    }
  }
  for (const Batch& b : batches) {  // aligned and inside the file (checked above): every byte lands or it throws
    if (b.parts.size() < 2) continue;
    b.file->preadv(b.ios.data(), uint32_t(b.ios.size()));
    if (stats) {
      for (const ss_mfile_io& io : b.ios) stats->read_bytes += io.bytes;
      ++stats->read_calls;
    }
  }
  if (hash) {  // the parts in order, as each landed: the same digest
    const auto hash_start = std::chrono::steady_clock::now();
    Xxh64 h;
    for (size_t i = 0; i < l.parts.size(); ++i) h.update(out_of(i), size_t(l.parts[i].bytes));
    if (stats)
      stats->hash_seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - hash_start).count();
    if (digest) *digest = h.digest();
  } else if (digest) {
    *digest = Xxh64().digest();
  }
}

uint64_t dg_validate_spans(const std::vector<ts_dg_matrix_span>& spans, unsigned early, uint64_t total) {
  require(early && early < spans.size(), SS_E_INVALID, "matrix needs both phases");
  auto sorted = spans;
  std::sort(sorted.begin(), sorted.end(), [](auto a, auto b) { return a.offset < b.offset; });
  uint64_t end = 0, bytes = 0;
  for (auto s : sorted) {
    require(s.offset == end && s.bytes && s.bytes <= total - end, SS_E_INVALID, "invalid matrix partition");
    end += s.bytes;
  }
  require(end == total, SS_E_INVALID, "incomplete matrix partition");
  for (unsigned i = 0; i < early; ++i) bytes += spans[i].bytes;
  return bytes;
}

// Scoped to the worker step, including a final chunk racing a landing abort.
static thread_local std::atomic<DgPublication>* publication = nullptr;

static bool can_publish(uint64_t left) {
  if (!publication) return true;
  auto pending = DgPublication::Pending;
  if (left) return publication->load() == pending;
  // FULL and cancellation compete for the same transition. Once FULL
  // has been claimed an abort is too late, even during the callback.
  return publication->compare_exchange_strong(pending, DgPublication::Complete);
}

uint64_t dg_read_unit_chunk(const Desc& d, const std::vector<std::unique_ptr<SourceFile>>& files, DgUnitChunks& c,
                            void* bounce, uint64_t bounce_bytes, uint64_t* digest, DgLoadStats* stats,
                            uint64_t subread) {
  const Layer& l = d.layers[size_t(c.layer)];
  auto* order = c.matrix && !c.matrix->spans.empty() ? c.matrix.get() : nullptr;
  uint64_t dst_offset = c.done;
  if (order && order->index < order->spans.size()) {
    dst_offset = order->spans[order->index].offset + order->within;
    c.at = dst_offset;
    c.part = 0;
    while (c.part < l.parts.size() && c.at >= l.parts[c.part].bytes)
      c.at -= l.parts[c.part++].bytes;
  }
  auto skip_empty = [&] {
    while (c.part < l.parts.size() && l.parts[c.part].bytes == 0) ++c.part;
  };
  skip_empty();
  if (c.part < l.parts.size()) {
    const Part& part = l.parts[c.part];
    const SourceFile& f = *files[size_t(part.source)];
    const uint64_t al = f.alignment(d.sources[size_t(part.source)].align);
    const uint64_t F = part.offset + uint64_t(c.unit) * part.stride;
    require(F + part.bytes <= f.size(), SS_E_IO, "unit (" + std::to_string(c.layer) + ", " + std::to_string(c.unit) +
                                                     ") part " + part.name + " is past the end of its source");
    // the step: the chunk in whole alignment units; on a re-checking session whole stripe chunks.
    // 0 or 0xFFFFFFFFu reads the whole part in one call (still bounded by matrix prefix/order below).
    uint64_t end = part.bytes;
    if (c.chunk && c.chunk != 0xFFFFFFFFu) {
      uint64_t step = std::max(al, c.chunk / al * al);
      uint64_t boundary = ((F + c.at) / step + 1) * step;
      if (const uint64_t bytes = f.verify_grid()) {
        const auto session = f.session();
        const StripeGrid grid = session ? session->stripe_grid() : StripeGrid{bytes, 0};
        const auto group = std::max<uint64_t>(1, step / bytes);
        boundary = grid.offset((grid.index(F + c.at) / group + 1) * group);
      }
      end = std::min(part.bytes, boundary - F);
    }
    if (c.matrix && c.done < c.matrix->gate_up_bytes) {
      const auto remaining = c.matrix->gate_up_bytes - c.done;
      if (remaining < end - c.at)
        end = c.at + remaining;
    }
    if (order) end = std::min(end, c.at + (order->spans[order->index].bytes - order->within));
    const uint64_t n = end - c.at, off = F + c.at;
    char* out = c.dst + dst_offset;
    if (subread && (!f.direct() || (off % al == 0 && n % al == 0 && uintptr_t(out) % al == 0))) {
      std::vector<RawFile::Piece> pieces;
      append_subreads(pieces, f, out, off, n, subread);
      f.read_pieces(pieces);
      if (stats) {
        stats->read_bytes += n;
        stats->pieces += pieces.size();
        ++stats->read_calls;
      }
    } else {
      read_range(f, al, off, out, n, bounce, bounce_bytes, stats);
    }
    if (order) {
      order->within += n;
      if (order->within == order->spans[order->index].bytes) {
        ++order->index;
        order->within = 0;
      }
    }
    if (c.hash && (!order || order->index == order->spans.size())) {
      const auto hash_start = std::chrono::steady_clock::now();
      if (order) c.digest.update(c.dst, size_t(c.done + n));
      else c.digest.update(out, size_t(n));
      if (stats)
        stats->hash_seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - hash_start).count();
    }
    c.done += n;
    c.at = end;
    if (c.at == part.bytes) {
      ++c.part;
      c.at = 0;
      skip_empty();
    }
  }
  uint64_t total = 0;
  for (const Part& p : l.parts) total += p.bytes;
  const uint64_t left = total - c.done;
  if (!left) {
    const auto value = c.hash ? c.digest.digest() : Xxh64().digest();
    if (digest) *digest = value;
    if (c.expected_hash && value != *c.expected_hash)
      fail(SS_E_HASH, "unit (" + std::to_string(c.layer) + ", " + std::to_string(c.unit) +
                      ") bytes differ from the descriptor hash");
  }
  if (c.matrix && can_publish(left)) c.matrix->publish(c.layer, c.unit, c.dst, c.done, left);
  return left;
}

DgBlockAlloc::DgBlockAlloc(std::vector<uint64_t> chunk_blocks, uint64_t stride, Alloc alloc, Release release)
    : counts_(std::move(chunk_blocks)), stride_(stride), alloc_(std::move(alloc)), release_(std::move(release)) {
  uint64_t first = 0;
  for (uint64_t n : counts_) {
    require(n > 0, SS_E_INVALID, "startup loader: an empty block chunk");
    first_.push_back(first);
    first += n;
  }
  ptrs_.assign(counts_.size(), nullptr);
}

DgBlockAlloc::~DgBlockAlloc() {
  cancel();
  if (thread_.joinable()) thread_.join();
  if (!handed_)
    for (size_t c = 0; c < ready(); ++c) release_(ptrs_[c]);
}

void DgBlockAlloc::start() {
  require(!thread_.joinable() && !handed_, SS_E_INVALID, "startup loader: block allocator started twice");
  thread_ = std::thread([this] { run(); });
}

void DgBlockAlloc::cancel() { cancel_.store(true, std::memory_order_release); }

uint64_t DgBlockAlloc::total() const { return first_.empty() ? 0 : first_.back() + counts_.back(); }

size_t DgBlockAlloc::chunk_of(uint64_t b) const {
  return size_t(std::upper_bound(first_.begin(), first_.end(), b) - first_.begin()) - 1;
}

char* DgBlockAlloc::block(uint64_t b) const {
  const size_t c = chunk_of(b);
  return static_cast<char*>(ptrs_[c]) + (b - first_[c]) * stride_;
}

void DgBlockAlloc::subscribe(std::function<void()> notify) {
  std::lock_guard<std::mutex> lk(mu_);
  notify_ = std::move(notify);
}

void DgBlockAlloc::run() {
  using Clock = std::chrono::steady_clock;
  const size_t n = counts_.size();
  const size_t workers = std::min<size_t>(4, n);
  if (workers <= 1) {
    for (size_t c = 0; c < n && !cancel_.load(std::memory_order_acquire); ++c) {
      const auto t = Clock::now();
      void* p = nullptr;
      try {
        p = alloc_(c, counts_[c] * stride_);
      } catch (...) {
        seconds_ += std::chrono::duration<double>(Clock::now() - t).count();
        std::lock_guard<std::mutex> lk(mu_);
        error_ = std::current_exception();
        failed_.store(true, std::memory_order_release);
        if (notify_) notify_();
        break;
      }
      seconds_ += std::chrono::duration<double>(Clock::now() - t).count();
      std::lock_guard<std::mutex> lk(mu_);
      ptrs_[c] = p;
      ready_.store(c + 1, std::memory_order_release);
      if (notify_) notify_();
    }
    done_at_ = Clock::now();
    std::lock_guard<std::mutex> lk(mu_);
    if (notify_) notify_();
    return;
  }

  const auto run_start = Clock::now();
  std::atomic<size_t> next{0};
  std::atomic<size_t> failed_at{n};
  std::vector<uint8_t> done(n, 0);
  std::vector<std::thread> pool;
  pool.reserve(workers);
  try {
    for (size_t w = 0; w < workers; ++w) {
      pool.emplace_back([&] {
        for (;;) {
          const size_t c = next.fetch_add(1, std::memory_order_relaxed);
          if (c >= n) break;
          const bool is_failed = failed_.load(std::memory_order_acquire);
          if (is_failed) {
            if (c >= failed_at.load(std::memory_order_acquire)) break;
          } else if (cancel_.load(std::memory_order_acquire)) {
            break;
          }
          void* p = nullptr;
          try {
            p = alloc_(c, counts_[c] * stride_);
          } catch (...) {
            std::lock_guard<std::mutex> lk(mu_);
            const size_t prev_fail = failed_at.load(std::memory_order_relaxed);
            if (c < prev_fail) failed_at.store(c, std::memory_order_release);
            // Publish error_ strictly once before failed_ turns true so lock-free error() cannot race.
            if (!error_) error_ = std::current_exception();
            failed_.store(true, std::memory_order_release);
            cancel_.store(true, std::memory_order_release);
            if (notify_) notify_();
            break;
          }
          std::lock_guard<std::mutex> lk(mu_);
          ptrs_[c] = p;
          done[c] = 1;
          size_t r = ready_.load(std::memory_order_relaxed);
          while (r < n && done[r]) ++r;
          ready_.store(r, std::memory_order_release);
          if (notify_) notify_();
        }
      });
    }
  } catch (...) {
    {
      std::lock_guard<std::mutex> lk(mu_);
      if (!error_) error_ = std::current_exception();
      failed_.store(true, std::memory_order_release);
      cancel_.store(true, std::memory_order_release);
      if (notify_) notify_();
    }
  }
  for (auto& t : pool)
    if (t.joinable()) t.join();
  const size_t r = ready_.load(std::memory_order_acquire);
  for (size_t c = r; c < n; ++c) {
    if (ptrs_[c]) {
      release_(ptrs_[c]);
      ptrs_[c] = nullptr;
    }
  }
  done_at_ = Clock::now();
  seconds_ = std::chrono::duration<double>(done_at_ - run_start).count();
  std::lock_guard<std::mutex> lk(mu_);
  if (notify_) notify_();
}

void DgBlockAlloc::finish(std::vector<void*>* out_chunks, std::vector<char*>* out_blocks) {
  if (thread_.joinable()) thread_.join();
  if (!handed_) {  // reserved first: nothing below can fail once a chunk is handed over
    const size_t n = ready();
    out_chunks->reserve(out_chunks->size() + n);
    out_blocks->reserve(out_blocks->size() + size_t(n ? first_[n - 1] + counts_[n - 1] : 0));
    for (size_t c = 0; c < n; ++c) {
      out_chunks->push_back(ptrs_[c]);
      for (uint64_t i = 0; i < counts_[c]; ++i) out_blocks->push_back(static_cast<char*>(ptrs_[c]) + i * stride_);
    }
    handed_ = true;
  }
  if (failed()) std::rethrow_exception(error_);
}

DgDepthCtl::DgDepthCtl(uint32_t bound) : DgDepthCtl(bound, Params{}) {}

DgDepthCtl::DgDepthCtl(uint32_t bound, const Params& p) : p_(p), u_(std::max<uint32_t>(bound, 1)), depth_(u_) {
  p_.min_reads = std::max<uint64_t>(p_.min_reads, 1);
  backoff_ = p_.backoff_1;
  calibrate(kStart);
}

void DgDepthCtl::set_depth(uint32_t d) {
  if (d != depth_) ++changes;
  depth_ = d;
}

// a calibration: four windows at U, 1, 1, U (phase 0..3)
void DgDepthCtl::calibrate(Reason why) {
  why_ = why;
  phase_ = 0;
  ++calibrations;
  set_depth(u_);
  win_reads_ = win_bytes_ = win_ns_ = 0;
}

void DgDepthCtl::decide() {
  const double up_a = cal_[0], one_a = cal_[1], one_b = cal_[2], up_b = cal_[3];
  const bool keep_a = up_a >= (1.0 + p_.bar) * one_a, keep_b = up_b >= (1.0 + p_.bar) * one_b;
  Decision d;
  d.seq = ++seq_;
  d.reads = total_reads_;
  d.from = depth_;
  d.rate_u = (up_a + up_b) / 2;
  d.rate_1 = (one_a + one_b) / 2;
  if (keep_a != keep_b && !repeated_) {  // a split verdict: measured once more before choosing
    repeated_ = true;
    d.to = u_;
    d.reason = kSplit;
    if (ring_.size() == kRing) ring_.erase(ring_.begin());
    ring_.push_back(d);
    calibrate(kSplit);
    --calibrations;  // (the same calibration, repeated)
    return;
  }
  repeated_ = false;
  const bool keep_u = keep_a && keep_b;
  d.to = keep_u ? u_ : 1u;
  d.reason = keep_u ? kKeepU : kKeep1;
  if (ring_.size() == kRing) ring_.erase(ring_.begin());
  ring_.push_back(d);
  phase_ = 4;
  drift_n_ = 0;
  held_reads_ = 0;
  held_rate_ = keep_u ? d.rate_u : d.rate_1;
  if (keep_u) {
    hold_for_ = p_.recheck_u;
    backoff_ = p_.backoff_1;  // (U won: the back-off starts over)
  } else {
    hold_for_ = backoff_;
    backoff_ = p_.backoff_max;
  }
  set_depth(keep_u ? u_ : 1u);
}

uint32_t DgDepthCtl::on_busy(uint64_t reads, uint64_t bytes, uint64_t ns) {
  if (u_ <= 1 || reads == 0) return depth_;
  total_reads_ += reads;
  if (depth_ == 1) {
    reads1 += reads;
    bytes1 += bytes;
    ns1 += ns;
  } else {
    readsu += reads;
    bytesu += bytes;
    nsu += ns;
  }
  win_reads_ += reads;
  win_bytes_ += bytes;
  win_ns_ += ns;
  if (phase_ == 4) held_reads_ += reads;
  if (win_reads_ < p_.min_reads) return depth_;
  const double rate = win_ns_ ? double(win_bytes_) / double(win_ns_) : 0.0;
  win_reads_ = win_bytes_ = win_ns_ = 0;
  ++windows;
  if (phase_ < 4) {  // calibration: the next window's depth
    cal_[phase_++] = rate;
    if (phase_ == 4) decide();
    else set_depth(phase_ == 1 || phase_ == 2 ? 1u : u_);
    return depth_;
  }
  // held: a re-check when due, or two windows in a row far from the held depth's calibrated rate
  const bool far = held_rate_ > 0 && (rate > held_rate_ * (1 + p_.drift) || rate < held_rate_ * (1 - p_.drift));
  drift_n_ = far ? drift_n_ + 1 : 0;
  if (drift_n_ >= 2) calibrate(kDrift);
  else if (held_reads_ >= hold_for_) calibrate(kRecheck);
  return depth_;
}

std::vector<DgDepthCtl::Decision> DgDepthCtl::ring() const { return ring_; }

// A descriptor source is not a replica. Its bound MFile knows which
// locations hold each range and handles verification and primary fallback.
// preadv serializes large requests; use independent workers for these two
// siblings so a saturated demand pool never waits on its own queue.
bool DgReadPool::read_striped(const Range* parts, size_t count, int locations) {
  constexpr uint64_t page = 4096;
  if (!stripe_demand_ || locations < 2 || current_read.traffic != ReadClass::Demand) return false;
  uint64_t bytes = 0;
  for (size_t j = 0; j < count; ++j) {
    const auto& p = parts[j];
    if (p.off % page || p.bytes % page || uintptr_t(p.dst) % page || p.off > p.file->size() ||
        p.bytes > p.file->size() - p.off || p.bytes > UINT64_MAX - bytes) return false;
    // stripe-v2 already splits each expert into per-drive chunks inside MFile; skip the extra stripe_workers_ hop.
    if (const auto session = p.file->session(); session && session->stripe_grid().expert_bytes != 0) return false;
    bytes += p.bytes;
  }
  if (bytes < (8ull << 20)) return false;
  {
    std::lock_guard<std::mutex> lock(mu_);
    if (running_ - landing_running_ > 2) return false;
  }
  // Divide the logical unit, including layouts with separate matrix offsets
  // or separate HIP destinations. Never split a verified chunk at a new seam.
  const size_t slices = std::min<size_t>(size_t(locations), 4);
  uint64_t edge[5]{};
  edge[0] = 0;
  edge[slices] = bytes;
  for (size_t i = 1; i < slices; ++i) {
    edge[i] = (bytes / page * i / slices) * page;
    uint64_t base = 0;
    for (size_t j = 0; j < count; ++j) {
      const auto& p = parts[j];
      if (edge[i] < base + p.bytes) {
        if (p.file->verify_grid() && edge[i] > base) {
          const auto session = p.file->session();
          const auto grid = session ? session->stripe_grid() : StripeGrid{p.file->verify_grid(), 0};
          const auto pos = grid.offset(grid.index(p.off + (edge[i] - base)));
          edge[i] = base + (std::max(pos, p.off) - p.off);
        }
        break;
      }
      base += p.bytes;
    }
    if (edge[i] <= edge[i - 1] || edge[i] % page) return false;
  }
  std::call_once(stripe_init_, [&] { stripe_workers_ = std::make_unique<DgReadPool>(4); });
  auto read = [&](size_t i) {
    uint64_t base = 0;
    for (size_t j = 0; j < count && base < edge[i + 1]; ++j) {
      const auto& p = parts[j];
      const auto start = std::max(base, edge[i]);
      const auto end = std::min(base + p.bytes, edge[i + 1]);
      if (start < end) {
        const auto at = start - base;
        require(p.file->pread(p.dst + at, end - start, p.off + at) == end - start, SS_E_IO, "short demand stripe");
      }
      base += p.bytes;
    }
  };
  void* jobs[3]{};
  std::exception_ptr error;
  try {
    for (size_t i = 0; i + 1 < slices; ++i) jobs[i] = stripe_workers_->submit([&, i] { read(i); });
    read(slices - 1);
  } catch (...) { error = std::current_exception(); }
  // Even a failed submission or a short read cannot release the destination
  // until every sibling has stopped writing it.
  for (size_t i = 0; i + 1 < slices; ++i) {
    if (!jobs[i]) continue;
    try { stripe_workers_->wait(jobs[i]); }
    catch (...) { if (!error) error = std::current_exception(); }
  }
  if (error) std::rethrow_exception(error);
  return true;
}

DgReadPool::DgReadPool(uint32_t threads, uint32_t landing_cap, bool reserve, uint32_t isolated)
    : landing_cap_(std::max<uint32_t>(landing_cap, 1)), threads_n_(std::max<uint32_t>(threads, 1)), isolated_(isolated), reserve_(reserve),
      limit_(threads_n_) {
  if (const char* flag = std::getenv("DG_STRIPE_DEMAND")) {
    require(!std::strcmp(flag, "0") || !std::strcmp(flag, "1"), SS_E_INVALID,
            "DG_STRIPE_DEMAND must be 0 or 1");
    stripe_demand_ = *flag == '1';
  }
  try {
    if (isolated_) landing_cap_ = std::min(landing_cap_, isolated_);
    for (uint32_t i = 0; i < threads_n_ + isolated_; ++i) threads_.emplace_back([this, i] { work(i); });
  } catch (...) {
    {
      std::lock_guard<std::mutex> lk(mu_);
      stop_ = true;
    }
    cv_.notify_all();
    for (auto& t : threads_) t.join();
    throw;
  }
}

DgReadPool::~DgReadPool() {
  {
    std::unique_lock<std::mutex> lk(mu_);
    queue_.clear();  // never started (or yielded part-way): nothing writes for them any more
    landing_.clear();
    for (auto& job : jobs_) if (job->landing) job->cancel_publication();
    stop_ = true;  // (a chunked read running stops at its next chunk)
    done_cv_.wait(lk, [&] { return running_ == 0; });
  }
  cv_.notify_all();
  for (auto& t : threads_) t.join();
}

void DgReadPool::work(uint32_t worker) {
  for (;;) {
    Job* j = nullptr;
    ReadLease lease;
    {
      std::unique_lock<std::mutex> lk(mu_);
      const bool hint_worker = worker >= threads_n_;
      cv_.wait(lk, [&] {
        if (isolated_) return stop_ || (hint_worker ? landing_ready() : demand_ready());
        return stop_ || demand_ready() || landing_ready();
      });
      if (stop_) return;
      auto& q = !hint_worker && demand_ready() ? queue_ : landing_;  // a queued demand read first
      j = q.front();
      q.pop_front();
      j->queued = false;
      lease = j->lease;
      ++running_;
      if (j->landing) ++landing_running_;
      if (j->lease.traffic == ReadClass::Hint) ++running_hints_;
      if (ctl_ && !busy_) {  // dg_disk_queue_adapt: a busy period begins
        busy_ = true;
        busy_t0_ = std::chrono::steady_clock::now();
        busy_reads_ = busy_bytes_ = 0;
      }
      j->started = true;
      if (landing_ready()) cv_.notify_all();  // (the demand queue emptied: a yielded landing read may resume)
    }
    for (;;) {  // a whole read once; a chunked one chunk by chunk until it ends, stops or yields
      const auto t0 = std::chrono::steady_clock::now();
      std::exception_ptr error;
      uint64_t left = 0;
      try {
        ReadScope scope(lease);
        publication = &j->publication;
        if (j->step) left = j->step(worker);
        else j->read(worker);
      } catch (...) {
        error = std::current_exception();
      }
      publication = nullptr;
      const uint64_t ns = uint64_t(
          std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count());
      bool more = false, landings = false, demands = false;
      {
        std::lock_guard<std::mutex> lk(mu_);
        j->ns += ns;
        // Charge the class at dispatch, even if a join raced this fragment.
        if (!error && left <= j->left) {
          auto& bytes = lease.traffic == ReadClass::Demand ? j->demanded : j->predicted;
          bytes += j->left - left;
        }
        j->left = left;
        j->error = error;
        // only a landing read stops part-way (a wait made the others demands: their bytes are needed)
        const bool stop = !error && ((left && stop_) || (j->step && j->landing && j->publication == DgPublication::Cancelled));
        if (!left || error || stop) {
          j->done = true;
          j->aborted = stop;
        } else if (j->landing && !queue_.empty() && !(isolated_ && worker >= threads_n_)) {
          // Park shared workers until queued demands dispatch; isolated hint workers stay active
          // because MFile::Pool already prioritizes demand_ over hint_ per physical drive.
          ++j->yields;
          j->position = landing_.insert(landing_.begin(), j);
          j->queued = true;
        } else {
          lease = j->lease;
          more = true;
        }
        if (!more) {
          --running_;
          if (j->landing) --landing_running_;
          if (j->lease.traffic == ReadClass::Hint) --running_hints_;
          if (ctl_ && busy_ && j->done) {  // dg_disk_queue_adapt: measured; idle again ends the busy period
            ++busy_reads_;
            busy_bytes_ += j->predicted + j->demanded;
            if (running_ == 0 && queue_.empty()) {
              const uint64_t bns = uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                                std::chrono::steady_clock::now() - busy_t0_)
                                                .count());
              busy_ = false;
              limit_ = std::min(std::max<uint32_t>(ctl_->on_busy(busy_reads_, busy_bytes_, bns), 1), threads_n_);
            }
          }
        }
        landings = !landing_.empty();
        demands = demand_ready();
      }
      if (more) continue;
      done_cv_.notify_all();
      if (landings || demands) cv_.notify_all();  // (a landing read, or a demand read held by the depth, may start)
      break;
    }
  }
}

void* DgReadPool::push(std::unique_ptr<Job> j) {
  Job* p = j.get();
  {
    std::lock_guard<std::mutex> lk(mu_);
    jobs_.reserve(jobs_.size() + 1);  // nothing can fail once the job is queued
    p->lease = current_read;
    if (p->landing || p->lease.traffic != ReadClass::Demand) p->lease.promotion = &p->promotion;
    if (p->landing && p->lease.traffic == ReadClass::Demand) p->lease.traffic = ReadClass::Hint;
    auto& q = p->landing ? landing_ : queue_;
    auto at = q.end();
    if (p->lease.traffic == ReadClass::Background) p->lease.deadline = ReadClock::time_point::max();
    while (at != q.begin()) {
      const auto& prev = (*std::prev(at))->lease;
      if (prev.traffic < p->lease.traffic ||
          (prev.traffic == p->lease.traffic && prev.deadline <= p->lease.deadline)) break;
      --at;
    }
    p->position = q.insert(at, p);
    p->queued = true;
    p->index = jobs_.size();
    jobs_.push_back(std::move(j));
  }
  cv_.notify_all();
  return p;
}

void* DgReadPool::submit(std::function<void()> read) {
  return submit_indexed([read = std::move(read)](uint32_t) { read(); });
}

void* DgReadPool::submit_indexed(std::function<void(uint32_t)> read, bool landing, uint64_t bytes) {
  auto j = std::make_unique<Job>();
  j->read = std::move(read);
  j->landing = landing;
  j->left = bytes;
  return push(std::move(j));
}

void* DgReadPool::submit_steps(std::function<uint64_t(uint32_t)> step, uint64_t bytes, bool landing) {
  auto j = std::make_unique<Job>();
  j->step = std::move(step);
  j->left = bytes;
  j->landing = landing;
  return push(std::move(j));
}

// mu_ held. Moving the owning pointer leaves worker handles stable.
std::unique_ptr<DgReadPool::Job> DgReadPool::release_job(Job* p) noexcept {
  const size_t i = p->index;
  auto result = std::move(jobs_[i]);
  if (i + 1 != jobs_.size()) {
    jobs_[i] = std::move(jobs_.back());
    jobs_[i]->index = i;
  }
  jobs_.pop_back();
  return result;
}

bool DgReadPool::cancel(void* handle, End* end) noexcept {
  std::unique_ptr<Job> retired;  // consumer fences run after unlocking
  std::lock_guard<std::mutex> lk(mu_);
  auto* p = static_cast<Job*>(handle);
  if (!p->landing || !p->queued) return false;
  landing_.erase(p->position);
  if (end) {
    *end = End{};
    end->yields = p->yields;
    if (p->started) end->aborted_bytes = p->left;  // (yielded part-way: the rest is never read)
  }
  retired = release_job(p);
  cv_.notify_all();
  return true;
}

void DgReadPool::abort(void* handle) noexcept {
  Job* p = static_cast<Job*>(handle);
  {
    std::lock_guard<std::mutex> lk(mu_);
    if (p->done || !p->landing) return;  // finished, or a demand now
    if (!p->queued) {  // running: stops at its next chunk (a whole read at its end)
      p->cancel_publication();
      return;
    }
    p->queued = false;
    landing_.erase(p->position);  // queued: stopped now, nothing (more) read
    p->done = true;
    p->aborted = true;
  }
  done_cv_.notify_all();
}

bool DgReadPool::wait_slice(void* handle) {
  auto* p = static_cast<Job*>(handle);
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::microseconds(25);
  for (int iter = 0;; ++iter) {
    {
      std::lock_guard<std::mutex> lock(mu_);
      if (p->done) return true;
    }
    if (std::chrono::steady_clock::now() >= deadline) return false;
    if (iter < 16) {
#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
      _mm_pause();
#elif defined(__x86_64__) || defined(__i386__)
      __builtin_ia32_pause();
#endif
    } else {
      std::this_thread::yield();
    }
  }
}

bool DgReadPool::done(void* handle) {
  std::lock_guard<std::mutex> lk(mu_);
  return static_cast<Job*>(handle)->done;
}

void DgReadPool::promote(void* handle) {
  Job* p = static_cast<Job*>(handle);
  std::lock_guard<std::mutex> lk(mu_);
  if (!p->landing && !p->done && p->lease.traffic != ReadClass::Demand) {
    if (p->queued) queue_.splice(queue_.begin(), queue_, p->position);
    else {
      p->promotion.join();
      if (p->lease.traffic == ReadClass::Hint) --running_hints_;
    }
    p->lease = {ReadClass::Demand, ReadClock::now()};
    cv_.notify_all();
  }
  if (p->landing && p->publication != DgPublication::Cancelled && !p->done) {  // a landing read needed now: a demand (an aborted one is only ended)
    p->inherited = p->predicted;
    if (p->queued) {
      p->lease = {ReadClass::Demand, ReadClock::now()};
      auto at = queue_.begin();
      if (!isolated_)
        while (at != queue_.end() && (*at)->lease.traffic == ReadClass::Demand) ++at;
      queue_.splice(at, landing_, p->position);
    } else {  // running: it no longer yields, and no longer counts as a landing read
      p->promotion.join();
      --landing_running_;
      if (p->lease.traffic == ReadClass::Hint) --running_hints_;
      p->lease = {ReadClass::Demand, ReadClock::now()};
    }
    p->landing = false;
    cv_.notify_all();
  }
}

uint64_t DgReadPool::wait(void* handle, End* end, bool demand) {
  Job* p = static_cast<Job*>(handle);
  if (demand) promote(handle);
  std::unique_ptr<Job> j;
  {
    std::unique_lock<std::mutex> lk(mu_);
    done_cv_.wait(lk, [&] { return p->done; });
    j = release_job(p);
  }
  if (end) {  // (a failed read too: its yields)
    *end = End{};
    end->predicted = j->predicted;
    end->inherited = j->inherited;
    end->demanded = j->demanded;
    end->yields = j->yields;
    end->aborted = j->aborted;
    if (j->aborted) end->aborted_bytes = j->left;
  }
  if (j->error) std::rethrow_exception(j->error);
  if (!end && j->aborted) fail(SS_E_IO, "a landing read was aborted before its end (its bytes are partial)");
  return j->ns;
}

bool DgReadPool::is_landing(void* handle) {
  std::lock_guard<std::mutex> lk(mu_);
  return static_cast<Job*>(handle)->landing;
}

void DgReadPool::set_adapt(std::unique_ptr<DgDepthCtl> ctl) {
  {
    std::lock_guard<std::mutex> lk(mu_);
    ctl_ = std::move(ctl);
    limit_ = ctl_ ? std::min(std::max<uint32_t>(ctl_->depth(), 1), threads_n_) : threads_n_;
    busy_ = false;
  }
  cv_.notify_all();
}

DgReadPool::Counts DgReadPool::counts() {
  std::lock_guard<std::mutex> lk(mu_);
  Counts c;
  c.running = running_;
  c.landing_running = landing_running_;
  c.queued = queue_.size();
  c.landing_queued = landing_.size();
  return c;
}
}  // namespace ts
