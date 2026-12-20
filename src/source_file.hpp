// Descriptor sources retain File reads unless a secondary directory has a stripe manifest. Every source is opened
// through held directory handles (BoundDir, raw_file.hpp) and may be checked against an expected file identity.
#pragma once

#include <cctype>
#include <cstdlib>
#include <filesystem>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "errors.hpp"
#include "file_reader.hpp"
#include "mfile.hpp"
#include "raw_file.hpp"

namespace ts {

class SourceFile {
 public:
  virtual ~SourceFile() = default;
  virtual uint64_t pread(void* dst, uint64_t n, uint64_t off) const = 0;
  virtual uint64_t size() const = 0;
  virtual bool direct() const = 0;  // requires aligned covering reads
  virtual bool physical_direct() const { return direct(); }
  virtual uint64_t alignment(uint64_t source_align) const { return source_align; }
  virtual std::shared_ptr<MFile> session() const { return {}; }
  virtual FileIdentity identity() const = 0;  // of the file read (a session: its primary)
  // Scattered whole reads, in flight together where the source can (each piece inside the file, aligned like a pread):
  // throws SS_E_IO when one is short or fails, once none is in flight. Default: one pread after another.
  virtual void read_pieces(const std::vector<RawFile::Piece>& pieces) const {
    for (const RawFile::Piece& p : pieces)
      require(pread(p.dst, p.bytes, p.offset) == p.bytes, SS_E_IO, "short read");
  }
  // The grid a piece must not cross (a multi-location session's chunk; 0 = none).
  virtual uint64_t piece_grid() const { return 0; }
  // The grid a read must cover whole for the source's own read-path check to run (a session that re-checks whole
  // stripe chunks as they are read: its chunk; 0 = none). A read cut finer still lands the same bytes, unchecked there.
  virtual uint64_t verify_grid() const { return 0; }
};

// STRIX_FILE_SYNC_READS, read at each open (any case): 1 / true / on keeps every positional read of an unstriped source on
// its one synchronous handle (the reads before, one at a time on Windows); 0 / false / off, unset or empty reads through
// the overlapped handle; anything else refuses the open (SS_E_INVALID).
inline bool sync_reads_env() {
  const char* v = std::getenv("STRIX_FILE_SYNC_READS");
  if (!v || !*v) return false;
  std::string s = v;
  for (char& ch : s) ch = char(std::tolower(static_cast<unsigned char>(ch)));
  if (s == "1" || s == "true" || s == "on") return true;
  require(s == "0" || s == "false" || s == "off", SS_E_INVALID,
          "invalid STRIX_FILE_SYNC_READS (use 0, 1, false, true, off or on, in any case)");
  return false;
}

class FileSource final : public SourceFile {
 public:
  FileSource(const std::string& path, bool direct) : file_(path, direct), path_(path), sync_(sync_reads_env()) {}
  // Positional reads go through the overlapped handle, so concurrent readers (the device-gated read pool) are in
  // flight together: Windows serializes the operations on a synchronous file object, so on File's handle N readers
  // read one at a time. The same bytes either way; File's handle when the overlapped one cannot be opened in the same
  // mode, or with STRIX_FILE_SYNC_READS.
  uint64_t pread(void* dst, uint64_t n, uint64_t off) const override {
    if (const RawFile* raw = sync_ ? nullptr : overlapped()) {
#if defined(_WIN32)
      constexpr uint64_t kSplitPart = 1u << 20;
      if (n > kSplitPart && ((uintptr_t(dst) | n | off) & 4095) == 0)
        return raw->read_split(dst, n, off, kSplitPart, {});
#endif
      return raw->read(dst, n, off);
    }
    return file_.pread(dst, n, off);
  }
  uint64_t size() const override { return file_.size(); }
  bool direct() const override { return file_.direct(); }
  FileIdentity identity() const override { return file_.identity(); }
  // On a second, overlapped handle (opened on first use, in the same direct mode): every piece in flight together.
  // If that handle cannot be opened in the same mode, the pieces are read one after another as before.
  void read_pieces(const std::vector<RawFile::Piece>& pieces) const override {
    const RawFile* raw = overlapped();
    if (!raw) return SourceFile::read_pieces(pieces);
    raw->read_many(pieces.data(), uint32_t(pieces.size()));
  }

 private:
  // The overlapped handle, opened on first use; null when it cannot be opened in the same direct mode
  const RawFile* overlapped() const {
    std::call_once(raw_once_, [&] {
      try {
        auto raw = std::make_unique<RawFile>(path_, file_.direct());
        // the same file as the bound source only (a path swapped since the source opened is never read)
        if (raw->direct() == file_.direct() && raw->identity() == file_.identity()) raw_ = std::move(raw);
      } catch (const Error&) {
      }
    });
    return raw_.get();
  }
  File file_;
  std::string path_;
  bool sync_ = false;
  mutable std::once_flag raw_once_;
  mutable std::unique_ptr<RawFile> raw_;
};

class MFileSource final : public SourceFile {
 public:
  explicit MFileSource(std::shared_ptr<MFile> file) : file_(std::move(file)) {
    // VERIFY_CACHED serves the chunks the open verified without read-path hashing; the other modes re-check every
    // whole-chunk read (MFile::Impl::recheck): their grid, fixed for the session
    ss_mfile_counters c{};
    c.struct_size = sizeof c;
    file_->counters(&c);
    verify_grid_ = c.verify_mode == SS_MFILE_VERIFY_CACHED ? 0 : file_->chunk_bytes();
  }
  uint64_t pread(void* dst, uint64_t n, uint64_t off) const override { return file_->pread(dst, n, off); }
  uint64_t size() const override { return file_->size(); }
  bool direct() const override { return true; }
  bool physical_direct() const override {
    ss_mfile_counters c{};
    c.struct_size = sizeof c;
    file_->counters(&c);
    const uint32_t active = ((1u << c.locations) - 1) & ~c.disabled_mask;
    return active != 0 && (c.direct_mask & active) == active;
  }
  // Larger descriptor alignments must not extend a covering read past the session's aligned EOF.
  uint64_t alignment(uint64_t) const override { return MFile::kAlign; }
  std::shared_ptr<MFile> session() const override { return file_; }
  FileIdentity identity() const override { return file_->primary_identity(); }
  // one preadv: medium pieces (>= 1 MiB) are routed and balanced across the homes of their chunks
  void read_pieces(const std::vector<RawFile::Piece>& pieces) const override {
    std::vector<ss_mfile_io> ios;
    ios.reserve(pieces.size());
    for (const RawFile::Piece& p : pieces) ios.push_back({p.dst, p.offset, p.bytes});
    file_->preadv(ios.data(), uint32_t(ios.size()));
  }
  uint64_t piece_grid() const override { return file_->chunk_bytes(); }
  uint64_t verify_grid() const override { return verify_grid_; }

 private:
  std::shared_ptr<MFile> file_;
  uint64_t verify_grid_ = 0;
};

// SS_E_DESC naming the source unless the opened file has the expected identity (volume, index, size; all zero = none).
inline std::unique_ptr<SourceFile> checked_source(std::unique_ptr<SourceFile> f, const FileIdentity& expected,
                                                  const std::string& path) {
  check_identity(f->identity(), expected, "source " + path);
  return f;
}

// expected: the identity the file must have (a worker's reopen passes the identity of the context's open source).
inline std::unique_ptr<SourceFile> open_source(const std::string& path, bool direct, std::shared_ptr<MFile> session,
                                             const FileIdentity& expected = FileIdentity()) {
  if (session) return checked_source(std::make_unique<MFileSource>(std::move(session)), expected, path);
  return checked_source(std::make_unique<FileSource>(path, direct), expected, path);
}

// The expected identity of desc source `index` from ss_options.source_identities (none past source_identity_n).
inline FileIdentity expected_source_identity(const ss_options& o, size_t index) {
  FileIdentity id;
  if (o.source_identities && index < o.source_identity_n) {
    const ss_file_identity& e = o.source_identities[index];
    id.volume = e.volume;
    id.index = e.index;
    id.size = e.size;
  }
  return id;
}

// The read locations of a source with these weight_dirs: the primary plus each secondary directory that holds its
// stripe manifest (<file name>.stripe.json), found by a stat only (nothing is opened). 1 = read from the primary alone
// (no weight_dirs, or no manifest beside it). open_source reads a source through a stripe session exactly when this is
// above 1; dg_layout's SS_DG_DISK_QUEUE_AUTO counts the same locations before the sources are opened.
inline uint32_t stripe_locations(const std::string& path, const char* weight_dirs) {
  // Do not even canonicalise the primary on the default path.
  if (!weight_dirs || !*weight_dirs) return 1;
  const auto name = std::filesystem::u8path(path).filename().u8string() + ".stripe.json";
  uint32_t n = 1;
  for (const auto& dir : MFile::secondary_dirs(path, weight_dirs)) {
    std::error_code ec;
    if (std::filesystem::is_regular_file(std::filesystem::u8path(dir) / std::filesystem::u8path(name), ec)) ++n;
  }
  return n;
}

inline std::unique_ptr<SourceFile> open_source(const std::string& path, const ss_options& o,
                                             const FileIdentity& expected = FileIdentity()) {
  if (stripe_locations(path, o.weight_dirs) > 1) {
    MFile::Options opt;
    opt.direct = o.direct_io != 0;
    opt.drive_readers = o.drive_readers ? o.drive_readers : 4;
    opt.verify_mode = o.weight_verify;
    return checked_source(std::make_unique<MFileSource>(MFile::open(path, o.weight_dirs, opt)), expected, path);
  }
  return checked_source(std::make_unique<FileSource>(path, o.direct_io != 0), expected, path);
}

}  // namespace ts
