#include "file_reader.hpp"

#include "errors.hpp"

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include <cerrno>
#include <cstring>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

#if defined(__linux__) && defined(STRIX_TS_HAVE_IO_URING)
#include <algorithm>
#include <cstdlib>
#include <liburing.h>
#include <map>
#include <thread>

namespace ts {
namespace {
struct DriveRing {
  static constexpr unsigned depth = 32;
  static constexpr unsigned chunk = 1u << 20;
  io_uring ring{};
  bool ready = io_uring_queue_init(depth, &ring, 0) == 0;

  ~DriveRing() {
    if (ready) io_uring_queue_exit(&ring);
  }

  bool batch(int fd, char* dst, unsigned bytes, uint64_t offset) {
    if (!ready) return false;
    // A worker can switch files and staging buffers between calls. Pin only
    // for this batch and unregister after draining every CQE, including errors.
    iovec buffer{dst, bytes};
    const bool fixed_file = io_uring_register_files(&ring, &fd, 1) == 0;
    const bool fixed_buffer = io_uring_register_buffers(&ring, &buffer, 1) == 0;
    unsigned count = 0;
    for (unsigned pos = 0; pos < bytes; pos += chunk) {
      auto* sqe = io_uring_get_sqe(&ring);
      if (!sqe) break;
      unsigned len = std::min(chunk, bytes - pos);
      const int file = fixed_file ? 0 : fd;
      if (fixed_buffer) io_uring_prep_read_fixed(sqe, file, dst + pos, len, offset + pos, 0);
      else io_uring_prep_read(sqe, file, dst + pos, len, offset + pos);
      if (fixed_file) sqe->flags |= IOSQE_FIXED_FILE;
      sqe->user_data = len;
      ++count;
    }

    unsigned submitted = 0;
    while (submitted < count) {
      int rc = io_uring_submit(&ring);
      if (rc == -EINTR) continue;
      if (rc <= 0) break;
      submitted += unsigned(rc);
    }

    // Completions can arrive out of order. Drain even after a short read or
    // partial submission before letting pread or the caller reuse these pages.
    bool complete = submitted == (bytes + chunk - 1) / chunk;
    bool usable = complete, short_read = false;
    while (submitted) {
      io_uring_cqe* cqe = nullptr;
      int rc = io_uring_wait_cqes(&ring, &cqe, submitted, nullptr, nullptr);
      if (rc == -EINTR) continue;
      if (rc < 0) {
        // With a plain ring, submitted reads publish CQEs without another enter.
        usable = false;
        while (io_uring_peek_cqe(&ring, &cqe) != 0) std::this_thread::yield();
      }
      if (cqe->res < 0) usable = false;
      if (cqe->res != int(cqe->user_data)) {
        complete = false;
        if (cqe->res >= 0) short_read = true;
      }
      io_uring_cqe_seen(&ring, cqe);
      --submitted;
    }
    if (fixed_buffer && io_uring_unregister_buffers(&ring)) usable = false;
    if (fixed_file && io_uring_unregister_files(&ring)) usable = false;
    if (!usable) {
      io_uring_queue_exit(&ring);
      ready = false;
    }
    if (short_read) fail(SS_E_IO, "io_uring: short expert read");
    return complete;
  }
};

DriveRing& drive_ring(uint64_t device) {
  // Each volume pool worker can submit its chunk while peers wait for CQEs.
  // Reuse the ring on that worker without serializing an entire NVMe device.
  static thread_local std::map<uint64_t, DriveRing> rings;
  return rings[device];
}
}  // namespace

bool ring_read(uint64_t device, int fd, void* dst, uint64_t n, uint64_t offset) {
  // A single SQE provides no parallelism. Keep small reads on the reader pool.
  if (n <= DriveRing::chunk || ((uintptr_t(dst) | n | offset) & 4095)) return false;
  const char* setting = std::getenv("STRIX_TS_IO_URING");
  if (setting && std::strcmp(setting, "0") == 0) return false;
  auto& drive = drive_ring(device);
  for (uint64_t pos = 0; pos < n;) {
    unsigned bytes = unsigned(std::min<uint64_t>(n - pos, DriveRing::depth * DriveRing::chunk));
    if (!drive.batch(fd, static_cast<char*>(dst) + pos, bytes, offset + pos)) return false;
    pos += bytes;
  }
  return true;
}
}  // namespace ts
#endif

namespace ts {

std::unique_ptr<File> File::buffered_view(const std::string& path, const FileIdentity& expected) {
  auto view = std::make_unique<File>(path, false);
  check_identity(view->identity(), expected, "buffered view of " + path);
  return view;
}

#if defined(_WIN32)

namespace {
std::wstring widen(const std::string& s) {
  if (s.empty()) return std::wstring();
  int n = MultiByteToWideChar(CP_UTF8, 0, s.data(), int(s.size()), nullptr, 0);
  std::wstring w(size_t(n), L'\0');
  MultiByteToWideChar(CP_UTF8, 0, s.data(), int(s.size()), &w[0], n);
  return w;
}
}  // namespace

File::File(const std::string& path, bool direct) : path_(path), dirs_(std::make_unique<BoundDir>(path)) {
  DWORD flags = FILE_ATTRIBUTE_NORMAL | (direct ? FILE_FLAG_NO_BUFFERING : FILE_FLAG_SEQUENTIAL_SCAN);
  HANDLE h = static_cast<HANDLE>(dirs_->open_leaf(GENERIC_READ, FILE_SHARE_READ, flags));
  if (h == INVALID_HANDLE_VALUE && direct) {
    h = static_cast<HANDLE>(dirs_->open_leaf(GENERIC_READ, FILE_SHARE_READ, FILE_ATTRIBUTE_NORMAL));
    direct = false;
  }
  require(h != INVALID_HANDLE_VALUE, SS_E_IO, "open " + path + ": error " + std::to_string(GetLastError()));
  try {
    dirs_->check_leaf(h);
  } catch (...) {
    CloseHandle(h);
    throw;
  }
  LARGE_INTEGER sz;
  if (!GetFileSizeEx(h, &sz)) {
    CloseHandle(h);
    fail(SS_E_IO, "size of " + path + ": error " + std::to_string(GetLastError()));
  }
  h_ = h;
  direct_ = direct;
  size_ = uint64_t(sz.QuadPart);
}

File::~File() {
  if (h_) CloseHandle(static_cast<HANDLE>(h_));
}

FileIdentity File::identity() const { return identity_of_handle(h_, path_); }

uint64_t File::pread(void* dst, uint64_t n, uint64_t offset) const {
  uint64_t done = 0;
  char* p = static_cast<char*>(dst);
  while (done < n) {
    DWORD want = DWORD(n - done > (1u << 30) ? (1u << 30) : n - done);
    OVERLAPPED ov{};
    uint64_t off = offset + done;
    ov.Offset = DWORD(off & 0xFFFFFFFFu);
    ov.OffsetHigh = DWORD(off >> 32);
    DWORD got = 0;
    if (!ReadFile(static_cast<HANDLE>(h_), p + done, want, &got, &ov)) {
      DWORD e = GetLastError();
      if (e == ERROR_HANDLE_EOF) break;
      fail(SS_E_IO, "read " + path_ + " at " + std::to_string(off) + ": error " + std::to_string(e));
    }
    done += got;
    if (got < want) break;  // end of file (an unbuffered read past it would fail on the unaligned offset)
  }
  return done;
}

#else

File::File(const std::string& path, bool direct) : path_(path), dirs_(std::make_unique<BoundDir>(path)) {
  int fd = -1;
  if (direct) {
    fd = dirs_->open_leaf(O_RDONLY | O_DIRECT | O_NONBLOCK);
    if (fd < 0 && (errno == EINVAL || errno == EOPNOTSUPP)) direct = false;
    else if (fd < 0) fail(SS_E_IO, "open " + path + ": " + std::strerror(errno));
  }
  if (fd < 0) {
    fd = dirs_->open_leaf(O_RDONLY | O_NONBLOCK);
    require(fd >= 0, SS_E_IO, "open " + path + ": " + std::strerror(errno));
#if defined(POSIX_FADV_RANDOM)
    posix_fadvise(fd, 0, 0, POSIX_FADV_RANDOM);
#endif
  }
  try {
    dirs_->check_leaf(fd);
  } catch (...) {
    ::close(fd);
    throw;
  }
  struct stat st;
  if (fstat(fd, &st) != 0) {
    ::close(fd);
    fail(SS_E_IO, "stat " + path + ": " + std::strerror(errno));
  }
#ifdef __linux__
  device_ = uint64_t(st.st_dev);
#endif
  fd_ = fd;
  direct_ = direct;
  size_ = uint64_t(st.st_size);
}

File::~File() {
  if (fd_ >= 0) ::close(fd_);
}

FileIdentity File::identity() const { return identity_of_fd(fd_, path_); }

uint64_t File::pread(void* dst, uint64_t n, uint64_t offset) const {
  uint64_t done = 0;
  char* p = static_cast<char*>(dst);
#if defined(__linux__) && defined(STRIX_TS_HAVE_IO_URING)
  // Aligned tail reads may legally extend beyond EOF. Only full spans
  // have the ring's strict exact-completion contract.
  if (direct_ && offset <= size_ && n <= size_ - offset && ring_read(device_, fd_, dst, n, offset)) return n;
#endif
  while (done < n) {
    size_t want = size_t(n - done > (uint64_t(1) << 30) ? (uint64_t(1) << 30) : n - done);
    ssize_t got = ::pread(fd_, p + done, want, off_t(offset + done));
    if (got < 0) {
      if (errno == EINTR) continue;
      fail(SS_E_IO, "read " + path_ + " at " + std::to_string(offset + done) + ": " + std::strerror(errno));
    }
    done += uint64_t(got);
    if (size_t(got) < want) break;  // end of file
  }
  return done;
}

#endif

}  // namespace ts
