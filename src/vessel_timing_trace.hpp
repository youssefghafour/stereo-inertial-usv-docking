// Optional measurement only. No ROS clocks are subtracted from steady clocks.
#pragma once
#include <chrono>
#include <cstdlib>
#include <fstream>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>
#include <atomic>
#include <sys/syscall.h>
#include <unistd.h>
#include <time.h>

namespace selene_profile {
inline int64_t mono_ns() {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(
    std::chrono::steady_clock::now().time_since_epoch()).count();
}
inline int64_t cpu_ns() {
  timespec t{}; clock_gettime(CLOCK_THREAD_CPUTIME_ID, &t);
  return int64_t(t.tv_sec)*1000000000LL+t.tv_nsec;
}
struct Row {
  const char * event;
  int64_t mono, tid, sim, source, duration, cpu, wait, hold, success, reason, gpu;
};
class Trace {
public:
  Trace() {
    const char * path = std::getenv("SELENE_RENDER_TRACE");
    if (!path || !*path) { return; }
    if (std::ifstream(path).good()) { throw std::runtime_error("Trace file already exists"); }
    file_.open(path);
    if (!file_) { throw std::runtime_error("Cannot open renderer trace"); }
    file_ << "event,mono_ns,tid,sim_ns,source_ns,duration_ns,cpu_ns,wait_ns,hold_ns,success,reason,gpu_ns\n";
    enabled_ = true;
    rows_.reserve(4096);
    writer_ = std::thread([this] {
      while (!stop_) { std::this_thread::sleep_for(std::chrono::milliseconds(250)); flush(); }
      flush();
    });
  }
  ~Trace() { stop_ = true; if (writer_.joinable()) { writer_.join(); } }
  bool enabled() const { return enabled_; }
  void add(const char * event, int64_t sim, int64_t source, int64_t duration = -1,
      int64_t cpu = -1, int64_t wait = -1, int64_t hold = -1,
      int64_t success = -1, int64_t reason = -1, int64_t gpu = -1,
      int64_t at = -1) {
    if (!enabled_) { return; }
    Row row{event, at < 0 ? mono_ns() : at, syscall(SYS_gettid), sim, source,
      duration, cpu, wait, hold, success, reason, gpu};
    std::lock_guard<std::mutex> lock(mutex_); rows_.push_back(row);
  }
private:
  void flush() {
    std::vector<Row> batch;
    { std::lock_guard<std::mutex> lock(mutex_); batch.swap(rows_); }
    for (const auto & r : batch) {
      file_ << r.event << ',' << r.mono << ',' << r.tid << ',' << r.sim << ','
        << r.source << ',' << r.duration << ',' << r.cpu << ',' << r.wait << ','
        << r.hold << ',' << r.success << ',' << r.reason << ',' << r.gpu << '\n';
    }
    file_.flush();
  }
  bool enabled_ = false;
  std::atomic<bool> stop_{false};
  std::ofstream file_;
  std::mutex mutex_;
  std::vector<Row> rows_;
  std::thread writer_;
};
inline Trace & trace() { static Trace value; return value; }
}  // namespace selene_profile
