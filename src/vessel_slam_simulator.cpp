// Simulation-time frontend for the existing Stonefish ROS integration.
// Uses the same scene, physics, renderer and ROS interfaces as selene_site.
#include <chrono>
#include <cmath>
#include <atomic>
#include <condition_variable>
#include <cstring>
#include <memory>
#include <map>
#include <mutex>
#include <set>
#include <sstream>
#include <thread>
#include <vector>
#include <array>
#include "vessel_timing_trace.hpp"

#include <rclcpp/rclcpp.hpp>
#include <rosgraph_msgs/msg/clock.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <std_msgs/msg/string.hpp>
#include <Stonefish/sensors/vision/ColorCamera.h>
#include <Stonefish/graphics/IMGUI.h>
#include <Stonefish/graphics/OpenGLContent.h>
#include <Stonefish/graphics/OpenGLPipeline.h>
#include <Stonefish/graphics/OpenGLState.h>
#include <Stonefish/graphics/OpenGLTrackball.h>
#include <stonefish_ros2/ROS2GraphicalSimulationApp.h>
#include <stonefish_ros2/ROS2SimulationManager.h>

class SlamSimulationManager : public sf::ROS2SimulationManager
{
public:
    // Guarded by the application's snapshot mutex. The renderer services one
    // camera per tick; hold the scene/camera poses until BOTH PBOs return.
  int64_t snapshot_ns = 0;
  int64_t readback_ns = 0;
  std::set<std::string> delivered;
  std::map<std::string, uint64_t> published_images;
  uint64_t snapshots_admitted = 0;

  bool StereoEnabled()
  {
    for (const auto & entry : cameraMsgPrototypes_) {
      auto * sensor = getSensor(entry.first);
      if (sensor != nullptr && sensor->isEnabled()) { return true; }
    }
    return false;
  }

  SlamSimulationManager(
    sf::Scalar rate, const std::string & scene,
    const std::shared_ptr<rclcpp::Node> & node)
  : ROS2SimulationManager(rate, scene, node)
  {
    clock_ = node->create_publisher<rosgraph_msgs::msg::Clock>("/clock", 10);
  }

    // Physics pacing must never wait on the /clock it produces. The epoch offset
    // is retained so existing physics-stamped IMU/odometry share this timeline.
  uint64_t getSimulationClock() const override
  {
    const auto elapsed = std::chrono::duration_cast<std::chrono::microseconds>(
      std::chrono::steady_clock::now() - pacing_start_).count();
    return pacing_epoch_us_ + static_cast<uint64_t>(
      static_cast<double>(elapsed) * getRealtimeFactor());
  }

  void SimulationClockSleep(uint64_t us) override
  {
    std::this_thread::sleep_for(std::chrono::microseconds(
      static_cast<uint64_t>(std::ceil(static_cast<double>(us) / getRealtimeFactor()))));
  }

  // Preserve the original epoch at every factor; only elapsed time is scaled.
  const std::chrono::steady_clock::time_point pacing_start_ = std::chrono::steady_clock::now();
  const uint64_t pacing_epoch_us_ = std::chrono::duration_cast<std::chrono::microseconds>(
    std::chrono::system_clock::now().time_since_epoch()).count();

  void SimulationStepCompleted(sf::Scalar dt) override
  {
    rosgraph_msgs::msg::Clock msg;
    msg.clock = rclcpp::Time(static_cast<int64_t>(getSimulationTime(true) * 1e9));
    clock_->publish(msg);
    ROS2SimulationManager::SimulationStepCompleted(dt);
  }

  void ColorCameraImageReady(sf::ColorCamera * cam) override
  {
        // PBO data belongs to the preceding render tick, not readback time.
        // Both images observe the same held geometry and camera-pose snapshot.
        // Water/lighting shaders still animate; they are excluded from features.
    if (readback_ns == 0 || readback_ns != snapshot_ns ||
      !delivered.insert(cam->getName()).second)
    {
      return;
    }
    const auto publish_begin = selene_profile::mono_ns();
    auto img = cameraMsgPrototypes_.at(cam->getName()).first;
    img->header.stamp = rclcpp::Time(readback_ns);
    std::memcpy(img->data.data(), cam->getImageDataPointer(), img->step * img->height);
    auto info = cameraMsgPrototypes_.at(cam->getName()).second;
    info->header.stamp = img->header.stamp;
    imgPubs_.at(cam->getName()).publish(img);
    std::static_pointer_cast<rclcpp::Publisher<sensor_msgs::msg::CameraInfo>>(
            pubs_.at(cam->getName() + "/info"))->publish(*info);
    ++published_images[cam->getName()];
    selene_profile::trace().add("native_publish", int64_t(getSimulationTime(true)*1e9),
      readback_ns, selene_profile::mono_ns()-publish_begin, -1, -1, -1, 1,
      cam->getName().find("Left") != std::string::npos ? 0 : 1);
  }

private:
  rclcpp::Publisher<rosgraph_msgs::msg::Clock>::SharedPtr clock_;
};

// Adapt the existing bridge's queue update/tick scheduling without changing its
// source or the scene. Physics and IMU continue at 100 Hz. A new stereo snapshot
// is admitted at most every 50 ms (the benchmark camera period).
class SlamGraphicalApp : public sf::ROS2GraphicalSimulationApp
{
public:
  using ROS2GraphicalSimulationApp::ROS2GraphicalSimulationApp;

  void EnablePresentation(const std::shared_ptr<rclcpp::Node> & node)
  {
    presentation_ = true;
    node_ = node;
    image_sub_ = node->create_subscription<sensor_msgs::msg::Image>(
      "/selene/berth_approach/annotated", 1,
      [this](sensor_msgs::msg::Image::ConstSharedPtr msg) { image_ = msg; });
    text_sub_ = node->create_subscription<std_msgs::msg::String>(
      "/selene/berth_approach/presentation", 1,
      [this](std_msgs::msg::String::ConstSharedPtr msg) { presentation_text_ = msg->data; });
  }

  void PositionPresentationView(const std::vector<double> & centre)
  {
    std::unique_lock<std::mutex> lock(snapshot_mutex_);
    // Observer only: look down toward the fixed demonstration start (8,8,0).
    // This never changes onboard camera geometry or supplies controller inputs.
    auto * view = getSimulationManager()->getTrackball();
    view->MoveCenter(glm::vec3(centre.at(0), centre.at(1), centre.at(2)));
    view->Rotate(glm::angleAxis(-0.65f, glm::vec3(1.f, 0.f, 0.f)) *
      glm::angleAxis(3.14159265f, glm::vec3(0.f, 0.f, 1.f)));
    view->UpdateTransform();
    ShowHUD();
    HideConsole();
  }

  void KeyDown(SDL_Event * event) override
  {
    if (event->key.keysym.sym == SDLK_ESCAPE) {
      StopSimulation();
      Quit();
      return;
    }
    sf::GraphicalSimulationApp::KeyDown(event);
  }

  void DoHUD() override
  {
    sf::GraphicalSimulationApp::DoHUD();
    const float x = getWindowWidth() - 350.f;
    auto * gui = getGUI();
    gui->DoPanel(x - 8.f, 10.f, 346.f, 500.f);
    gui->DoLabel(x, 18.f, "SELENE AUTONOMOUS APPROACH");
    if (image_ && image_ != uploaded_image_ && image_->encoding == "bgr8" &&
      image_->width > 0 && image_->height > 0 && image_->width <= 2048 &&
      image_->height <= 2048 && image_->step == image_->width * 3 &&
      image_->data.size() == static_cast<size_t>(image_->step) * image_->height)
    {
      std::vector<uint8_t> flipped(image_->data.size());
      for (uint32_t row = 0; row < image_->height; ++row) {
        std::memcpy(flipped.data() + row * image_->step,
          image_->data.data() + (image_->height - 1 - row) * image_->step, image_->step);
      }
      if (!image_texture_) { glGenTextures(1, &image_texture_); }
      sf::OpenGLState::BindTexture(0, GL_TEXTURE_2D, image_texture_);
      glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
      glTexImage2D(GL_TEXTURE_2D, 0, GL_RGB8, image_->width, image_->height,
        0, GL_BGR, GL_UNSIGNED_BYTE, flipped.data());
      glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
      glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
      glPixelStorei(GL_UNPACK_ALIGNMENT, 4);
      sf::OpenGLState::UnbindTexture(0);
      uploaded_image_ = image_;
    }
    if (uploaded_image_) {
      getGLPipeline()->getContent()->DrawTexturedQuad(x, 40.f, 330.f,
        330.f * uploaded_image_->height / uploaded_image_->width, image_texture_);
    } else {
      gui->DoLabel(x, 60.f, "Waiting for fresh perception...");
    }
    std::istringstream lines(presentation_text_);
    std::string line;
    float y = 320.f;
    while (std::getline(lines, line) && y < 500.f) {
      gui->DoLabel(x, y, line);
      y += 18.f;
    }
  }

  void StepSimulation() override
  {
    const bool profiling = selene_profile::trace().enabled();
    const auto step_begin = profiling ? selene_profile::mono_ns() : 0;
    const auto cpu_begin = profiling ? selene_profile::cpu_ns() : 0;
    sf::SimulationApp::StepSimulation();
    auto * sim = static_cast<SlamSimulationManager *>(getSimulationManager());
    const auto sim_ns = int64_t(sim->getSimulationTime(true)*1e9);
    if (profiling) {
      selene_profile::trace().add("physics_step", sim_ns, -1,
        selene_profile::mono_ns()-step_begin, selene_profile::cpu_ns()-cpu_begin);
    }
    // The normal GUI may join the physics thread when its window closes.
    // In presentation mode physics must not wait for the GUI's render lock.
    if (presentation_) {
      ++physics_update_attempts_;
      // Advertise a pending update even when rendering owns the mutex. The
      // next GUI tick yields it to physics instead of repeatedly winning it.
      snapshot_waiting_ = true;
      const auto lock_begin = profiling ? selene_profile::mono_ns() : 0;
      std::unique_lock<std::mutex> lock(snapshot_mutex_, std::try_to_lock);
      const auto lock_end = profiling ? selene_profile::mono_ns() : 0;
      if (lock.owns_lock()) {
        UpdateStereoSnapshot();
        snapshot_waiting_ = false;
        snapshot_ready_.notify_one();
      } else {
        ++physics_render_lock_misses_;
      }
      const bool acquired = lock.owns_lock();
      const auto release = profiling ? selene_profile::mono_ns() : 0;
      if (acquired) { lock.unlock(); }
      if (profiling) {
        selene_profile::trace().add("physics_try_lock", sim_ns, -1, release-lock_begin,
          -1, lock_end-lock_begin, acquired ? release-lock_end : 0, acquired, 0);
      }
      return;
    }
    snapshot_waiting_ = true;
    const auto lock_begin = profiling ? selene_profile::mono_ns() : 0;
    std::unique_lock<std::mutex> lock(snapshot_mutex_);
    const auto lock_end = profiling ? selene_profile::mono_ns() : 0;
    UpdateStereoSnapshot();
    snapshot_waiting_ = false;
    snapshot_ready_.notify_one();
    lock.unlock();
    if (profiling) {
      selene_profile::trace().add("physics_lock", sim_ns, -1, -1,
        -1, lock_end-lock_begin, selene_profile::mono_ns()-lock_end, 1);
    }
  }

  void UpdateStereoSnapshot()
  {
    auto * sim = static_cast<SlamSimulationManager *>(getSimulationManager());
    const int64_t now = static_cast<int64_t>(sim->getSimulationTime(true) * 1e9);
    const bool queue_empty = getGLPipeline()->isDrawingQueueEmpty();
    if (queue_empty &&
      (!sim->StereoEnabled() || sim->snapshot_ns == 0 ||
      // Epoch-valued double seconds have sub-microsecond quantisation. Do not
      // turn a nominal 50 ms exposure period into 60 ms over round-off alone.
      (sim->delivered.size() == 2 && now - sim->snapshot_ns >= 50000000 - 1000)))
    {
      const auto begin = selene_profile::mono_ns();
      SDL_LockMutex(getGLPipeline()->getDrawingQueueMutex());
      const auto acquired = selene_profile::mono_ns();
      sim->UpdateDrawingQueue();
      sim->snapshot_ns = now;
      sim->delivered.clear();
      ++sim->snapshots_admitted;
      SDL_UnlockMutex(getGLPipeline()->getDrawingQueueMutex());
      selene_profile::trace().add("snapshot_admitted", now, now,
        selene_profile::mono_ns()-begin, -1, acquired-begin, -1, 1, 0);
    } else {
      // Reason: 1=queue occupied, 2=waiting for both readbacks, 3=period not due.
      selene_profile::trace().add("snapshot_deferred", now, sim->snapshot_ns,
        -1, -1, -1, -1, 0, !queue_empty ? 1 : sim->delivered.size()!=2 ? 2 : 3);
    }
  }

  void StereoTick()
  {
    if (presentation_) {
      const bool profiling = selene_profile::trace().enabled();
      const auto tick_begin = profiling ? selene_profile::mono_ns() : 0;
      const auto cpu_begin = profiling ? selene_profile::cpu_ns() : 0;
      std::unique_lock<std::mutex> lock(snapshot_mutex_);
      const auto lock_end = profiling ? selene_profile::mono_ns() : 0;
      // Unlike blocking the physics thread, this hand-off remains safe when
      // the GUI handles close/pause and joins that thread while holding the lock.
      snapshot_ready_.wait_for(lock, std::chrono::milliseconds(50), [this]() {
        return !snapshot_waiting_.load() || getState() != sf::SimulationState::RUNNING;
      });
      const auto handoff_end = profiling ? selene_profile::mono_ns() : 0;
      auto * sim = static_cast<SlamSimulationManager *>(getSimulationManager());
      const auto source = sim->snapshot_ns;
      sim->readback_ns = previous_render_ns_;
      // Standard Stonefish HUD, mouse orbit/pan/zoom and keyboard view controls.
      // Retain the same held stereo snapshot and readback timestamp mechanism.
      const int gpu_slot = profiling ? BeginGpuTimer(source) : -1;
      sf::ROS2GraphicalSimulationApp::Tick();
      if (gpu_slot >= 0) { glQueryCounter(gpu_ends_[gpu_slot], GL_TIMESTAMP); }
      previous_render_ns_ = sim->snapshot_ns;
      const double now = sim->getSimulationTime(true);
      if (getState() != sf::SimulationState::FINISHED && now - last_rate_log_ >= 1.0) {
        last_rate_log_ = now;
        std::ostringstream counts;
        for (const auto & item : sim->published_images) {
          counts << item.first << "=" << item.second << " ";
        }
        RCLCPP_INFO(node_->get_logger(),
          "Stereo source sim=%.6f running=%d snapshots=%lu physics_attempts=%lu "
          "render_lock_misses=%lu published=%s",
          now, getState() == sf::SimulationState::RUNNING, sim->snapshots_admitted,
          physics_update_attempts_.load(), physics_render_lock_misses_.load(), counts.str().c_str());
      }
      const auto tick_end = profiling ? selene_profile::mono_ns() : 0;
      lock.unlock();
      if (profiling) {
        selene_profile::trace().add("render_tick", int64_t(now*1e9), source,
          tick_end-tick_begin, selene_profile::cpu_ns()-cpu_begin,
          lock_end-tick_begin, tick_end-handoff_end, 1, gpu_slot,
          -1, tick_end);
        selene_profile::trace().add("render_handoff", int64_t(now*1e9), source,
          handoff_end-lock_end, -1, handoff_end-lock_end);
      }
      return;
    }
        // This capture-only frontend has no keyboard/GUI boat controls. Handle
        // closing before taking the render lock: StopSimulation joins physics.
    SDL_Event event;
    while (SDL_PollEvent(&event)) {
      if (event.type == SDL_QUIT) {
        StopSimulation();
        rclcpp::shutdown();
        return;
      }
    }
    std::unique_lock<std::mutex> lock(snapshot_mutex_);
        // Give a waiting physics queue update priority over another render.
        // Otherwise an overloaded wall timer can starve snapshots indefinitely.
    snapshot_ready_.wait(lock, [this]() {return !snapshot_waiting_.load();});
    auto * sim = static_cast<SlamSimulationManager *>(getSimulationManager());
    sim->readback_ns = previous_render_ns_;
    getGLPipeline()->Render(sim);
    getGLPipeline()->DrawDisplay();
    SDL_GL_SwapWindow(SDL_GL_GetCurrentWindow());
    previous_render_ns_ = sim->snapshot_ns;
  }

private:
  // Asynchronous query readback: never glFinish or wait for a GPU query.
  int BeginGpuTimer(int64_t source)
  {
    if (!gpu_ready_) {
      glGenQueries(gpu_queries_.size(), gpu_queries_.data());
      glGenQueries(gpu_ends_.size(), gpu_ends_.data()); gpu_ready_ = true;
    }
    for (size_t i=0; i<gpu_queries_.size(); ++i) {
      if (!gpu_pending_[i]) { continue; }
      GLint ready=0; glGetQueryObjectiv(gpu_ends_[i], GL_QUERY_RESULT_AVAILABLE, &ready);
      if (ready) {
        GLuint64 begin=0, end=0;
        glGetQueryObjectui64v(gpu_queries_[i], GL_QUERY_RESULT, &begin);
        glGetQueryObjectui64v(gpu_ends_[i], GL_QUERY_RESULT, &end);
        selene_profile::trace().add("gpu_frame", -1, gpu_sources_[i], -1, -1,
          -1, -1, 1, i, end-begin, gpu_begin_[i]);
        gpu_pending_[i]=false;
      }
    }
    for (size_t i=0; i<gpu_queries_.size(); ++i) {
      if (!gpu_pending_[i]) {
        gpu_pending_[i]=true; gpu_sources_[i]=source; gpu_begin_[i]=selene_profile::mono_ns();
        glQueryCounter(gpu_queries_[i], GL_TIMESTAMP); return i;
      }
    }
    selene_profile::trace().add("gpu_query_ring_full", -1, source, -1,-1,-1,-1,0);
    return -1;
  }
  bool gpu_ready_=false;
  std::array<GLuint,64> gpu_queries_{}, gpu_ends_{};
  std::array<bool,64> gpu_pending_{};
  std::array<int64_t,64> gpu_sources_{}, gpu_begin_{};
  bool presentation_ = false;
  std::shared_ptr<rclcpp::Node> node_;
  std::atomic<uint64_t> physics_update_attempts_{0}, physics_render_lock_misses_{0};
  double last_rate_log_ = 0.0;
  GLuint image_texture_ = 0;
  sensor_msgs::msg::Image::ConstSharedPtr image_, uploaded_image_;
  std::string presentation_text_ = "Neutral pre-arm; waiting for controller";
  rclcpp::Subscription<sensor_msgs::msg::Image>::SharedPtr image_sub_;
  rclcpp::Subscription<std_msgs::msg::String>::SharedPtr text_sub_;
  std::mutex snapshot_mutex_;
  std::condition_variable snapshot_ready_;
  std::atomic<bool> snapshot_waiting_{false};
  int64_t previous_render_ns_ = 0;
};

int main(int argc, char ** argv)
{
  (void)selene_profile::trace();
  rclcpp::init(argc, argv);
  if (argc < 7) {
    throw std::invalid_argument("Expected data scene physics_hz width height minimal");
  }
  if (std::string(argv[6]) != "minimal") {
    throw std::invalid_argument("SLAM milestone uses minimal graphics");
  }
  auto node = std::make_shared<rclcpp::Node>("stonefish_simulator");
  if (!node->get_parameter("use_sim_time").as_bool()) {
    throw std::invalid_argument("SLAM simulator requires use_sim_time=true");
  }
  sf::RenderSettings settings;
  settings.windowW = std::stoi(argv[4]);
  settings.windowH = std::stoi(argv[5]);
  settings.shadows = sf::RenderQuality::DISABLED;
  settings.ao = sf::RenderQuality::DISABLED;
  settings.atmosphere = sf::RenderQuality::LOW;
  settings.ocean = sf::RenderQuality::LOW;
  settings.aa = sf::RenderQuality::LOW;
  settings.ssr = sf::RenderQuality::DISABLED;
  sf::HelperSettings helpers;
  helpers.showFluidDynamics = false;
  helpers.showCoordSys = false;
  helpers.showBulletDebugInfo = false;
  helpers.showSensors = false;
  helpers.showActuators = false;
  helpers.showForces = false;
  auto * manager = new SlamSimulationManager(std::stod(argv[3]), argv[2], node);
  const double realtime_factor = node->declare_parameter<double>("realtime_factor", 1.0);
  if (!std::isfinite(realtime_factor) || realtime_factor <= 0.0) {
    throw std::invalid_argument("realtime_factor must be positive and finite");
  }
  manager->setRealtimeFactor(realtime_factor);
  RCLCPP_INFO(node->get_logger(), "Simulation real-time factor: %.3f", realtime_factor);
  const bool presentation = node->declare_parameter<bool>("presentation_gui", false);
  SlamGraphicalApp app(
    presentation ? "Selene autonomous approach - Stonefish" : "Selene stereo SLAM",
    std::string(argv[1]) + "/", settings, helpers, manager);
  if (presentation) { app.EnablePresentation(node); }
  app.Startup();
  if (presentation) {
    app.PositionPresentationView(node->declare_parameter<std::vector<double>>(
      "presentation_centre", std::vector<double>{2., 8.8, -0.5}));
  }
  const double rate = node->declare_parameter<double>("render_rate_hz", 60.0);
  auto timer = node->create_wall_timer(
        std::chrono::microseconds(static_cast<int64_t>(1e6 / rate)), [&app]() {app.StereoTick();});
  rclcpp::spin(node);
  if (app.getState() == sf::SimulationState::RUNNING) { app.StopSimulation(); }
  return 0;
}
