// SPDX-License-Identifier: GPL-3.0-or-later
// Dataset-only host for the existing Stonefish ROS bridge and native cameras.
// No asynchronous physics, actuator commands, localisation or simulated depth.
#include <array>
#include <cmath>
#include <cstring>
#include <iomanip>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>

#include "stonefish_ros2/ROS2SimulationManager.h"
#include "rosgraph_msgs/msg/clock.hpp"
#include <Stonefish/core/GraphicalSimulationApp.h>
#include <Stonefish/core/Robot.h>
#include <Stonefish/entities/SolidEntity.h>
#include <Stonefish/entities/forcefields/Atmosphere.h>
#include <Stonefish/graphics/OpenGLAtmosphere.h>
#include <Stonefish/graphics/OpenGLPipeline.h>
#include <Stonefish/graphics/OpenGLRealCamera.h>
#include <Stonefish/sensors/vision/ColorCamera.h>

namespace
{
using Capture = stonefish_ros2::srv::Respawn;

class DatasetManager : public sf::ROS2SimulationManager
{
public:
  using sf::ROS2SimulationManager::ROS2SimulationManager;
  bool publishing{false};
  std::array<bool, 2> received{false, false};
  builtin_interfaces::msg::Time stamp;
  double baseline{0.12};

  // The dataset host deliberately does not service any actuator input.
  void SimulationStepCompleted(sf::Scalar) override {}

  void ColorCameraImageReady(sf::ColorCamera * camera) override
  {
    const auto name = camera->getName();
    const int side = name == "selene/StereoLeft" ? 0 : 1;
    if (!publishing || received[side]) {
      return;
    }
    auto image = *cameraMsgPrototypes_.at(name).first;
    auto info = *cameraMsgPrototypes_.at(name).second;
    image.header.stamp = stamp;
    info.header.stamp = stamp;
    info.p[3] = side == 0 ? 0.0 : -info.p[0] * baseline;
    std::memcpy(image.data.data(), camera->getImageDataPointer(), image.data.size());
    imgPubs_.at(name).publish(image);
    std::static_pointer_cast<rclcpp::Publisher<sensor_msgs::msg::CameraInfo>>(
      pubs_.at(name + "/info"))->publish(info);
    received[side] = true;
  }
};

class DatasetApp : public sf::GraphicalSimulationApp
{
public:
  DatasetApp(
    const std::string & data, const sf::RenderSettings & settings,
    const sf::HelperSettings & helpers, DatasetManager * manager)
  : GraphicalSimulationApp("Selene stereo dataset", data, settings, helpers, manager) {}

  void Start()
  {
    autostep_ = false;
    timeStep_ = 0.05;
    setMaxPhysicsThreads(1);
    Init();
    StartSimulation();
  }

  void Render()
  {
    SDL_Event event;
    while (SDL_PollEvent(&event)) {
      if (event.type == SDL_QUIT) {
        throw std::runtime_error("Dataset window closed");
      }
    }
    getGLPipeline()->Render(getSimulationManager());
    getGLPipeline()->DrawDisplay();
    SDL_GL_SwapWindow(SDL_GL_GetCurrentWindow());
  }

  void Finish()
  {
    StopSimulation();
    CleanUp();
  }
};

template<typename V>
void WriteVector(std::ostream & out, const V & v)
{
  out << '[' << v.x() << ',' << v.y() << ',' << v.z() << ']';
}

void WriteTransform(std::ostream & out, const sf::Transform & transform)
{
  out << "{\"translation\":";
  WriteVector(out, transform.getOrigin());
  out << ",\"rotation\":[";
  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 3; ++j) {
      if (i || j) {out << ',';}
      out << transform.getBasis()[i][j];
    }
  }
  out << "]}";
}

class Host
{
public:
  Host(const rclcpp::Node::SharedPtr & node, char ** argv)
  : node_(node), manager_(std::stod(argv[3]), argv[2], node)
  {
    sf::RenderSettings settings;
    settings.windowW = std::stoi(argv[4]);
    settings.windowH = std::stoi(argv[5]);
    // Match the benchmark's minimal graphics; AO randomness is disabled.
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
    node_->declare_parameter("sun_azimuth_deg", 90.0);
    node_->declare_parameter("sun_elevation_deg", 12.0);
    node_->declare_parameter("settling_pairs", 8);
    node_->declare_parameter("exposure_compensation_ev", 0.0);
    app_ = std::make_unique<DatasetApp>(std::string(argv[1]) + "/",
        settings, helpers, &manager_);
    app_->Start();
    // Disable standard command/reset entry points in this isolated host.
    manager_.getSubscribers().clear();
    manager_.getServices().clear();
    robot_ = manager_.getRobot("selene");
    if (!robot_) {throw std::runtime_error("Only the Selene site is supported");}
    for (int side = 0; side < 2; ++side) {
      cameras_[side] = dynamic_cast<sf::ColorCamera *>(manager_.getSensor(
          side == 0 ? "selene/StereoLeft" : "selene/StereoRight"));
      if (!cameras_[side]) {throw std::runtime_error("Native Selene stereo cameras missing");}
    }
    clock_ = node_->create_publisher<rosgraph_msgs::msg::Clock>("/clock", 10);
    service_ = node_->create_service<Capture>("/selene/dataset/capture",
        [this](const Capture::Request::SharedPtr request, Capture::Response::SharedPtr response) {
          try {
            response->message = CaptureAt(*request);
            response->success = true;
          } catch (const std::exception & error) {
            manager_.publishing = false;
            response->message = error.what();
            response->success = false;
            RCLCPP_ERROR(node_->get_logger(), "Capture rejected: %s", error.what());
          }
        });
    RCLCPP_INFO(node_->get_logger(),
        "Dataset host ready; physics advances only on capture requests");
  }

  ~Host() {app_->Finish();}

private:
  void RenderPair()
  {
    for (auto * camera : cameras_) {
      camera->UpdateTransform();
      static_cast<sf::OpenGLRealCamera *>(camera->getOpenGLView())->Update();
    }
    // One non-continuous sensor per render plus a final PBO readback.
    for (int i = 0; i < 3; ++i) {app_->Render();}
  }

  std::string CaptureAt(const Capture::Request & request)
  {
    if (request.name != "selene") {throw std::runtime_error("Expected robot name selene");}
    const auto & p = request.origin.position;
    const auto & q = request.origin.orientation;
    const sf::Quaternion rotation(q.x, q.y, q.z, q.w);
    if (!std::isfinite(p.x + p.y + p.z + rotation.length2()) ||
      std::abs(rotation.length2() - 1.0) > 1e-6)
    {
      throw std::runtime_error("Invalid capture pose");
    }
    const sf::Transform requested(rotation, sf::Vector3(p.x, p.y, p.z));
    const double azimuth = node_->get_parameter("sun_azimuth_deg").as_double();
    const double elevation = node_->get_parameter("sun_elevation_deg").as_double();
    const int settling = node_->get_parameter("settling_pairs").as_int();
    const double exposure = node_->get_parameter("exposure_compensation_ev").as_double();
    if (!std::isfinite(azimuth + elevation + exposure) || std::abs(azimuth) > 180 ||
      elevation < 5 || elevation > 85 || settling < 3 || settling > 100)
    {
      throw std::runtime_error("Invalid sun/exposure/settling settings");
    }
    manager_.getAtmosphere()->SetSunPosition(azimuth, elevation);
    for (auto * camera : cameras_) {camera->setExposureCompensation(exposure);}
    manager_.publishing = false;
    for (int i = 0; i < settling; ++i) {
      // Advance exactly one benchmark camera period, then restore the requested
      // pose AND zero base velocities using the engine's public respawn API.
      robot_->Respawn(&manager_, requested);
      manager_.StepSimulation(0.05);
      robot_->Respawn(&manager_, requested);
      manager_.UpdateDrawingQueue();
      RenderPair();
    }
    const auto measured = robot_->getTransform();
    const auto left = cameras_[0]->getSensorFrame();
    const auto right = cameras_[1]->getSensorFrame();
    const auto relative = left.inverseTimes(right);
    manager_.baseline = relative.getOrigin().x();
    if (std::abs(manager_.baseline - 0.12) > 1e-5 ||
      std::abs(relative.getOrigin().y()) > 1e-5 ||
      std::abs(relative.getOrigin().z()) > 1e-5 ||
      relative.getRotation().getAngleShortestPath() > 1e-5)
    {
      throw std::runtime_error("Stereo geometry is not parallel with the required 0.12 m baseline");
    }
    manager_.stamp = rclcpp::Time(
      static_cast<int64_t>(std::llround(manager_.getSimulationTime() * 1e9)));
    rosgraph_msgs::msg::Clock clock;
    clock.clock = manager_.stamp;
    clock_->publish(clock);
    manager_.received = {false, false};
    manager_.publishing = true;
    // No physics, pose, sun, or simulation-time changes between these renders.
    // Previous PBOs were fully drained by RenderPair while publication was off.
    RenderPair();
    manager_.publishing = false;
    if (!manager_.received[0] || !manager_.received[1]) {
      throw std::runtime_error("Both native camera readbacks did not complete");
    }
    sf::Scalar yaw, pitch, roll;
    measured.getBasis().getEulerYPR(yaw, pitch, roll);
    const auto sun = manager_.getAtmosphere()->getOpenGLAtmosphere()->GetSunDirection();
    std::ostringstream out;
    out << std::setprecision(17) << "{\"capture_stamp_ns\":" <<
      rclcpp::Time(manager_.stamp).nanoseconds() << ",\"measured_xyz_m\":";
    WriteVector(out, measured.getOrigin());
    out << ",\"measured_yaw_deg\":" << yaw * 180.0 / M_PI <<
      ",\"measured_roll_deg\":" << roll * 180.0 / M_PI <<
      ",\"measured_pitch_deg\":" << pitch * 180.0 / M_PI <<
      ",\"baseline_m\":" << manager_.baseline << ",\"left_to_right_optical\":";
    WriteTransform(out, relative);
    out << ",\"base_to_left_optical\":";
    WriteTransform(out, measured.inverseTimes(left));
    out << ",\"base_to_right_optical\":";
    WriteTransform(out, measured.inverseTimes(right));
    out << ",\"sun_direction_ned\":[" << sun.x << ',' << sun.y << ',' << sun.z <<
      "],\"sun_azimuth_deg\":" << azimuth << ",\"sun_elevation_deg\":" << elevation <<
      ",\"sun_intensity_scale\":1.0,\"auto_exposure\":true," <<
      "\"exposure_compensation_ev\":" << exposure << ",\"settling_pairs\":" << settling <<
      ",\"angular_velocity_rad_s\":" << robot_->getBaseLink()->getAngularVelocity().length() <<
      ",\"world_frame\":\"world_ned\"}";
    return out.str();
  }

  rclcpp::Node::SharedPtr node_;
  DatasetManager manager_;
  std::unique_ptr<DatasetApp> app_;
  sf::Robot * robot_{};
  std::array<sf::ColorCamera *, 2> cameras_{};
  rclcpp::Publisher<rosgraph_msgs::msg::Clock>::SharedPtr clock_;
  rclcpp::Service<Capture>::SharedPtr service_;
};
}  // namespace

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);
  if (argc < 7) {return 2;}
  auto node = std::make_shared<rclcpp::Node>("vessel_dataset_simulator");
  try {
    Host host(node, argv);
    rclcpp::spin(node);
  } catch (const std::exception & error) {
    RCLCPP_ERROR(node->get_logger(), "%s", error.what());
    return 1;
  }
  rclcpp::shutdown();
  return 0;
}
