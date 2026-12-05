// Offline regression helper: Python RGBDImage CDR -> installed ROS converter -> F2M.
// No rclcpp::init(), ROS node, transport, simulator or estimator setting changes.
#include <rtabmap_conversions/MsgConversion.h>
#include <rtabmap/core/Compression.h>
#include <rtabmap/core/Odometry.h>
#include <rtabmap/core/OdometryInfo.h>
#include <rtabmap/core/SensorData.h>
#include <rtabmap/utilite/ULogger.h>
#include <rclcpp/serialization.hpp>
#include <tf2_ros/buffer.h>
#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iostream>
#include <memory>

rtabmap::SensorData convert(const std::string & packet, const std::string & mounting,
                            const std::string & output = "", int id = 1) {
  std::ifstream input(packet, std::ios::binary);
  if (!input) throw std::runtime_error("Missing packet: " + packet);
  std::vector<unsigned char> bytes((std::istreambuf_iterator<char>(input)), {});
  rclcpp::SerializedMessage serialized(bytes.size());
  auto & buffer = serialized.get_rcl_serialized_message();
  std::memcpy(buffer.buffer, bytes.data(), bytes.size()); buffer.buffer_length = bytes.size();
  auto msg = std::make_shared<rtabmap_msgs::msg::RGBDImage>();
  rclcpp::Serialization<rtabmap_msgs::msg::RGBDImage>().deserialize_message(&serialized, msg.get());
  cv::FileStorage fs(mounting, cv::FileStorage::READ); cv::Mat mount; fs["mount"] >> mount;
  mount = mount(cv::Rect(0, 0, 4, 3)).clone(); mount.convertTo(mount, CV_32F);
  rtabmap::Transform transform(mount);
  auto clock = std::make_shared<rclcpp::Clock>(RCL_ROS_TIME); tf2_ros::Buffer tf_buffer(clock);
  geometry_msgs::msg::TransformStamped tf;
  tf.header.frame_id = "base"; tf.child_frame_id = msg->rgb.header.frame_id;
  rtabmap_conversions::transformToGeometryMsg(transform, tf.transform);
  tf_buffer.setTransform(tf, "offline_test", true);
  cv_bridge::CvImageConstPtr left(new cv_bridge::CvImage(*cv_bridge::toCvCopy(msg->rgb)));
  cv_bridge::CvImageConstPtr right(new cv_bridge::CvImage(*cv_bridge::toCvCopy(msg->depth)));
  cv::Mat rgb, depth, descriptors;
  std::vector<rtabmap::CameraModel> models;
  std::vector<rtabmap::StereoCameraModel> stereo;
  std::vector<cv::KeyPoint> keys; std::vector<cv::Point3f> points;
  cv::Mat incoming = rtabmap::uncompressData(msg->descriptors);
  bool ok = rtabmap_conversions::convertRGBDMsgs({left}, {right},
      {msg->rgb_camera_info}, {msg->depth_camera_info}, "base", "",
      rclcpp::Time(msg->header.stamp), rgb, depth, models, stereo, tf_buffer, 0, true,
      {msg->key_points}, {msg->points}, {incoming}, &keys, &points, &descriptors);
  if (!ok || points.empty() || keys.size() != points.size() || int(keys.size()) != descriptors.rows)
    throw std::runtime_error("ROS conversion lost or mismatched feature arrays");
  if (!output.empty()) {
    cv::FileStorage result(output, cv::FileStorage::WRITE);
    result << "points" << cv::Mat(points).reshape(1).clone();
    result << "descriptors" << descriptors;
  }
  // Own pixel buffers after the deserialised message goes out of scope.
  if (rgb.channels() == 3) cv::cvtColor(rgb, rgb, cv::COLOR_BGR2GRAY);
  if (depth.channels() == 3) cv::cvtColor(depth, depth, cv::COLOR_BGR2GRAY);
  const double time = msg->header.stamp.sec + msg->header.stamp.nanosec*1e-9;
  rtabmap::SensorData data;
  if (stereo.size() == 1) data = rtabmap::SensorData(rgb.clone(), depth.clone(), stereo[0], id, time);
  else if (models.size() == 1) data = rtabmap::SensorData(rgb.clone(), depth.clone(), models[0], id, time);
  else throw std::runtime_error("Expected exactly one calibrated camera model");
  data.setFeatures(keys, points, descriptors);
  return data;
}

int main(int argc, char ** argv) {
  try {
    cv::setNumThreads(2);
    ULogger::setType(ULogger::kTypeConsole); ULogger::setLevel(ULogger::kWarning);
    // Recorded/synthetic stereo sequence through the same ROS conversion path.
    // This mode does not create ROS publishers or a simulator.
    if (argc == 4 && std::string(argv[1]) == "--sequence") {
      std::string dir = argv[2]; int count = std::stoi(argv[3]);
      if (count < 1) throw std::runtime_error("Empty sequence");
      rtabmap::ParametersMap params; std::ifstream settings(dir + "/params.tsv");
      std::string line;
      while (std::getline(settings, line)) {
        auto split = line.find('\t');
        if (split != std::string::npos) params[line.substr(0, split)] = line.substr(split+1);
      }
      if (params.empty()) throw std::runtime_error("No replay parameters");
      std::unique_ptr<rtabmap::Odometry> odom(rtabmap::Odometry::create(params));
      std::ofstream csv(dir + "/sequence.csv");
      csv << "frame,lost,features,matches,inliers,seconds,x,y,z,roll,pitch,yaw\n";
      for (int i=0; i<count; ++i) {
        const auto stem = dir + "/" + std::to_string(i);
        auto data = convert(stem + ".cdr", stem + "_mount.yml", "", i+1);
        rtabmap::Transform guess;
        cv::FileStorage fs(stem + "_guess.yml", cv::FileStorage::READ);
        if (fs.isOpened()) {
          cv::Mat m; fs["rotation_only_guess"] >> m;
          if (!m.empty()) {m.convertTo(m, CV_32F); guess = rtabmap::Transform(m);}
        }
        rtabmap::OdometryInfo info; auto pose = odom->process(data, guess, &info);
        float x=NAN, y=NAN, z=NAN, roll=NAN, pitch=NAN, yaw=NAN;
        if (!pose.isNull()) pose.getTranslationAndEulerAngles(x,y,z,roll,pitch,yaw);
        csv << i << ',' << pose.isNull() << ',' << info.features << ',' << info.reg.matches
            << ',' << info.reg.inliers << ',' << info.timeEstimation << ',' << x << ',' << y
            << ',' << z << ',' << roll << ',' << pitch << ',' << yaw << '\n';
      }
      return 0;
    }
    if (argc == 4) {convert(argv[1], argv[2], argv[3]); return 0;}
    if (argc != 3 || std::string(argv[1]) != "--replay") return 2;
    std::string dir = argv[2]; rtabmap::ParametersMap params;
    std::ifstream settings(dir + "/params.tsv"); std::string line;
    while (std::getline(settings, line)) {
      auto split = line.find('\t');
      if (split != std::string::npos) params[line.substr(0, split)] = line.substr(split+1);
    }
    if (params.empty()) throw std::runtime_error("No replay parameters");
    std::ofstream csv(dir + "/ros_f2m_results.csv");
    csv << "mode,frame,lost,features,matches,inliers,translation_m,rotation_deg\n";
    for (std::string mode : {"legacy_base", "optical"}) {
      std::unique_ptr<rtabmap::Odometry> odom(rtabmap::Odometry::create(params));
      for (int i=0; i<2; ++i) {
        auto data = convert(dir + "/" + mode + "_" + std::to_string(i) + ".cdr",
                            dir + "/" + std::to_string(i) + "_mount.yml", "", i+1);
        rtabmap::OdometryInfo info; auto pose = odom->process(data, &info);
        double distance = NAN, degrees = NAN;
        if (!info.transform.isNull()) {
          distance = info.transform.getNorm();
          degrees = std::acos(std::clamp((double(info.transform.r11()+info.transform.r22()+info.transform.r33())-1)/2, -1., 1.))*180/M_PI;
        }
        csv << mode << ',' << i << ',' << pose.isNull() << ',' << info.features << ','
            << info.reg.matches << ',' << info.reg.inliers << ',' << distance << ',' << degrees << '\n';
      }
    }
    return 0;
  } catch (const std::exception & e) {std::cerr << e.what() << std::endl; return 1;}
}
