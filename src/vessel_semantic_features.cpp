// Semantic keypoint selection on ORIGINAL rectified stereo pixels.
// A small C ABI lets the existing inference worker reuse RTAB-Map's actual
// detector, descriptor, sparse stereo and compression without another ROS queue.
#include <rtabmap/core/Compression.h>
#include <rtabmap/core/Features2d.h>
#include <rtabmap/core/SensorData.h>
#include <opencv2/imgproc.hpp>
#include <cmath>
#include <cstdio>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <vector>

struct FeaturePacket {
  std::vector<float> keypoints, points;
  std::vector<unsigned char> descriptors;
  int detected = 0, described = 0, metric = 0, right_rejected = 0;
};

extern "C" {
int selene_feature_threads(int threads) {
  if (threads > 0) cv::setNumThreads(threads);
  return cv::getNumThreads();
}
void * selene_extract_features(const unsigned char * left, const unsigned char * right,
    const unsigned char * left_mask, const unsigned char * right_mask, int width, int height,
    const double * camera, const double * mounting, const char * settings,
    char * error, int error_size) {
  try {
    using namespace rtabmap;
    if (width <= 0 || height <= 0 || !left || !right || !left_mask || !right_mask)
      throw std::invalid_argument("Invalid stereo buffers");
    ParametersMap params = Parameters::getDefaultParameters();
    std::istringstream stream(settings);
    for (std::string line; std::getline(stream, line);) {
      auto pos = line.find('\t');
      if (pos != std::string::npos) params[line.substr(0, pos)] = line.substr(pos + 1);
    }
    // Same Vis -> Kp mapping used by RegistrationVis, without threshold changes.
    for (const auto & key : {"MaxFeatures", "SSC", "MaxDepth", "MinDepth", "RoiRatios",
        "SubPixWinSize", "SubPixIterations", "SubPixEps", "GridRows", "GridCols"})
      params[std::string("Kp/") + key] = params.at(std::string("Vis/") + key);
    params["Kp/DetectorStrategy"] = params.at("Vis/FeatureType");
    std::unique_ptr<Feature2D> detector(Feature2D::create(params));
    cv::Mat l(height, width, CV_8UC3, const_cast<unsigned char *>(left));
    cv::Mat r(height, width, CV_8UC3, const_cast<unsigned char *>(right));
    cv::Mat lm(height, width, CV_8UC1, const_cast<unsigned char *>(left_mask));
    cv::Mat rm(height, width, CV_8UC1, const_cast<unsigned char *>(right_mask));
    cv::Mat gray_l, gray_r;
    cv::cvtColor(l, gray_l, cv::COLOR_BGR2GRAY);
    cv::cvtColor(r, gray_r, cv::COLOR_BGR2GRAY);
    cv::Mat tf(3, 4, CV_32F);
    for (int i = 0; i < 12; ++i) tf.ptr<float>()[i] = mounting[i];
    Transform transform(tf);
    StereoCameraModel model(camera[0], camera[1], camera[2], camera[3], camera[4],
                            transform, gray_l.size());
    SensorData data(gray_l, gray_r, model);
    auto result = std::make_unique<FeaturePacket>();
    auto keys = detector->generateKeypoints(gray_l, lm);
    result->detected = keys.size();
    auto descriptors = detector->generateDescriptors(gray_l, keys);
    result->described = keys.size();
    auto points = detector->generateKeypoints3D(data, keys);
    detector->filterKeypointsByDepth(keys, descriptors, points,
                                    detector->getMinDepth(), detector->getMaxDepth());
    result->metric = keys.size();
    const auto inverse = transform.inverse();
    cv::Mat kept_descriptors;
    for (size_t i = 0; i < keys.size(); ++i) {
      const auto & q = points[i];
      const double z = inverse.r31()*q.x + inverse.r32()*q.y + inverse.r33()*q.z + inverse.z();
      const double right_u = keys[i].pt.x - camera[0]*camera[4]/z;
      const int u = std::isfinite(right_u) ? std::lround(right_u) : -1;
      const int v = std::lround(keys[i].pt.y);
      // Mask the actual stereo correspondence in the RIGHT view as well.
      if (!(z > 0) || u < 0 || u >= width || v < 0 || v >= height || !rm.at<unsigned char>(v,u)) {
        ++result->right_rejected;
        continue;
      }
      const auto & k = keys[i];
      result->keypoints.insert(result->keypoints.end(),
          {k.pt.x, k.pt.y, k.size, k.angle, k.response, float(k.octave), float(k.class_id)});
      result->points.insert(result->points.end(), {q.x, q.y, q.z});
      kept_descriptors.push_back(descriptors.row(i));
    }
    if (!kept_descriptors.empty()) result->descriptors = compressData(kept_descriptors);
    return result.release();
  } catch (const std::exception & ex) {
    if (error_size > 0) std::snprintf(error, error_size, "%s", ex.what());
    return nullptr;
  }
}
int selene_feature_count(void * p) {return static_cast<FeaturePacket *>(p)->points.size()/3;}
const float * selene_feature_keypoints(void * p) {return static_cast<FeaturePacket *>(p)->keypoints.data();}
const float * selene_feature_points(void * p) {return static_cast<FeaturePacket *>(p)->points.data();}
const unsigned char * selene_feature_descriptors(void * p) {return static_cast<FeaturePacket *>(p)->descriptors.data();}
int selene_feature_descriptor_size(void * p) {return static_cast<FeaturePacket *>(p)->descriptors.size();}
void selene_feature_counts(void * p, int * counts) {
  auto & r = *static_cast<FeaturePacket *>(p);
  counts[0]=r.detected; counts[1]=r.described; counts[2]=r.metric; counts[3]=r.right_rejected;
}
void selene_feature_free(void * p) {delete static_cast<FeaturePacket *>(p);}
}
