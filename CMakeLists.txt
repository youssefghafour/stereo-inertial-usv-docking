cmake_minimum_required(VERSION 3.8)
project(docking_sim)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Match the installed Stonefish build" FORCE)
endif()

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

# find dependencies
find_package(ament_cmake REQUIRED)
find_package(stonefish_ros2 REQUIRED)
find_package(Stonefish REQUIRED 1.6.0)
find_package(rclcpp REQUIRED)
find_package(rosgraph_msgs REQUIRED)
find_package(image_transport REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(std_msgs REQUIRED)
find_package(nav_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(std_srvs REQUIRED)
find_package(tf2_ros REQUIRED)
find_package(RTABMap REQUIRED)

add_library(vessel_semantic_features SHARED src/vessel_semantic_features.cpp)
target_compile_features(vessel_semantic_features PUBLIC cxx_std_17)
target_link_libraries(vessel_semantic_features rtabmap::core)
install(TARGETS vessel_semantic_features LIBRARY DESTINATION lib)

add_executable(vessel_slam_simulator src/vessel_slam_simulator.cpp)
# The existing bridge installs its handwritten headers under include/include.
find_path(STONEFISH_ROS2_BRIDGE_INCLUDE stonefish_ros2/ROS2SimulationManager.h
  HINTS ${stonefish_ros2_INCLUDE_DIRS} "${stonefish_ros2_DIR}/../../../include/include"
  REQUIRED)
target_include_directories(vessel_slam_simulator PRIVATE ${STONEFISH_ROS2_BRIDGE_INCLUDE})
find_library(STONEFISH_ROS2_BRIDGE_LIBRARY stonefish_ros2_interface
  HINTS "${stonefish_ros2_DIR}/../../../lib" REQUIRED)
target_compile_features(vessel_slam_simulator PUBLIC cxx_std_20)
target_link_libraries(vessel_slam_simulator ${STONEFISH_ROS2_BRIDGE_LIBRARY} Stonefish::Stonefish)
ament_target_dependencies(vessel_slam_simulator stonefish_ros2 rclcpp rosgraph_msgs
  image_transport sensor_msgs std_msgs nav_msgs geometry_msgs std_srvs tf2_ros)
install(TARGETS vessel_slam_simulator DESTINATION lib/${PROJECT_NAME})
add_executable(vessel_dataset_simulator src/vessel_dataset_simulator.cpp)
target_include_directories(vessel_dataset_simulator PRIVATE ${STONEFISH_ROS2_BRIDGE_INCLUDE})
target_compile_features(vessel_dataset_simulator PUBLIC cxx_std_20)
target_link_libraries(vessel_dataset_simulator ${STONEFISH_ROS2_BRIDGE_LIBRARY} Stonefish::Stonefish)
ament_target_dependencies(vessel_dataset_simulator stonefish_ros2 rclcpp rosgraph_msgs
  image_transport sensor_msgs nav_msgs geometry_msgs std_srvs tf2_ros)
install(TARGETS vessel_dataset_simulator DESTINATION lib/${PROJECT_NAME})
# Offline ROS conversion probe (no simulator/node creation).
find_package(rtabmap_conversions REQUIRED)
find_package(rtabmap_msgs REQUIRED)
find_package(cv_bridge REQUIRED)
add_executable(feature_ros_conversion tests/semantic_feature_ros_conversion.cpp)
target_compile_features(feature_ros_conversion PUBLIC cxx_std_17)
target_link_libraries(feature_ros_conversion rtabmap::core)
ament_target_dependencies(feature_ros_conversion rtabmap_conversions rtabmap_msgs rclcpp tf2_ros cv_bridge sensor_msgs)
install(TARGETS feature_ros_conversion DESTINATION lib/${PROJECT_NAME})

if(BUILD_TESTING)
  find_package(ament_lint_auto REQUIRED)
  # the following line skips the linter which checks for copyrights
  # comment the line when a copyright and license is added to all source files
  set(ament_cmake_copyright_FOUND TRUE)
  # the following line skips cpplint (only works in a git repo)
  # comment the line when this package is in a git repo and when
  # a copyright and license is added to all source files
  set(ament_cmake_cpplint_FOUND TRUE)
  ament_lint_auto_find_test_dependencies()
endif()

install(DIRECTORY data launch config DESTINATION share/${PROJECT_NAME})
file(GLOB TOOL_MODULES "${CMAKE_CURRENT_SOURCE_DIR}/tools/*.py")
install(FILES ${TOOL_MODULES} DESTINATION share/${PROJECT_NAME}/tools)
install(PROGRAMS ${TOOL_MODULES} DESTINATION lib/${PROJECT_NAME})
ament_package()
