cmake_minimum_required(VERSION 3.16)
project(crowd_dwb)

find_package(ament_cmake REQUIRED)
find_package(dwb_core REQUIRED)
find_package(pluginlib REQUIRED)
find_package(std_msgs REQUIRED)
find_package(rosidl_default_generators REQUIRED)

rosidl_generate_interfaces(${PROJECT_NAME}
  "msg/Track.msg"
  "msg/TrackArray.msg"
  "msg/TrajectoryCheck.msg"
  DEPENDENCIES std_msgs)

add_library(predictive_critic SHARED src/predictive_critic.cpp)
target_compile_features(predictive_critic PUBLIC cxx_std_17)
ament_target_dependencies(predictive_critic dwb_core pluginlib)
rosidl_get_typesupport_target(cpp_typesupport ${PROJECT_NAME} rosidl_typesupport_cpp)
target_link_libraries(predictive_critic "${cpp_typesupport}")
pluginlib_export_plugin_description_file(dwb_core critics.xml)
install(TARGETS predictive_critic LIBRARY DESTINATION lib)
ament_export_dependencies(rosidl_default_runtime)
if(BUILD_TESTING)
  enable_testing()
  add_executable(predictive_math_test test/prediction_test.cpp)
  target_compile_features(predictive_math_test PRIVATE cxx_std_17)
  target_include_directories(predictive_math_test PRIVATE src)
  add_test(NAME predictive_math_test COMMAND predictive_math_test)
endif()
ament_package()
