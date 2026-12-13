std_msgs/Header header
crowd_dwb/Track[] tracks
# Optional forward limit in the same odometry frame for a straight route.
bool staging_limit_active
float64 staging_limit_x

# Positive only during a reserved straight crossing.
float64 crossing_speed_mps
