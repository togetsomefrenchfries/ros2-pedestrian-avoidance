uint32 id
float64 x
float64 y
float64 vx
float64 vy
float64 radius
float64 seconds_since_seen
# Row-major covariance for [x, y, vx, vy] at TrackArray.header.stamp.
float64[16] covariance
# White-acceleration spectral density (m²/s³) for growing the forecast
# covariance. Zero means unset and selects the CV fallback (0.02 m²/s³).
float64 process_noise
# IMM mode probabilities: stationary, uniform, maneuver. All zero for
# single-model tracks.
float64[3] mode_probability
