"""Summarize observed navigation behavior from one or more trial CSVs."""
import argparse
import csv
import math
from pathlib import Path


def motion_metrics(path):
    with path.open(newline='') as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        return {}
    final = rows[-1]
    elapsed = [float(row['elapsed_s']) for row in rows]
    stopped = sum(end - start for start, end, row in zip(elapsed, elapsed[1:], rows)
                  if row['state'] in ('running', 'waiting') and abs(float(row['odom_speed_mps'])) < 0.02)
    distances = [float(row['nearest_lidar_return_m_from_base']) for row in rows]
    nearest = min((distance for distance in distances if math.isfinite(distance)), default=math.nan)
    return dict(mode=final['mode'], state=final['state'], last_sample_s=elapsed[-1],
                low_speed_s=round(stopped, 6), sampled_distance_m=float(final['odom_distance_m']),
                min_lidar_m=nearest if math.isfinite(nearest) else None,
                peak_moving_tracks=max(int(row['moving_tracks']) for row in rows))


def summarize(path):
    data = motion_metrics(path)
    if not data:
        return f'{path.parent.name}: no motion samples'
    nearest = data['min_lidar_m']
    lidar = 'unavailable' if nearest is None else f'{nearest:.3f} m'
    return (f"{data['mode']}: {data['state']} at sample {data['last_sample_s']:.1f} s, "
            f"odom travel {data['sampled_distance_m']:.2f} m, "
            f"low-speed time {data['low_speed_s']:.1f} s, nearest LiDAR return {lidar}, "
            f"peak moving tracks {data['peak_moving_tracks']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('csvs', nargs='+', type=Path)
    for path in parser.parse_args().csvs:
        if path.is_file():
            print(summarize(path))
        else:
            print(f'{path}: unavailable')


if __name__ == '__main__':
    main()
