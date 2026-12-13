"""Start navigation after loading the Gazebo environment."""
import os
from pathlib import Path
import sys


if __name__ == '__main__':
    sys.dont_write_bytecode = True
    project = Path(__file__).resolve().parent
    os.environ['ROS_LOG_DIR'] = str(project / 'runs' / 'ros_logs')
    os.environ['ROS_HOME'] = str(project / 'runs' / 'ros_home')

    from dynamic_avoidance.trial import main

    raise SystemExit(main())
