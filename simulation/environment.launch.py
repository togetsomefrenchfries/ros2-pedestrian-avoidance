"""Run the stock Burger from its wheel, lidar and velocity interfaces."""
import sys
from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (AppendEnvironmentVariable, DeclareLaunchArgument,
                            EmitEvent, ExecuteProcess, GroupAction, IncludeLaunchDescription,
                            OpaqueFunction, RegisterEventHandler, SetEnvironmentVariable)
from launch.conditions import IfCondition
from launch.event_handlers import OnProcessExit
from launch.events import Shutdown
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node, SetRemap


def generate_launch_description():
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root))
    from simulation.scenario import CROSSING_CASES, CROWD_COUNT, topic

    turtlebot = Path(get_package_share_directory('turtlebot3_gazebo'))
    gz_launch = Path(get_package_share_directory('ros_gz_sim')) / 'launch' / 'gz_sim.launch.py'
    seed = LaunchConfiguration('seed')
    fixture = LaunchConfiguration('fixture')
    crossing_case = LaunchConfiguration('crossing_case')
    imu_odom = IfCondition(LaunchConfiguration('imu_odom'))

    def contact_bridge(context):
        count = 1 if fixture.perform(context) == 'crossing' else CROWD_COUNT
        return [Node(package='ros_gz_bridge', executable='parameter_bridge',
                     arguments=[f'{topic(i)}@std_msgs/msg/Float64]gz.msgs.Double'
                                for i in range(count)]
                     + ['/scenario/landmark_contacts@ros_gz_interfaces/msg/Contacts[gz.msgs.Contacts'])]
    reset_monitor = ExecuteProcess(
        cmd=['python3', '-m', 'simulation.reset_monitor', '--reset-file',
             [LaunchConfiguration('run_dir'), '/collision.txt']],
        cwd=str(root), output='screen')
    return LaunchDescription([
        DeclareLaunchArgument('gui', default_value='true'),
        DeclareLaunchArgument('imu_odom', default_value='false', choices=['false', 'true']),
        DeclareLaunchArgument('controller_file', default_value=str(root / 'nav2/controller.yaml')),
        DeclareLaunchArgument('run_dir'),
        DeclareLaunchArgument('seed', default_value='7'),
        DeclareLaunchArgument('fixture', default_value='crowd', choices=['crowd', 'crossing']),
        DeclareLaunchArgument('crossing_case', default_value='matched', choices=list(CROSSING_CASES)),
        SetEnvironmentVariable('TURTLEBOT3_MODEL', 'burger'),
        AppendEnvironmentVariable('GZ_SIM_RESOURCE_PATH', str(turtlebot / 'models')),
        IncludeLaunchDescription(PythonLaunchDescriptionSource(str(gz_launch)),
            launch_arguments={'gz_args': ['-r -s --headless-rendering -v 2 "',
                                         LaunchConfiguration('run_dir'), '/arena.sdf"'],
                              'on_exit_shutdown': 'true'}.items()),
        IncludeLaunchDescription(PythonLaunchDescriptionSource(str(gz_launch)),
            launch_arguments={'gz_args': '-g -v 2', 'on_exit_shutdown': 'false'}.items(),
            condition=IfCondition(LaunchConfiguration('gui'))),
        IncludeLaunchDescription(PythonLaunchDescriptionSource(
            str(turtlebot / 'launch' / 'robot_state_publisher.launch.py')),
            launch_arguments={'use_sim_time': 'true'}.items()),
        # Only remap the Burger bridge. Nav2 and the tracker still use /odom
        # and there is a single publisher of odom -> base_footprint on /tf.
        GroupAction(actions=[
            SetRemap(src='/odom', dst='/wheel/odom', condition=imu_odom),
            SetRemap(src='/tf', dst='/wheel/tf', condition=imu_odom),
            IncludeLaunchDescription(PythonLaunchDescriptionSource(
                str(turtlebot / 'launch' / 'spawn_turtlebot3.launch.py'))),
        ]),
        ExecuteProcess(cmd=['python3', '-m', 'dynamic_avoidance.heading_odom'],
                       cwd=str(root), output='screen', condition=imu_odom),
        OpaqueFunction(function=contact_bridge),
        RegisterEventHandler(OnProcessExit(target_action=reset_monitor,
            on_exit=[EmitEvent(event=Shutdown(reason='landmark reset monitor exited'))])),
        reset_monitor,
        Node(package='nav2_controller', executable='controller_server', output='screen',
             parameters=[LaunchConfiguration('controller_file')]),
        Node(package='nav2_lifecycle_manager', executable='lifecycle_manager',
             name='lifecycle_manager_controller', output='screen',
             parameters=[LaunchConfiguration('controller_file')]),
        ExecuteProcess(cmd=['python3', '-m', 'simulation.scenario',
                            '--seed', seed, '--fixture', fixture, '--crossing-case', crossing_case],
                       cwd=str(root), output='screen'),
    ])
