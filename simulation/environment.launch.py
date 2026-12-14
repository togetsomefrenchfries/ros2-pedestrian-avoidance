"""Run the stock Burger from its wheel, lidar and velocity interfaces."""
import sys
from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (AppendEnvironmentVariable, DeclareLaunchArgument,
                            EmitEvent, ExecuteProcess, GroupAction, IncludeLaunchDescription,
                            OpaqueFunction, RegisterEventHandler, SetEnvironmentVariable)
from launch.conditions import IfCondition, UnlessCondition
from launch.event_handlers import OnProcessExit
from launch.events import Shutdown
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import EqualsSubstitution, LaunchConfiguration
from launch_ros.actions import Node, SetRemap


def generate_launch_description():
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root))
    from simulation.scenario import CROSSING_CASES, load_spec, topic

    turtlebot = Path(get_package_share_directory('turtlebot3_gazebo'))
    gz_launch = Path(get_package_share_directory('ros_gz_sim')) / 'launch' / 'gz_sim.launch.py'
    seed = LaunchConfiguration('seed')
    fixture = LaunchConfiguration('fixture')
    crossing_case = LaunchConfiguration('crossing_case')
    imu_odom = IfCondition(LaunchConfiguration('imu_odom'))
    realistic = IfCondition(EqualsSubstitution(LaunchConfiguration('sensor_profile'), 'realistic'))
    bridge = turtlebot / 'params' / 'turtlebot3_burger_bridge.yaml'

    def contact_bridge(context):
        spec = LaunchConfiguration('crowd_spec').perform(context)
        count = (1 if fixture.perform(context) == 'crossing' else
                 0 if spec == 'mixed6' else load_spec(spec).count)
        return [Node(package='ros_gz_bridge', executable='parameter_bridge',
                     arguments=[f'{topic(i)}@std_msgs/msg/Float64]gz.msgs.Double'
                                for i in range(count)]
                     + ['/scenario/landmark_contacts@ros_gz_interfaces/msg/Contacts[gz.msgs.Contacts'])]
    reset_monitor = ExecuteProcess(
        cmd=['python3', '-m', 'simulation.reset_monitor', '--reset-file',
             [LaunchConfiguration('run_dir'), '/collision.txt']],
        cwd=str(root), output='screen')
    obstacle_motion = ExecuteProcess(
        cmd=['python3', '-m', 'simulation.scenario',
             '--seed', seed, '--fixture', fixture, '--crossing-case', crossing_case,
             '--spec', LaunchConfiguration('crowd_spec')],
        cwd=str(root), output='screen')
    mixed_referee = ExecuteProcess(
        cmd=['python3', '-m', 'evaluation.mixed_truth', '--output', LaunchConfiguration('run_dir')],
        cwd=str(root), output='screen',
        condition=IfCondition(EqualsSubstitution(LaunchConfiguration('crowd_spec'), 'mixed6')))
    return LaunchDescription([
        DeclareLaunchArgument('gui', default_value='true'),
        DeclareLaunchArgument('hybrid', default_value='false', choices=['false', 'true']),
        DeclareLaunchArgument('supervisor', default_value='false', choices=['false', 'true'],
                              description='Route Nav2 commands through the layer-3 safety supervisor.'),
        DeclareLaunchArgument('imu_odom', default_value='false', choices=['false', 'true']),
        DeclareLaunchArgument('use_ekf', default_value='false', choices=['false', 'true']),
        DeclareLaunchArgument('ekf_model', default_value='fixed', choices=['fixed', 'growing', 'gyro']),
        DeclareLaunchArgument('sensor_profile', default_value='ideal', choices=['ideal', 'realistic']),
        DeclareLaunchArgument('sensor_seed', default_value='7'),
        DeclareLaunchArgument('robot_sdf', default_value=str(
            turtlebot / 'models' / 'turtlebot3_burger' / 'model.sdf')),
        DeclareLaunchArgument('controller_file', default_value=str(root / 'nav2/controller.yaml')),
        DeclareLaunchArgument('run_dir'),
        DeclareLaunchArgument('seed', default_value='7'),
        DeclareLaunchArgument('fixture', default_value='crowd', choices=['crowd', 'crossing']),
        DeclareLaunchArgument('crossing_case', default_value='matched', choices=list(CROSSING_CASES)),
        DeclareLaunchArgument('crowd_spec', default_value='',
                              description='Crowd preset name or JSON file; empty is the 12-obstacle room.'),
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
        # Same as turtlebot3_gazebo spawn_turtlebot3.launch.py, but with a
        # selectable model file for the sensor error profile.
        Node(package='ros_gz_sim', executable='create', output='screen',
             arguments=['-name', 'burger', '-file', LaunchConfiguration('robot_sdf'),
                        '-x', '0.0', '-y', '0.0', '-z', '0.01']),
        GroupAction(actions=[
            SetRemap(src='/odom', dst='/wheel/odom', condition=imu_odom),
            SetRemap(src='/tf', dst='/wheel/tf', condition=imu_odom),
            SetRemap(src='/imu', dst='/imu/sim', condition=realistic),
            Node(package='ros_gz_bridge', executable='parameter_bridge', output='screen',
                 arguments=['--ros-args', '-p', f'config_file:={bridge}']),
        ]),
        ExecuteProcess(cmd=['python3', '-m', 'simulation.imu_device',
                            '--seed', LaunchConfiguration('sensor_seed')],
                       cwd=str(root), output='screen', condition=realistic),
        ExecuteProcess(cmd=['python3', '-m', 'dynamic_avoidance.heading_odom',
                            '--ros-args', '-p', ['use_ekf:=', LaunchConfiguration('use_ekf')],
                            '-p', ['ekf_model:=', LaunchConfiguration('ekf_model')]],
                       cwd=str(root), output='screen', condition=imu_odom),
        OpaqueFunction(function=contact_bridge),
        RegisterEventHandler(OnProcessExit(target_action=reset_monitor,
            on_exit=[EmitEvent(event=Shutdown(reason='landmark reset monitor exited'))])),
        reset_monitor,
        RegisterEventHandler(OnProcessExit(target_action=mixed_referee,
            on_exit=[EmitEvent(event=Shutdown(reason='mixed collision referee exited'))])),
        mixed_referee,
        Node(package='nav2_controller', executable='controller_server', output='screen',
             parameters=[LaunchConfiguration('controller_file')],
             condition=UnlessCondition(LaunchConfiguration('supervisor'))),
        # With the supervisor, Nav2 publishes on /cmd_vel_nav and the
        # supervisor alone publishes the robot's /cmd_vel.
        Node(package='nav2_controller', executable='controller_server', output='screen',
             parameters=[LaunchConfiguration('controller_file')],
             remappings=[('cmd_vel', '/cmd_vel_nav')],
             condition=IfCondition(LaunchConfiguration('supervisor'))),
        ExecuteProcess(cmd=['python3', '-m', 'dynamic_avoidance.supervisor',
                            '--ros-args', '-p', ['hybrid:=', LaunchConfiguration('hybrid')]],
                       cwd=str(root), output='screen',
                       condition=IfCondition(LaunchConfiguration('supervisor'))),
        Node(package='nav2_lifecycle_manager', executable='lifecycle_manager',
             name='lifecycle_manager_controller', output='screen',
             parameters=[LaunchConfiguration('controller_file')]),
        RegisterEventHandler(OnProcessExit(target_action=obstacle_motion,
            on_exit=[EmitEvent(event=Shutdown(reason='obstacle motion process exited'))])),
        obstacle_motion,
    ])
