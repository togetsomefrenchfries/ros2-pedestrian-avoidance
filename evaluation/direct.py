"""Run the straight 12-obstacle trial with IMU heading and optional Gazebo markers."""
import argparse
from contextlib import ExitStack
import os
import select
import sys
from tempfile import mkdtemp
import time
from xml.etree import ElementTree as ET
from pathlib import Path

import yaml

from evaluation.aisle import record_truth
from evaluation.crossing import ROOT, background
from simulation.world import write_world


def camera_config(folder):
    vendor = Path('/opt/ros/jazzy/opt/gz_sim_vendor/share/gz')
    source = next(vendor.glob('gz-sim*/gui*/gui.config'))
    config = ET.fromstring('<root>' + source.read_text().split('?>', 1)[-1] + '</root>')
    config.find('.//camera_pose').text = '7.5 -0.07 15.6 0 1.566 1.570796'
    config.find('window/height').text = '770'
    config.find('window/width').text = '1340'
    keep = {'MinimalScene', 'GzSceneManager', 'InteractiveViewControl', 'CameraTracking',
            'MarkerManager', 'WorldControl', 'WorldStats'}
    for plugin in config.findall('plugin'):
        if plugin.get('filename') not in keep:
            config.remove(plugin)
    target = folder / 'direct.config'
    target.write_text('\n'.join(ET.tostring(item, encoding='unicode') for item in config))
    return target


def wait_for_controller(world, log):
    # The action server can be discoverable before the lifecycle transition finishes.
    deadline = time.monotonic() + 45
    with log.open() as stream:
        while world.poll() is None and time.monotonic() < deadline:
            if 'Managed nodes are active' in stream.read():
                return
            time.sleep(.1)
    raise RuntimeError(f'Nav2 did not activate. See {log}')


def run(args):
    folder = Path(mkdtemp(prefix='direct-imu-', dir=ROOT / 'runs'))
    print(folder, flush=True)
    os.environ.update(GZ_PARTITION=folder.name, ROS_DOMAIN_ID=str(args.domain))
    for key in ('ROS_HOME', 'ROS_LOG_DIR', 'GZ_HOMEDIR'):
        (folder / key).mkdir()
        os.environ[key] = str(folder / key)
    env = dict(os.environ)
    env.setdefault('LP_NUM_THREADS', '4')
    env.setdefault('OPENBLAS_NUM_THREADS', '1')
    write_world(folder / 'arena.sdf', args.seed, 'crowd')
    config = yaml.safe_load((ROOT / 'nav2/controller.yaml').read_text())
    if args.bond_timeout is not None:
        config['lifecycle_manager_controller']['ros__parameters']['bond_timeout'] = args.bond_timeout
    controller = folder / 'controller.yaml'
    controller.write_text(yaml.safe_dump(config, sort_keys=False))
    (folder / 'settings.yaml').write_text(yaml.safe_dump(dict(vars(args), imu_odom=True)))
    launch = ['ros2', 'launch', str(ROOT / 'simulation/environment.launch.py'),
              f'run_dir:={folder}', 'gui:=false', f'seed:={args.seed}', 'fixture:=crowd',
              'imu_odom:=true', f'controller_file:={controller}']
    planner = [sys.executable, 'planner.py', '--mode', 'predictive', '--route', 'direct',
               '--output', str(folder / 'trial')]
    gui = ['gz', 'sim', '-g', '--gui-config', str(camera_config(folder))]
    with (folder / 'truth.csv').open('w', buffering=1) as stream, ExitStack() as stack:
        observer = record_truth(stream)
        view = stack.enter_context(background(gui, env, folder / 'gui.log'))
        world = stack.enter_context(background(launch, env, folder / 'environment.log'))
        wait_for_controller(world, folder / 'environment.log')
        overlay = stack.enter_context(ExitStack())

        def show_kf():
            print('KF on: green now, blue +1 s, pink +2 s. Rings show 90% position contours.',
                  flush=True)
            return overlay.enter_context(background(
                [sys.executable, '-m', 'simulation.kf_view'], env, folder / 'overlay.log'))

        markers = show_kf() if args.kf else None
        plan = stack.enter_context(background(planner, env, folder / 'planner.log'))
        print('Direct route. Type k then Enter here to toggle KF markers.', flush=True)
        keyboard = True
        while plan.poll() is None and world.poll() is None and view.poll() is None:
            if markers is not None and markers.poll() is not None:
                print('KF viewer stopped. See overlay.log', flush=True)
                overlay.close()
                markers = None
            if keyboard and select.select([sys.stdin], [], [], 0)[0]:
                line = sys.stdin.readline()
                keyboard = bool(line)
                if line.strip().lower() == 'k':
                    if markers is None:
                        markers = show_kf()
                    else:
                        overlay.close()
                        markers = None
                        print('KF off', flush=True)
            time.sleep(.2)
        print((folder / 'planner.log').read_text()[-1200:], flush=True)
        return plan.poll() if plan.poll() is not None else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, default=7)
    parser.add_argument('--domain', type=int, default=93)
    parser.add_argument('--kf', action=argparse.BooleanOptionalAction, default=False,
                        help='Show KF predictions and 90%% covariance contours at startup.')
    parser.add_argument('--bond-timeout', type=float,
                        help='Override the Nav2 heartbeat timeout for this run, in seconds.')
    args = parser.parse_args()
    if args.bond_timeout is not None and not 0 < args.bond_timeout < float('inf'):
        parser.error('--bond-timeout must be positive and finite')
    return run(args)


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        raise SystemExit(130)
