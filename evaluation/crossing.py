"""Run a matched single-crossing experiment with saved sensor recordings."""
import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
from tempfile import mkdtemp

from simulation.environment_process import signal_group, stop_group
from evaluation.summarize import motion_metrics
from simulation.scenario import CROSSING_CASES, CROSSING_START_S, STOP_START_S, STOP_END_S
from simulation.world import write_world

ROOT = Path(__file__).resolve().parents[1]
BAG_TOPICS = ('/clock', '/scan', '/tf', '/tf_static', '/odom', '/crowd/tracks',
              '/crowd/reference_path', '/cmd_vel', '/scenario/trial_collision',
              '/scenario/obstacle_1/position_command')


@contextmanager
def background(command, env, log_file):
    with log_file.open('w', encoding='utf-8') as log:
        process = subprocess.Popen(command, cwd=ROOT, env=env, start_new_session=True,
                                   stdout=log, stderr=subprocess.STDOUT)
        try:
            yield process
        finally:
            if process.poll() is None:
                signal_group(process.pid, signal.SIGINT)
                try:
                    process.wait(timeout=8.)
                except subprocess.TimeoutExpired:
                    pass
            stop_group(process.pid)
            process.wait()


def run_mode(folder, mode, seed, domain, gui, case, retain_stopped=False):
    folder.mkdir()
    home = folder / 'ros_home'
    log_dir = folder / 'ros_logs'
    gazebo = folder / 'gazebo'
    for directory in (home, log_dir, gazebo):
        directory.mkdir()
    env = {
        **os.environ, 'ROS_DOMAIN_ID': str(domain),
        'GZ_PARTITION': f'prob_rob_{folder.parent.name}_{mode}',
        'ROS_LOG_DIR': str(log_dir), 'ROS_HOME': str(home), 'GZ_HOMEDIR': str(gazebo),
    }
    if gui:
        env.setdefault('LIBGL_ALWAYS_SOFTWARE', '1')
    write_world(folder / 'arena.sdf', seed, 'crossing', case)
    topics = (*BAG_TOPICS, '/crowd/dynamics') if mode != 'reactive' else BAG_TOPICS
    bag = ['ros2', 'bag', 'record', '--use-sim-time', '-s', 'sqlite3',
           '-o', str(folder / 'bag'), '--topics', *topics]
    launch = ['ros2', 'launch', str(ROOT / 'simulation' / 'environment.launch.py'),
              f'run_dir:={folder}', f'gui:={str(gui).lower()}', f'seed:={seed}', 'fixture:=crossing',
              f'crossing_case:={case}']
    wall_timeout = False
    with background(bag, env, folder / 'bag.log') as recorder:
        with background(launch, env, folder / 'environment.log'):
            try:
                subprocess.run([sys.executable, 'planner.py', '--mode', mode,
                                '--route', 'crossing', '--output', str(folder / 'trial'),
                                *(['--retain-stopped'] if retain_stopped else [])],
                               cwd=ROOT, env=env, timeout=145., check=False)
            except subprocess.TimeoutExpired:
                wall_timeout = True
                print(f'{mode}: wall-time limit reached', flush=True)
        recording_ok = recorder.poll() is None

    result_path = folder / 'trial' / 'result.json'
    if result_path.is_file():
        result = json.loads(result_path.read_text())
    else:
        result = {'outcome': 'wall_timeout' if wall_timeout else 'incomplete'}
    result['bag_saved'] = recording_ok and (folder / 'bag' / 'metadata.yaml').is_file()
    samples = folder / 'trial' / 'trial.csv'
    if samples.is_file():
        result['motion'] = motion_metrics(samples)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, default=7)
    parser.add_argument('--domain', type=int, default=84, help='Use a free ROS domain for the pair.')
    parser.add_argument('--gui', action='store_true', help='Open a Gazebo window for each trial.')
    parser.add_argument('--case', choices=CROSSING_CASES, default='matched')
    parser.add_argument('--with-fixed', action='store_true',
                        help='Also run predictive DWB with zero uncertainty allowance.')
    parser.add_argument('--retain-stopped', action='store_true',
                        help='Retain formerly moving tracks for prediction during stops.')
    args = parser.parse_args()
    runs = ROOT / 'runs'
    runs.mkdir(exist_ok=True)
    modes = ('reactive', 'fixed', 'predictive') if args.with_fixed else ('reactive', 'predictive')
    folder = Path(mkdtemp(prefix='crossing-trio-' if args.with_fixed else 'crossing-pair-', dir=runs))
    shutil.copyfile(ROOT / 'nav2' / 'controller.yaml', folder / 'controller.yaml')
    print(f'Crossing experiment: {folder}', flush=True)
    results = {'seed': args.seed, 'case': args.case, 'motion_start_sim_s': CROSSING_CASES[args.case],
               'requested_start_sim_s': CROSSING_START_S, 'gui': args.gui}
    results['modes'] = modes
    results['retain_stopped'] = args.retain_stopped
    if args.case == 'stop':
        results['command_hold_sim_s'] = [STOP_START_S, STOP_END_S]
    for mode in modes:
        results[mode] = run_mode(folder / mode, mode, args.seed, args.domain, args.gui,
                                 args.case, args.retain_stopped)
        print(f'{mode}: {results[mode]}', flush=True)
    starts = [results[mode].get('start_sim_s') for mode in modes]
    results['matched_start'] = all(start is not None for start in starts) and max(starts) - min(starts) <= 0.11
    (folder / 'comparison.json').write_text(json.dumps(results, indent=2) + '\n', encoding='utf-8')
    print(f'Comparison: {folder / "comparison.json"}', flush=True)
    valid = all(results[mode]['bag_saved'] and results[mode]['outcome'] in ('goal', 'collision', 'nav2_incomplete', 'timeout')
                for mode in modes)
    return 0 if results['matched_start'] and valid else 1


if __name__ == '__main__':
    raise SystemExit(main())
