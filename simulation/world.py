"""Generate the standalone crowd arena."""
import xml.etree.ElementTree as ET
from pathlib import Path
import argparse
import math

from simulation.scenario import (CROSSING_CASES, CROSSING_GOAL_X, CROSSING_X,
                                 CROSSING_Y, GOAL_X, load_spec, routes, topic)


OBSTACLE_COLORS = (
    '0.94 0.31 0.08 1',
    '0.84 0.11 0.20 1',
    '0.95 0.72 0.08 1',
    '0.56 0.76 0.12 1',
    '0.10 0.53 0.23 1',
    '0.03 0.68 0.54 1',
    '0.08 0.74 0.95 1',
    '0.22 0.28 0.76 1',
    '0.49 0.23 0.73 1',
    '0.87 0.20 0.59 1',
    '0.91 0.50 0.64 1',
    '0.49 0.27 0.12 1',
)

# Each entry defines the SDF geometry and total height above its lower edge.
OBSTACLE_SHAPES = (
    ('cylinder', {'radius': '0.19', 'length': '0.35'}, 0.35),
    ('box', {'size': '0.32 0.44 0.24'}, 0.24),
    ('sphere', {'radius': '0.17'}, 0.34),
    ('capsule', {'radius': '0.15', 'length': '0.16'}, 0.46),
    ('cylinder', {'radius': '0.19', 'length': '0.60'}, 0.60),
    ('box', {'size': '0.32 0.44 0.45'}, 0.45),
    ('sphere', {'radius': '0.20'}, 0.40),
    ('capsule', {'radius': '0.15', 'length': '0.38'}, 0.68),
    ('cylinder', {'radius': '0.19', 'length': '0.90'}, 0.90),
    ('box', {'size': '0.32 0.44 0.72'}, 0.72),
    ('sphere', {'radius': '0.24'}, 0.48),
    ('capsule', {'radius': '0.15', 'length': '0.54'}, 0.84),
)


def element(parent, tag, value=None, **attributes):
    item = ET.SubElement(parent, tag, attributes)
    item.text = value
    return item


def body(parent, shape, dimensions, color):
    for kind in ('collision', 'visual'):
        part = element(parent, kind, name=kind)
        geometry = element(element(part, 'geometry'), shape)
        for key, value in dimensions.items():
            element(geometry, key, value)
        if kind == 'visual':
            material = element(part, 'material')
            element(material, 'ambient', color)
            element(material, 'diffuse', color)


def contact_sensor(link):
    sensor = element(link, 'sensor', name='landmark_contact', type='contact')
    contact = element(sensor, 'contact')
    element(contact, 'collision', 'collision')
    element(contact, 'topic', '/scenario/landmark_contacts')
    element(sensor, 'always_on', 'true')
    element(sensor, 'update_rate', '50')


def fixed_box(world, name, pose, size, color='0.76 0.76 0.76 1', landmark=False):
    model = element(world, 'model', name=name)
    element(model, 'static', 'true')
    element(model, 'pose', pose)
    link = element(model, 'link', name='body')
    body(link, 'box', {'size': size}, color)
    if landmark:
        contact_sensor(link)


def finish_line(world, goal_x):
    model = element(world, 'model', name='finish_line')
    element(model, 'static', 'true')
    element(model, 'pose', f'{goal_x} 0 0.002 0 0 0')
    link = element(model, 'link', name='checkerboard')
    tile = 0.24
    rows, columns = 3, 12
    for row in range(rows):
        for column in range(columns):
            visual = element(link, 'visual', name=f'tile_{row}_{column}')
            x = (row - (rows - 1) / 2) * tile
            y = (column - (columns - 1) / 2) * tile
            element(visual, 'pose', f'{x:.3f} {y:.3f} 0 0 0 0')
            shape = element(element(visual, 'geometry'), 'box')
            element(shape, 'size', f'{tile} {tile} 0.004')
            material = element(visual, 'material')
            color = '0.96 0.96 0.96 1' if (row + column) % 2 == 0 else '0.03 0.03 0.03 1'
            element(material, 'ambient', color)
            element(material, 'diffuse', color)


CYLINDER = ('cylinder', {'radius': '0.19', 'length': '0.60'}, 0.60)


def write_world(target, seed, fixture='crowd', crossing_case='matched', spec=None):
    root = ET.Element('sdf', version='1.9')
    world = element(root, 'world', name=fixture)
    for filename, classname in [
        ('physics', 'Physics'), ('contact', 'Contact'), ('user-commands', 'UserCommands'),
        ('scene-broadcaster', 'SceneBroadcaster'), ('sensors', 'Sensors'),
        ('imu', 'Imu'),
    ]:
        plugin = element(world, 'plugin', filename=f'gz-sim-{filename}-system',
                         name=f'gz::sim::systems::{classname}')
        if classname == 'Sensors':
            element(plugin, 'render_engine', 'ogre2')
    if fixture == 'crossing':
        fixed_box(world, 'floor', '1.9 0 -0.06 0 0 0', '7 5.6 0.12', '0.84 0.84 0.84 1')
        for label, pose, size in [
            ('north', '1.9 2.75 0.45 0 0 0', '7 0.14 0.9'),
            ('south', '1.9 -2.75 0.45 0 0 0', '7 0.14 0.9'),
            ('east', '5.35 0 0.45 0 0 0', '0.14 5.6 0.9'),
            ('west', '-1.55 0 0.45 0 0 0', '0.14 5.6 0.9'),
        ]:
            fixed_box(world, label, pose, size)
        if crossing_case == 'occluded':
            fixed_box(world, 'occlusion_screen', '1.29 0.62 0.30 0 0 0',
                      '0.30 0.40 0.60', '0.08 0.32 0.88 1', landmark=True)
        finish_line(world, CROSSING_GOAL_X)
    else:
        fixed_box(world, 'floor', '7.5 0 -0.06 0 0 0', '19 7.6 0.12', '0.84 0.84 0.84 1')
        finish_line(world, GOAL_X)
        for label, pose, size in [
            ('north', '7.5 3.75 0.45 0 0 0', '19 0.14 0.9'),
            ('south', '7.5 -3.75 0.45 0 0 0', '19 0.14 0.9'),
            ('east', '16.93 0 0.45 0 0 0', '0.14 7.6 0.9'),
            ('west', '-1.93 0 0.45 0 0 0', '0.14 7.6 0.9'),
        ]:
            fixed_box(world, label, pose, size)
        if spec != 'mixed6':
            fixed_box(world, 'crate', '6.7 3.05 0.25 0 0 0.3', '0.65 0.45 0.5', '0.08 0.32 0.88 1', landmark=True)
            fixed_box(world, 'low_block', '10 -3.1 0.12 0 0 -0.35', '0.55 0.5 0.24', '0.08 0.32 0.88 1', landmark=True)
    light = element(world, 'light', name='sun', type='directional')
    element(light, 'pose', '0 0 5 0 0 0')
    element(light, 'direction', '-0.4 0.1 -1')
    element(light, 'diffuse', '0.9 0.9 0.9 1')
    if fixture == 'crossing':
        moving_obstacle(world, 'crowd_obstacle_1',
                        f'{CROSSING_X} {CROSSING_Y} 0.32 0 0 0',
                        '0 1 0', -2 * CROSSING_Y - 0.04, 0.04, topic(0),
                        'cylinder', {'radius': '0.19', 'length': '0.60'}, OBSTACLE_COLORS[0])
    else:
        if spec == 'mixed6':
            from simulation.mixed_motion import add_model, positions
            for name, xy in positions(0.).items():
                add_model(world, name, xy)
            ET.indent(root)
            ET.ElementTree(root).write(target, encoding='utf-8', xml_declaration=True)
            return
        spec = load_spec(spec)
        for index, route in enumerate(routes(seed, spec)):
            shape, dimensions, height = (CYLINDER if spec.shape == 'cylinder'
                                         else OBSTACLE_SHAPES[index % len(OBSTACLE_SHAPES)])
            center_z = 0.02 + height / 2
            initial = route.offset(0.)
            dx, dy = math.sin(route.tilt), math.cos(route.tilt)
            moving_obstacle(world, f'crowd_obstacle_{index + 1}',
                            f'{route.x + dx * initial} {dy * initial} {center_z} 0 0 0',
                            f'{dx} {dy} 0', -route.amplitude - initial - 0.04,
                            route.amplitude - initial + 0.04, topic(index), shape, dimensions,
                            OBSTACLE_COLORS[index])
    ET.indent(root)
    ET.ElementTree(root).write(target, encoding='utf-8', xml_declaration=True)


def moving_obstacle(world, name, pose, direction, lower, upper, command_topic, shape, dimensions, color):
    model = element(world, 'model', name=name)
    element(model, 'pose', pose)
    link = element(model, 'link', name='body')
    element(link, 'gravity', 'false')
    body(link, shape, dimensions, color)
    contact_sensor(link)
    joint = element(model, 'joint', name='crossing_slide', type='prismatic')
    element(joint, 'parent', 'world')
    element(joint, 'child', 'body')
    axis = element(joint, 'axis')
    element(axis, 'xyz', direction)
    limit = element(axis, 'limit')
    element(limit, 'lower', str(lower))
    element(limit, 'upper', str(upper))
    plugin = element(model, 'plugin', filename='gz-sim-joint-position-controller-system',
                     name='gz::sim::systems::JointPositionController')
    element(plugin, 'joint_name', 'crossing_slide')
    element(plugin, 'topic', command_topic)
    element(plugin, 'p_gain', '30')
    element(plugin, 'd_gain', '8')
    element(plugin, 'cmd_max', '20')
    element(plugin, 'cmd_min', '-20')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('target', type=Path)
    parser.add_argument('seed', type=int)
    parser.add_argument('--fixture', choices=['crowd', 'crossing'], default='crowd')
    parser.add_argument('--crossing-case', choices=CROSSING_CASES, default='matched')
    parser.add_argument('--spec', default='', help='Crowd preset name or JSON file.')
    args = parser.parse_args()
    write_world(args.target, args.seed, args.fixture, args.crossing_case, args.spec)
