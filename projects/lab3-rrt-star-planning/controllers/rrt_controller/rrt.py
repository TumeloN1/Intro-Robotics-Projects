import time
import threading
from map import Map
from gui import *
from utils import *
from robot_sim import *


MAX_NODES = 20000
final_path = []


def RRT_star(map, gamma=None, min_nodes=800):
    """Run the RRT* algorithm on the given map.

    Arguments:
        map        -- Map instance to operate on
        stop_event -- threading.Event; set when the visualizer window closes
        gamma      -- RRT* radius constant (auto-computed if None)
        min_nodes  -- minimum nodes to add after first solution before stopping
    """
    global final_path

    start_node = map.get_start()
    start_node.cost = 0
    map.add_node(start_node)

    map_width, map_height = map.get_size()
    max_dist = np.sqrt(map_height ** 2 + map_width ** 2)

    if gamma is None:
        gamma = 2 * np.sqrt(map_width * map_height)

    min_radius = 0.2  

    print(f"Map size: {map_width} x {map_height}")
    print(f"Using gamma = {gamma:.2f}, min_radius = {min_radius:.1f}")
    print(f"Minimum nodes before stopping: {min_nodes}")

    total_rewires    = 0
    nodes_added      = 0
    first_solution_at = None

    while map.get_num_nodes() < MAX_NODES:
        
        # TODO: your code here:
        #####################################################
        # 1. Sample random node
        # 2. Find nearest node in the tree
        # 3. Steer towards random node (with max step size)
        # 4. If no collision, add new node to tree
        # 5. Rewire nearby nodes if new path through new node is better

        rand_node = map.node_generator()
        nodes_snapshot = map.get_nodes()

        if not nodes_snapshot:
            continue

        n_nodes = len(nodes_snapshot)
        radius = max(min_radius, gamma * np.sqrt(np.log(n_nodes) / n_nodes))

        best_dist = float('inf')
        nearest = None
        near_nodes = []

        for n in nodes_snapshot:
            dx = abs(n.x - rand_node.x)
            if dx >= best_dist and dx > radius:
                continue
            dy = abs(n.y - rand_node.y)
            if dy >= best_dist and dy > radius:
                continue
            d = get_dist(n, rand_node)
            if d < best_dist:
                best_dist = d
                nearest = n
            if d <= radius:
                near_nodes.append(n)

        if nearest is None:
            continue

        new_node = map.step_from_to(nearest, rand_node)

        if map.is_inbound(new_node) and not map.is_collision_with_obstacles((nearest, new_node)):

            best_parent = nearest
            best_cost = nearest.cost + get_dist(nearest, new_node)

            for near_node in near_nodes:
                if near_node.cost is None:
                    continue
                potential_cost = near_node.cost + get_dist(near_node, new_node)
                if potential_cost < best_cost and not map.is_collision_with_obstacles((near_node, new_node)):
                    best_parent = near_node
                    best_cost = potential_cost

            new_node.cost = best_cost
            map.add_path_rrt_star(best_parent, new_node)
            total_rewires += map.rewire(near_nodes, new_node)
            nodes_added += 1

        #####################################################

        if map.is_solved() and new_node.cost is not None:
            current_goal = map.get_goals()[0]
            if (get_dist(new_node, current_goal) < 15 and
                    not map.is_collision_with_obstacles((new_node, current_goal))):
                potential_goal_cost = new_node.cost + get_dist(new_node, current_goal)
                if potential_goal_cost < current_goal.cost - 0.001:
                    old_cost = current_goal.cost
                    map.rewire_goal(new_node, current_goal)
                    print(
                        f"✓ Improved path cost (direct): "
                        f"{old_cost:.2f} → {current_goal.cost:.2f}"
                    )
                    time.sleep(0.01)

        if nodes_added > 0 and nodes_added % 100 == 0:
            avg_rewires = total_rewires / nodes_added
            if map.is_solved():
                print(
                    f"Progress: {nodes_added} nodes, "
                    f"{total_rewires} rewires (avg {avg_rewires:.2f}/node), "
                    f"Best cost {map.get_goals()[0].cost:.2f}"
                )
            else:
                print(
                    f"Progress: {nodes_added} nodes, "
                    f"{total_rewires} rewires (avg {avg_rewires:.2f}/node)"
                )

        # Track first solution
        if map.is_solved() and first_solution_at is None:
            first_solution_at = nodes_added
            print(f"\nFirst solution found at {first_solution_at} nodes")
            print(f"Initial cost: {map.get_goals()[0].cost:.2f}")
            print("Continuing optimization...\n")

        if first_solution_at is not None and (nodes_added - first_solution_at) % 50 == 0:
            print(
                f"[OPTIMIZING] Node {nodes_added}, "
                f"cost {map.get_goals()[0].cost:.2f}"
            )

        if map.is_solved() and nodes_added >= min_nodes:
            print(f"\nStopping: solution found and {nodes_added} nodes reached")
            break

        # Yield CPU so GUI thread can update
        time.sleep(0.001)

    # compute the smooth path ONCE here, after optimization is complete,
    # so it reflects the final best path rather than the first one found.
    smoothed_path = map.finalise_smooth_path(10)

    if map.is_solution_valid():
        print("\nSolution found!")
        print(f"Nodes created: {map.get_num_nodes()}")
        print(f"Nodes added:   {nodes_added}")
        print(f"Total rewires: {total_rewires}")

        goal = map.get_goals()[0]
        if goal.cost is not None:
            print(f"Final path cost: {goal.cost:.2f}")

        # Force final GUI update to show best path
        with map.lock:
            if 'best_path' not in map.changes:
                map.changes.append('best_path')
            map.updated.set()

        print("\n" + "=" * 60)
        print("✓ Optimization complete! Check the GUI for the final path.")
        print("=" * 60)

        final_path = [(item.x, item.y) for item in smoothed_path]

    else:
        print("No valid solution found.")


class RobotThread(threading.Thread):
    """Thread to run robot exploration code separate from the main thread."""

    def __init__(self, robot, map, stop_event):
        threading.Thread.__init__(self, daemon=True)
        self.robot      = robot
        self.map        = map
        self.stop_event = stop_event

    def run(self):
        robot_planning_with_exploration(self.robot, self.map)
        time.sleep(5)
        self.stop_event.set()


class RRTStarThread(threading.Thread):
    """Thread to run RRT* separate from the main thread."""

    def __init__(self, map, stop_event):
        threading.Thread.__init__(self, daemon=True)
        self.map        = map
        self.stop_event = stop_event
        self.path       = []

    def run(self):
        RRT_star(map=self.map, stop_event=self.stop_event)
        # Keep the window open to show final result
        # Don't reset paths - we want to see the final solution!
        print("\nKeeping GUI window open to display final result...")
        print("Close the window or press Ctrl-C to exit.\n")
        time.sleep(10)
        self.stop_event.set()



def RRT_star_visualize(map):
    """Run RRT* with visualisation.
    """
    stop_event = threading.Event()  
    rrt_thread = RRTStarThread(map=map, stop_event=stop_event)
    visualizer = Visualizer(map, None, stop_event, False)
    rrt_thread.start()
    visualizer.start()
    return final_path


if __name__ == '__main__':
    map = Map("maps/maze1.json")
    print("Running RRT* algorithm...")
    RRT_star_visualize(map)