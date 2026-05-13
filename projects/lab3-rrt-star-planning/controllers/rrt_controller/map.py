import json
import threading
import time
from utils import *
np.random.seed(1345678) # do not remove or change

class Map:
    """Class representing a map for search algorithms.

        Features include: start location, goal location, obstacles, and path storage
        Configuration is loaded from json file supplied at object creation
        Designed to be thread-safe

        Attributes:
        width -- width of map, in mm
        height -- height of map, in mm
    """

    def __init__(self, fname, exploration_mode=False):
        self.fname = fname
        with open(fname) as configfile:
            # Load dimensions from json file
            config = json.loads(configfile.read())
            self.width = config['width']
            self.height = config['height']

            # Initially empty private data, please access through functions below
            self._start = Node(tuple(config['start']))
            self._goals = [Node(tuple(coord)) for coord in config['goals']]
            self._obstacles = []
            self._nodes = []  # node in RRT
            self._node_paths = []  # edge in RRT, stored as (id(parent), id(child), parent, child)
            self._solved = False
            self._smooth_path = []
            self._smoothed = False
            self._restarts = []

            # Read in obstacles
            for obstacle in config['obstacles']:
                self._obstacles.append([Node(tuple(coord)) for coord in obstacle])

            # For coordination with visualization
            self.lock = threading.Lock()
            self.updated = threading.Event()
            self.changes = []

            self._exploration_mode = exploration_mode
            self._explored_obstacles = [] # for part 2, keep track of obstacles the robot has explored

            # Maps id(node) -> list of child nodes
            self._children = {}

    
    def _add_edge(self, parent, child):
        """Add a directed edge to the tree (internal, call under lock)."""
        self._node_paths.append((parent, child))
        # Register in children index
        pid = id(parent)
        if pid not in self._children:
            self._children[pid] = []
        self._children[pid].append(child)

    def _remove_edge(self, parent, child):
        """Remove a directed edge from the tree (internal, call under lock).
        
        Uses identity (id) comparison so value-equal but distinct Node
        objects cannot accidentally remove the wrong edge (Fix #4).
        """
        pid, cid = id(parent), id(child)
        # Remove from _node_paths by identity
        for i, (p, c) in enumerate(self._node_paths):
            if id(p) == pid and id(c) == cid:
                self._node_paths.pop(i)
                break
        # Remove from children index
        if pid in self._children:
            self._children[pid] = [n for n in self._children[pid] if id(n) != cid]


    def is_inbound(self, node):
        """
        Check if node is in bounds of the map. 

        NOTE: the world origin (0,0) in WeBots is at the center of the world,
            not the bottom-left corner.

        Arguments:
            node -- grid coordinates

        Returns:
            bool -- True if node is in map bounds, False otherwise
        """
        # TODO: your code here:
        #####################################################
        half_width = self.width / 2
        half_height = self.height / 2

        return (-half_width <= node.x <= half_width and
                -half_height <= node.y <= half_height)
        #####################################################

    def is_collision_with_obstacles(self, line_segment):
        """Check if a line segment intersects with any obstacles.
        
        Arguments:
            line_segment -- a tuple of two nodes
        """
        obstacles = self._explored_obstacles if self._exploration_mode else self._obstacles
        line_start, line_end = line_segment
        for obstacle in obstacles:
            num_sides = len(obstacle)
            for idx in range(num_sides):
                side_start = obstacle[idx]
                side_end   = obstacle[(idx + 1) % num_sides]
                if is_intersect(line_start, line_end, side_start, side_end):
                    return True
        return False

    def is_inside_obstacles(self, node, use_all_obstacles=False):
        """
        Check if a node is inside any obstacle.

        Hint: Treat the obstacles as rectangles, padding is already done for you.
        
        Arguments:
            node -- the query node

        Return:
            bool - True if inside obstacle, False otherwise
        """
        # TODO: your code here
        #####################################################
        obstacles = self._obstacles if use_all_obstacles else (
            self._explored_obstacles if self._exploration_mode else self._obstacles
        )

        for obstacle in obstacles:
            min_x = min(corner.x for corner in obstacle)
            max_x = max(corner.x for corner in obstacle)
            min_y = min(corner.y for corner in obstacle)
            max_y = max(corner.y for corner in obstacle)

            if min_x <= node.x <= max_x and min_y <= node.y <= max_y:
                return True

        return False
        #####################################################

    def get_size(self):
        """Return the size of grid
        """
        return self.width, self.height

    def get_nodes(self):
        """Return all nodes in RRT.
        """
        return self._nodes

    def get_goals(self):
        """Return list of goals. You can assume there is only one goal.
        """
        return self._goals

    def get_restarts(self):
        return self._restarts

    def reset(self, node):
        """Reset the map by clearing the existing nodes and paths, 
           and set the new start to the node
        """
        self.set_start(node)
        self.reset_paths()
        self.add_restart()

    def add_restart(self):
        self._restarts.append(self.get_start())

    def get_num_nodes(self):
        """Return number of nodes in RRT
        """
        return len(self._nodes)

    def set_start(self, node):
        """Set the start cell

            Arguments:
            node -- grid coordinates of start cell
        """
        if self.is_inside_obstacles(node) or (not self.is_inbound(node)):
            print("start is not updated since your start is not legitimate\nplease try another one\n")
            return
        with self.lock:
            self._start = Node((node.x, node.y))
            self.updated.set()
            self.changes.append('start')

    def get_start(self):
        """Get start
        """
        return self._start

    def add_goal(self, node):
        """Add one more goal

            Arguments:
            node -- grid coordinates of goal cell
        """
        if self.is_inside_obstacles(node) or (not self.is_inbound(node)):
            print("goal is not added since your goal is not legitimate\nplease try another one\n")
            return
        with self.lock:
            self._goals.append(node)
            self.updated.set()
            self.changes.append('goals')

    def add_obstacle(self, nodes):
        """Add one more obstacles

            Arguments:
            nodes -- a list of four nodes denoting four corners of a rectangle obstacle, in clockwise order
        """
        with self.lock:
            self._obstacles.append(nodes)
            self.updated.set()
            self.changes.append('obstacles')

    def get_random_valid_node(self):
        """Get one random node which is inbound and avoids obstacles
        """
        return self._node_generator(self)

    def add_node(self, node):
        """Add one node to RRT
        """
        with self.lock:
            self._nodes.append(node)
            self._children[id(node)] = []
            self.updated.set()
            self.changes.append('nodes')

    def add_path(self, start_node, end_node):
        """Add one edge to RRT, and add the end_node to nodes. If end_node is
           the goal or close to goal mark problem as solved.

           Collision check MUST be done before calling (outside the lock).

            Arguments:
            start_node -- start node of the path
            end_node -- end node of the path
        """
        if self.is_collision_with_obstacles((start_node, end_node)):
            return
        with self.lock:
            end_node.parent = start_node
            self._nodes.append(end_node)
            self._children[id(end_node)] = []
            self._add_edge(start_node, end_node)

            for goal in self._goals:
                if end_node == goal:
                    self._solved = True
                    break
                if get_dist(goal, end_node) < 15 and (
                        not self.is_collision_with_obstacles((end_node, goal))):
                    goal.parent = end_node
                    self._nodes.append(goal)
                    self._children[id(goal)] = []
                    self._add_edge(end_node, goal)
                    self._solved = True
                    break

            self.updated.set()
            self.changes.extend(['node_paths', 'nodes'])
            if self._solved:
                self.changes.append('solved')


    def is_solved(self):
        """Return whether a solution has been found
        """
        return self._solved

    def is_solution_valid(self):
        """Check if a valid solution has been found.
        
        Includes restart-node safety check (was lost in the duplicate definition).
        """
        # Check that no restart node has ended up inside an obstacle
        for node in self.get_restarts():
            if self.is_inside_obstacles(node):
                return False
        if not self._solved:
            return False
        for goal in self._goals:
            cur = goal
            visited = set()
            while cur.parent is not None:
                if id(cur) in visited:   # cycle guard
                    return False
                visited.add(id(cur))
                cur = cur.parent
            if cur == self._start:
                return True
        return False

    def step_from_to(self, node0, node1, limit=75):
        """
        Given two nodes, return an intermediate node between node0 and node1.
        This intermediate node is <limit> distance from node0 in the direction
        of node1.  When the two nodes are already closer than limit, node1 is
        returned as a NEW copy so that the shared goal object is never aliased
        into the tree directly (Fix #5).

        Returns:
            Node -- coordinates of the intermediate node
        """
        # TODO: your code here:
        #####################################################
        dist = get_dist(node0, node1)

        if dist <= limit:
            return Node((node1.x, node1.y))

        dx = (node1.x - node0.x) / dist
        dy = (node1.y - node0.y) / dist

        return Node((node0.x + dx * limit, node0.y + dy * limit))
        #####################################################

    def node_generator(self):
        """
        Generate a random node in free space per the RRT algorithm.

        Note: you will have to bias the tree to see good results; see the
            lecture notes for how to do so.

        Returns:
            Node -- a new random node which satisfies the RRT constraints
        """
        # TODO: your code here
        #############################################################################
        if np.random.random() < 0.05:
            return self._goals[0]

        while True:
            x = np.random.uniform(-self.width / 2, self.width / 2)
            y = np.random.uniform(-self.height / 2, self.height / 2)
            rand_node = Node((x, y))

            if self.is_inbound(rand_node) and not self.is_inside_obstacles(rand_node):
                return rand_node
        ############################################################################

    def get_smooth_path(self, iterations):
        """Return a smoothed version of the current best path."""
        if self._smoothed:
            return self._smooth_path[:]
        # Compute on the fly (not cached yet)
        return self.compute_smooth_path(self.get_path(), iterations)

    def finalise_smooth_path(self, iterations):
        """Compute, cache, and signal the final smoothed path.
        
        Call this once after the RRT* loop has finished so the smoothed path
        is cached and the GUI is notified exactly once.
        """
        with self.lock:
            self._smooth_path = self.compute_smooth_path(self.get_path(), iterations)
            self._smoothed = True
            self.updated.set()
            self.changes.append('smoothed')
        return self._smooth_path[:]

    def compute_smooth_path(self, path, iterations):
            """
            Return a smoothed path given the original unsmoothed path. FUNCTION MUST BE RECURSIVE
            Check this resource for more information: https://www.geeksforgeeks.org/dsa/introduction-to-recursion-2/
            Arguments:
                path -- original unsmoothed path (List of nodes)
                iterations (int): number of iterations

            Returns:
                List of nodes representing a smoothed version of path
            """
            # TODO: please enter your code below.
            ############################################################################
            # Return a smoothed path by reducing the number of nodes in the path,
            # while maintaining collision free.
            if iterations == 0 or len(path) < 3:
                return path

            def smooth_from(path, i, iterations):
                if i >= len(path) - 2:
                    return path
                if not self.is_collision_with_obstacles((path[i], path[i + 2])):
                    new_path = path[:i + 1] + path[i + 2:]
                    return smooth_from(new_path, i, iterations - 1)
                return smooth_from(path, i + 1, iterations)

            return smooth_from(path, 0, iterations)

            return path
            ############################################################################

    def get_path(self):
        path = []
        for goal in self._goals:
            cur = goal
            while cur.parent is not None:
                path.append(cur)
                cur = cur.parent
            if cur == self._start:
                path.append(cur)
                return path[::-1]
        return []

    def reset_paths(self):
        """Reset the grid so that RRT can run again
        """
        self.clear_solved()
        self.clear_nodes()
        self.clear_node_paths()
        self.clear_smooth_path()

    def clear_smooth_path(self):
        """Clear solved state
        """
        with self.lock:
            self._smoothed = False
            self._smooth_path = []
            self.updated.set()

    def clear_solved(self):
        with self.lock:
            self._solved = False
            for goal in self._goals:
                goal.parent = None
                goal.cost   = None
            self.updated.set()
            self.changes.append('solved')

    def clear_nodes(self):
        """Clear all nodes in RRT
        """
        with self.lock:
            self._nodes = []
            self._children = {}   # reset children index alongside
            self.updated.set()
            self.changes.append('nodes')

    def clear_node_paths(self):
        """Clear all edges in RRT
        """
        with self.lock:
            self._node_paths = []
            self.updated.set()
            self.changes.append('node_paths')

    def clear_goals(self):
        """Clear all goals
        """
        with self.lock:
            self._goals = []
            self.updated.set()
            self.changes.append('goals')

    def clear_obstacles(self):
        """Clear all obstacles
        """
        with self.lock:
            self._obstacles = []
            self.updated.set()
            self.changes.append('obstacles')

    def check_new_obstacle(self, robot, vision_distance: float):
        """Check if new obstacles are observed
        """
        with self.lock:
            has_new_obstacle = False
            for obstacle in self._obstacles:
                if obstacle in self._explored_obstacles:
                    continue
                if self.distance_to_obstacle(robot, obstacle) <= vision_distance:
                    self._explored_obstacles.append(obstacle)
                    self.changes.append('obstacles')
                    self.updated.set()
                    has_new_obstacle = True
        return has_new_obstacle

    def distance_to_obstacle(self, robot, obstacle):
        """Return distance from robot to the obstacle
        """
        x, y = robot.x, robot.y
        x1, y1 = obstacle[0].x, obstacle[0].y
        x2, y2 = obstacle[2].x, obstacle[2].y
        x1, x2 = min(x1, x2), max(x1, x2)
        y1, y2 = min(y1, y2), max(y1, y2)

        distances = []
        if x1 < x < x2 and y1 < y < y2:
            return 0
        if x1 < x < x2:
            distances.append(min(abs(y - y1), abs(y - y2)))
        if y1 < y < y2:
            distances.append(min(abs(x - x1), abs(x - x2)))
        for corner in obstacle:
            bx, by = corner.x, corner.y
            distances.append(((x - bx) ** 2 + (y - by) ** 2) ** 0.5)
        return min(distances)

    # ------------------------------------------------------------------
    # RRT* specific methods
    # ------------------------------------------------------------------

    def find_near_neighbors(self, node, radius):
        """Find all nodes within a given radius of the query node.
        Arguments:
            node   -- the query node
            radius -- search radius

        Returns:
            List of nodes within radius
        """
        with self.lock:
            nodes_snapshot = list(self._nodes)

        return [n for n in nodes_snapshot if get_dist(n, node) <= radius]

    def add_path_rrt_star(self, parent_node, new_node, update_gui=True):
        """Add one edge in RRT*, updating the new node's parent and cost.
        
        Collision check MUST be performed BEFORE calling this method (outside
        the lock).  This method must not call is_collision_with_obstacles while
        holding self.lock (Fix #3 / deadlock prevention).

        Arguments:
            parent_node -- parent node
            new_node    -- child node to add
            update_gui  -- if True, signal GUI to update. Set False for batch ops.
        """
        with self.lock:
            new_node.parent = parent_node
            new_node.cost   = parent_node.cost + get_dist(parent_node, new_node)
            self._nodes.append(new_node)
            self._children[id(new_node)] = []
            self._add_edge(parent_node, new_node)

            for goal in self._goals:
                if new_node == goal:
                    self._solved = True
                    break

                if get_dist(goal, new_node) < 15 and not self.is_collision_with_obstacles((new_node, goal)):
                    if self.is_collision_with_obstacles((new_node, goal)):
                        break
                    potential_cost = new_node.cost + get_dist(new_node, goal)

                    if goal not in self._nodes:
                        # First time reaching goal
                        goal.parent = new_node
                        goal.cost   = potential_cost
                        self._nodes.append(goal)
                        self._children[id(goal)] = []
                        self._add_edge(new_node, goal)
                        self._solved = True
                        if 'best_path' not in self.changes:
                            self.changes.append('best_path')
                        update_gui = True
                        print(f"  ✓ First solution found! Initial cost: {potential_cost:.2f}")

                    elif potential_cost < goal.cost - 0.001:
                        # Better direct path to the existing goal node
                        old_cost = goal.cost
                        self._remove_edge(goal.parent, goal)
                        goal.parent = new_node
                        goal.cost   = potential_cost
                        self._add_edge(new_node, goal)
                        if 'best_path' not in self.changes:
                            self.changes.append('best_path')
                        update_gui = True
                        print(
                            f"  ✓ Improved path cost (direct connection): "
                            f"{old_cost:.2f} → {potential_cost:.2f} "
                            f"(Δ={old_cost - potential_cost:.2f})"
                        )
                    break

            if 'node_paths' not in self.changes:
                self.changes.append('node_paths')
            if 'nodes' not in self.changes:
                self.changes.append('nodes')
            if self._solved and 'solved' not in self.changes:
                self.changes.append('solved')

            if update_gui:
                self.updated.set()

    def propagate_cost_to_children(self, parent_node):
        """Iteratively update costs of all descendants after rewiring.
        
        Arguments:
            parent_node -- the node whose children need cost updates
        """
        queue = [parent_node]
        while queue:
            current = queue.pop()
            for child in self._children.get(id(current), []):
                child.cost = current.cost + get_dist(current, child)
                queue.append(child)

    def rewire(self, near_nodes, new_node):
        """Rewire the tree: route near_nodes through new_node when cheaper.

        All collision checks and rewiring happen inside the lock, matching the
        original structure.  There is only one RRT thread so there is no benefit
        to splitting collision checks outside the lock, and doing so introduced
        a TOCTOU window where a node's parent/cost could be stale by the time
        the rewire actually executed.

        Also guards against rewiring the start node (parent == None) which
        would call _remove_edge(None, node) and silently corrupt the edge list.

        Arguments:
            near_nodes -- list of nodes near new_node
            new_node   -- the newly added node

        Returns:
            int -- number of rewirings performed
        """
        rewire_count = 0
        goal_improved = False

        with self.lock:
            old_goal_cost = self._goals[0].cost if (self._solved and self._goals) else None

            for near_node in near_nodes:
                # Skip new_node's own parent (would create a cycle)
                if near_node is new_node.parent or new_node.cost is None:
                    continue
                # Never rewire the start node — it has no parent edge to remove
                if near_node.parent is None:
                    continue

                potential_cost = new_node.cost + get_dist(new_node, near_node)

                if (near_node.cost is None or potential_cost < near_node.cost - 0.001) and not self.is_collision_with_obstacles((new_node, near_node)):

                    self._remove_edge(near_node.parent, near_node)
                    near_node.parent = new_node
                    near_node.cost   = potential_cost
                    self._add_edge(new_node, near_node)

                    # Iterative BFS propagation — O(n) not O(n²), no recursion limit
                    self.propagate_cost_to_children(near_node)

                    rewire_count += 1
                    if 'node_paths' not in self.changes:
                        self.changes.append('node_paths')

            # Check whether any propagation improved the goal
            if self._solved and self._goals:
                new_goal_cost = self._goals[0].cost
                if old_goal_cost is not None and new_goal_cost < old_goal_cost - 0.001:
                    goal_improved = True
                    if 'best_path' not in self.changes:
                        self.changes.append('best_path')
                    print(
                        f"  ✓ Improved path cost (propagation): "
                        f"{old_goal_cost:.2f} → {new_goal_cost:.2f} "
                        f"(Δ={old_goal_cost - new_goal_cost:.2f})"
                    )

            self.updated.set()

        # Brief pause after improvement to let GUI render (only if improved)
        if goal_improved:
            time.sleep(0.02)

        return rewire_count

    def rewire_goal(self, new_parent, goal):
        """Rewire the goal node to have a better parent.
        
        Collision check MUST be done before calling (outside the lock).

        Arguments:
            new_parent -- the new parent node
            goal       -- the goal node
        """
        with self.lock:
            old_cost = goal.cost
            self._remove_edge(goal.parent, goal)
            goal.parent = new_parent
            goal.cost   = new_parent.cost + get_dist(new_parent, goal)
            self._add_edge(new_parent, goal)
            self.propagate_cost_to_children(goal)

            if 'node_paths' not in self.changes:
                self.changes.append('node_paths')
            if 'best_path' not in self.changes:
                self.changes.append('best_path')

            if old_cost is not None and goal.cost < old_cost:
                print(
                    f"  Improved goal connection: "
                    f"{old_cost:.2f} → {goal.cost:.2f} "
                    f"(Δ={old_cost - goal.cost:.2f})"
                )

            self.updated.set()

        time.sleep(0.02)