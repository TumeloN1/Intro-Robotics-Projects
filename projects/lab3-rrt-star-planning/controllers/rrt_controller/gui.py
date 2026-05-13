import threading
import time
from tkinter import *

ROBOT_COLOR = '#DD0000'


class Visualizer():
    """Visualizer to display status of an associated Map instance
    """
    def __init__(self, map, robot, stop_event: threading.Event, exploration: bool):

        self.map = map
        self.robot = robot
        self.stop_event = stop_event
        self.running = threading.Event()
        self.exploration = exploration
        #scale the webots coordinates to the tkinter canvas
        self.scale_factor = 225

        self.shift_x = self.map.width / 2
        self.shift_y = self.map.height / 2

        self.width = self.map.width * self.scale_factor
        self.height = self.map.height * self.scale_factor

        # Track already drawn items (performance optimization)
        self.drawn_nodes = 0
        self.drawn_paths = 0

    def _scale_coord(self, coord):
        if hasattr(coord, "x"):
            x, y = coord.x, coord.y
        else:
            x, y = coord

        x = (x + self.shift_x) * self.scale_factor
        y = (y + self.shift_y) * self.scale_factor
        return x, y

    def _flip_y(self, coord):
        return coord[0], self.height - 1 - coord[1]

    def draw_map(self):
        """Draw map lines
        """

        self.canvas.create_rectangle(0, 0, self.width, self.height)

    def draw_color_circle(self, coord, color, size=5, bg=False, tags=''):
        """Draw a colored circle centered at a given coord.

            Arguments:
            coord -- coordinates of circle center
            color -- desired color, hexadecimal string (e.g.: '#C0FFEE')
            size  -- diameter in pixels
            bg    -- draw circle in background, default False
            tags  -- tags to apply to circle
        """
        coord = self._flip_y(self._scale_coord(coord))
        rect = self.canvas.create_oval(
            coord[0] - size / 2,
            coord[1] - size / 2,
            coord[0] + size / 2,
            coord[1] + size / 2,
            fill=color,
            tags=tags
        )
        if bg:
            self.canvas.tag_lower(rect)

    def draw_color_poly(self, coords, color, bg=False, tags=''):
        """Draw a colored polygon at a given coord.

            Arguments:
            coords -- coordinates of vertices
            color  -- desired color, hexadecimal string (e.g.: '#C0FFEE')
            bg     -- draw polygon in background, default False
            tags   -- tags to apply to polygon
        """
        scaled = [self._flip_y(self._scale_coord(c)) for c in coords]
        rect = self.canvas.create_polygon(scaled, fill=color, tags=tags)
        if bg:
            self.canvas.tag_lower(rect)

    def draw_edge(self, start, end, color, width=1.5, tags=''):
        """Draw a directed edge segment between two coordinates.

            Arguments:
            start -- starting coordinate
            end   -- end coordinate
            color -- desired color, hexadecimal string (e.g.: '#C0FFEE')
            width -- line width
            tags  -- tags to apply to edge
        """
        start = self._flip_y(self._scale_coord(start))
        end   = self._flip_y(self._scale_coord(end))
        self.canvas.create_line(
            start[0], start[1],
            end[0],   end[1],
            fill=color,
            width=width,
            arrow=LAST,
            tags=tags
        )

    def draw_start(self):
        """Redraw start circle (green)."""
        self.canvas.delete('start')
        if self.map._start is not None:
            self.draw_color_circle(self.map._start, '#00DD00', size=15, bg=True, tags='start')

    def draw_goals(self):
        """Redraw all goal circles (blue)."""
        self.canvas.delete('goal')
        for goal in self.map._goals:
            self.draw_color_circle(goal, '#0000DD', size=15, bg=True, tags='goal')

    def draw_obstacles(self):
        """Redraw all obstacles (dark gray)."""
        self.canvas.delete('obstacle')
        if self.map._exploration_mode:
            obstacles = self.map._explored_obstacles
        else:
            obstacles = self.map._obstacles

        for obstacle in obstacles:
            self.draw_color_poly(obstacle, '#222222', bg=True, tags='obstacle')

        if self.map._exploration_mode:
            for obstacle in self.map._obstacles:
                self.draw_color_poly(obstacle, '#DDDDDD', bg=True, tags='obstacle')

    def draw_nodes(self):
        """Draw only newly added nodes (incremental)."""
        nodes = self.map._nodes
        for node in nodes[self.drawn_nodes:]:
            self.draw_color_circle(node, '#CCCCCC', bg=True, tags='nodes')
        self.drawn_nodes = len(nodes)

    def draw_node_path(self):
        """Draw only newly added edges (incremental)."""
        paths = self.map._node_paths
        for node_path in paths[self.drawn_paths:]:
            self.draw_edge(node_path[0], node_path[1], '#DD0000', width=2, tags='node_paths')
        self.drawn_paths = len(paths)

    def draw_solution(self):
        """Redraw smoothed solution path (yellow-green)."""
        path = self.map.get_smooth_path(10)
        for p in range(len(path) - 1):
            self.draw_edge(path[p], path[p + 1], '#DDDD00', width=5, tags='smoothed')

    def draw_best_path(self):
        """Redraw the current best path from start to goal (bright yellow)."""
        self.canvas.delete('best_path')

        if self.map.is_solved():
            path    = []
            current = self.map.get_goals()[0]
            while current is not None:
                path.append(current)
                current = current.parent
            path.reverse()

            if len(path) > 1:
                cost = self.map.get_goals()[0].cost
                if cost is not None:
                    print(f"    [GUI] Redrawing best path with {len(path)} nodes, cost: {cost:.2f}")

            for p in range(len(path) - 1):
                self.draw_edge(path[p], path[p + 1], '#FFFF00', width=6, tags='best_path')

    def erase_solution(self):
        self.canvas.delete('smoothed')

    def erase_best_path(self):
        self.canvas.delete('best_path')

    def draw_robot(self):
        """Redraw robot."""
        self.canvas.delete('robot')
        self.draw_color_poly(self.robot.get_corners(), ROBOT_COLOR, tags='robot')
        self.canvas.delete('robot-head')
        self.draw_color_poly(self.robot.get_head_corners(), "#00DD00", tags='robot-head')

    def _reset_incremental_counters(self):
        """reset incremental draw counters when the node/path lists
        are cleared.
        """
        self.drawn_nodes = 0
        self.drawn_paths = 0

    def update(self):
        """Process pending map changes and redraw as needed."""

        # Atomically copy and clear the change list (no event signal lost)
        with self.map.lock:
            changes = list(self.map.changes)
            self.map.changes = []
            self.map.updated.clear()

        if changes:
            change_str = ', '.join(changes)
            if 'best_path' in changes or 'solved' in changes:
                print(f"    [GUI] Processing changes: {change_str}")

        if 'start' in changes:
            self.draw_start()

        if 'goals' in changes:
            self.draw_goals()

        if 'obstacles' in changes:
            self.draw_obstacles()

        if 'nodes' in changes:
            if self.map.get_num_nodes() == 0:
                self._reset_incremental_counters()
            self.draw_nodes()
            self.erase_solution()

        if 'node_paths' in changes:
            if len(self.map._node_paths) == 0:
                self._reset_incremental_counters()
            self.draw_node_path()
            self.erase_solution()

        if 'smoothed' in changes:
            self.draw_solution()

        if 'best_path' in changes:
            self.erase_best_path()
            self.draw_best_path()
            # Force canvas update to ensure yellow path is visible immediately
            try:
                self.canvas.update_idletasks()
            except Exception:
                pass

        if self.exploration and self.robot is not None and self.robot.updated.is_set():
            self.robot.updated.clear()
            self.draw_robot()

    def setup(self):
        """Do initial drawing of map, start, goals, and obstacles."""
        with self.map.lock:
            self.draw_map()
            self.draw_start()
            self.draw_goals()
            self.draw_obstacles()

    def start(self):
        """Start the visualizer.
        
        Must be called from the main thread (Tk requirement on macOS).
        Blocks until the spawned window is closed.
        """
        master = Tk()

        if self.exploration:
            master.title("2D Visualizer - RRT with Exploration")
        else:
            master.title("2D Visualizer - RRT*")

        self.canvas = Canvas(
            master, width=self.width, height=self.height, bd=0, bg='#FFFFFF'
        )
        self.canvas.pack()

        self.setup()
        self.running.set()

        print("\n[GUI] Window opened, starting update loop...")
        update_count = 0

        while not self.stop_event.is_set():

            if self.map.updated.wait(timeout=0.05):
                update_count += 1
                self.update()

                if update_count % 20 == 1:
                    nodes = len(self.map._nodes)
                    paths = len(self.map._node_paths)
                    print(
                        f"[GUI] Processed {update_count} updates | "
                        f"Drawn: {self.drawn_nodes}/{nodes} nodes, "
                        f"{self.drawn_paths}/{paths} paths"
                    )

            if self.map.is_solved():
                goal = self.map.get_goals()[0]
                if goal.cost is not None:
                    if self.exploration:
                        master.title(f"RRT Exploration - Cost: {goal.cost:.2f}")
                    else:
                        master.title(f"RRT* - Best Cost: {goal.cost:.2f}")

            try:
                master.update_idletasks()
                master.update()
            except TclError:
                break

            time.sleep(0.01)

        # Flush one final update so the final best path is visible
        try:
            self.update()
            if self.map.is_solved():
                self.erase_best_path()
                self.draw_best_path()
                master.update_idletasks()
                master.update()
        except Exception:
            pass

        self.running.clear()