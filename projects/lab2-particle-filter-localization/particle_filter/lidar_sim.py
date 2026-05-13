import math
import numpy as np
from geometry import Point, SE2
from utils import (
    line_rectangle_intersect,
    line_intersection,
    point_on_segment,
    distance_between_points,
)
from wall import Wall

# Name: Tumelo Siphosihle Ngono

class LidarSim:
    # Constructor
    def __init__(self, walls:list[Wall], max_range:float, n_rays:float):
        self.walls = walls
        self.max_range = max_range
        self.n_rays = n_rays
        self.resolution = int(360/n_rays)
        self.measurements = math.inf*np.ones(self.resolution)

    # Simulate the lidar sensor reading
    def read(self, pose:SE2) -> np.ndarray:
        '''
        Simulate the lidar sensor readings given the current pose of the robot.  Please see the lab handout for more details and helpful figures.

        Parameters:
        pose (SE2): The current pose of the robot, represented as an SE2 object, 
        which includes the x and y coordinates and the heading (orientation) of 
        the robot.

        Returns:
        np.ndarray: An array of simulated lidar measurements, where each element 
        represents the distance to the nearest wall for a specific lidar ray.

        Steps:
        1. Iterate through each lidar ray:
           - For each ray, calculate the angle based on the robot's heading and 
           the resolution of the lidar.
           - Determine the endpoint of the lidar ray based on the maximum range 
           and the calculated angle.

        2. Check for intersections with walls:
           - For each wall, check if the lidar ray intersects with the wall 
           using the line_rectangle_intersect function.
           - If an intersection is detected, calculate the intersection points 
           between the lidar ray and the edges of the wall.
           - Calculate the distances from the robot to these intersection points.

        4. Find the minimum distance:
           - Among all intersection points, find the minimum distance and update 
           the measurements array for the corresponding ray.

        5. Return the measurements:
           - Return the array of simulated lidar measurements.
        '''

        # Reset the measurements
        self.measurements = math.inf*np.ones(self.n_rays) # Webots lidar sensor returns inf for no detection

        robot = Point(pose.x, pose.y)
        for i in range(int(self.n_rays)):
            angle = pose.h + 2 * math.pi * (i + 0.5) / self.n_rays
            ray_end = Point(
                pose.x + self.max_range * math.cos(angle),
                pose.y + self.max_range * math.sin(angle),
            )
            min_d = math.inf
            for wall in self.walls:
                rect_dim = wall.dimensions + [0] if len(wall.dimensions) == 2 else wall.dimensions
                if not line_rectangle_intersect(robot, ray_end, wall.pose, rect_dim):
                    continue
                a, b = rect_dim[0] / 2, rect_dim[1] / 2
                corners = [
                    wall.pose.transform_point(Point(-a, -b)),
                    wall.pose.transform_point(Point(a, -b)),
                    wall.pose.transform_point(Point(a, b)),
                    wall.pose.transform_point(Point(-a, b)),
                ]
                for j in range(4):
                    e1, e2 = corners[j], corners[(j + 1) % 4]
                    pt = line_intersection(robot, ray_end, e1, e2)
                    if pt is not None and point_on_segment(robot, ray_end, pt) and point_on_segment(e1, e2, pt):
                        min_d = min(min_d, distance_between_points(robot, pt))
            if min_d != math.inf:
                self.measurements[i] = min_d

        return self.measurements
