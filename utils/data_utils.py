import os
import json
import math

def calculate_distance(point1, point2):
    x1, y1 = point1
    x2, y2 = point2
    distance = math.sqrt((x2 - x1) ** 2 + (y2 - y1) ** 2)
    return distance


def load_instance_from_file(filename):
    with open(filename, 'r') as file:
        instance = json.load(file)
    return instance
