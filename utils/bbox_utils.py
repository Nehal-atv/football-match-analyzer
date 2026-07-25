import math

def get_centre_of_bbox(bbox):
    """
    bbox: [x1, y1, x2, y2]
    returns (cx, cy)
    """
    x1, y1, x2, y2 = bbox
    cx = (x1 + x2) / 2.0
    cy = (y1 + y2) / 2.0
    return (cx, cy)

def get_bbox_width(bbox):
    x1, _, x2, _ = bbox
    return abs(x2 - x1)

def get_bbox_height(bbox):
    _, y1, _, y2 = bbox
    return abs(y2 - y1)

def measure_distance(p1, p2):
    """
    Euclidean distance between two 2D points (x,y)
    """
    dx = p1[0] - p2[0]
    dy = p1[1] - p2[1]
    return math.hypot(dx, dy)
