"""Render the two gap-12 comparisons against the original rally video."""
import cv2
import numpy as np
import pandas as pd



MONO = (210, 100, 20)
PLANE = (20, 100, 230)
DARK = (38, 38, 38)


def label(image, line, origin, scale=.55, color=DARK):
    cv2.putText(image, line, origin, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)


def screen(point):
    x, y, z = point
    return round(195 + 43*x + 7*y), round(164 + 7*y - 6*x - 23*z)


def visible_in_panel(point):
    x, y, z = point
    return np.isfinite(point).all() and -2 <= x <= 8.1 and -2 <= y <= 15.4 and -1 <= z <= 7


def draw_panel(panel, title, segment, local_frame, color):
    panel[:] = (250, 250, 250)
    label(panel, title, (18, 28), .65, color)
    corners = [(0,0,0),(6.1,0,0),(6.1,13.4,0),(0,13.4,0)]
    for a,b in zip(corners, corners[1:]+corners[:1]):
        cv2.line(panel, screen(a), screen(b), (120,120,120), 1, cv2.LINE_AA)
    for z in (0, 1.55):
        cv2.line(panel,screen((0,6.7,z)),screen((6.1,6.7,z)),(155,155,155),1,cv2.LINE_AA)
    for x in (0,6.1):
        cv2.line(panel,screen((x,6.7,0)),screen((x,6.7,1.55)),(155,155,155),1,cv2.LINE_AA)
    label(panel, 'Near',screen((0,13.4,0)),.43)
    label(panel, 'Far',screen((0,0,0)),.43)
    trail = segment[:local_frame+1]
    for a,b in zip(trail[:-1],trail[1:]):
        if visible_in_panel(a) and visible_in_panel(b):
            cv2.line(panel,screen(a),screen(b),color,2,cv2.LINE_AA)
    point = trail[-1]
    if not np.isfinite(point).all():
        label(panel,'No 3D estimate for this frame',(18,302),.53,color)
    elif not visible_in_panel(point):
        label(panel,f'Outside plot volume | X {point[0]:.2f}  Y {point[1]:.2f}  Z {point[2]:.2f} m',(18,302),.51,color)
    else:
        cv2.circle(panel,screen(point),5,color,-1,cv2.LINE_AA)
        label(panel,f'X {point[0]:.2f} m   Y {point[1]:.2f} m   Z {point[2]:.2f} m',(18,302),.53,color)
