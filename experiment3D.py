import cv2
import mediapipe as mp
import numpy as np
import math

# ============================================================
# HAND TRACKING SETUP — now tracking BOTH hands
# ============================================================

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

def is_pinching(hand_landmarks):
    thumb_tip = hand_landmarks.landmark[4]
    index_tip = hand_landmarks.landmark[8]
    distance = ((thumb_tip.x - index_tip.x) ** 2 + (thumb_tip.y - index_tip.y) ** 2) ** 0.5
    return distance < 0.05


# ============================================================
# 3D SHAPE DEFINITIONS
# ============================================================

def make_cube(size=1):
    s = size
    vertices = [
        (-s, -s, -s), (s, -s, -s), (s, s, -s), (-s, s, -s),
        (-s, -s, s),  (s, -s, s),  (s, s, s),  (-s, s, s),
    ]
    edges = [
        (0,1), (1,2), (2,3), (3,0),
        (4,5), (5,6), (6,7), (7,4),
        (0,4), (1,5), (2,6), (3,7),
    ]
    return vertices, edges

def make_cylinder(segments=14, radius=1, height=1.6):
    vertices = []
    edges = []
    for i in range(segments):
        angle = 2 * math.pi * i / segments
        vertices.append((radius * math.cos(angle), -height/2, radius * math.sin(angle)))
    for i in range(segments):
        angle = 2 * math.pi * i / segments
        vertices.append((radius * math.cos(angle), height/2, radius * math.sin(angle)))

    for i in range(segments):
        edges.append((i, (i+1) % segments))
    for i in range(segments):
        edges.append((segments+i, segments+(i+1) % segments))
    for i in range(segments):
        edges.append((i, segments+i))

    return vertices, edges

def make_sphere(segments=14, rings=10, radius=1):
    vertices = []
    edges = []
    for r in range(rings + 1):
        lat = math.pi * (r / rings - 0.5)
        for s in range(segments):
            lon = 2 * math.pi * s / segments
            x = radius * math.cos(lat) * math.cos(lon)
            y = radius * math.sin(lat)
            z = radius * math.cos(lat) * math.sin(lon)
            vertices.append((x, y, z))

    for r in range(rings + 1):
        for s in range(segments):
            idx = r * segments + s
            next_in_ring = r * segments + (s + 1) % segments
            edges.append((idx, next_in_ring))
            if r < rings:
                idx_below = (r + 1) * segments + s
                edges.append((idx, idx_below))

    return vertices, edges


# ============================================================
# SCALE + ROTATION + PROJECTION MATH
# ============================================================

def scale_point(point, scale_x, scale_y, scale_z):
    x, y, z = point
    return (x * scale_x, y * scale_y, z * scale_z)

def rotate_y(point, angle):
    x, y, z = point
    cos_a = math.cos(angle)
    sin_a = math.sin(angle)
    new_x = x * cos_a + z * sin_a
    new_z = -x * sin_a + z * cos_a
    return (new_x, y, new_z)

def rotate_x(point, angle):
    x, y, z = point
    cos_a = math.cos(angle)
    sin_a = math.sin(angle)
    new_y = y * cos_a - z * sin_a
    new_z = y * sin_a + z * cos_a
    return (x, new_y, new_z)

def project(point, scale=100, distance=4):
    x, y, z = point
    denom = distance + z
    factor = distance / denom if denom != 0 else 1
    proj_x = x * factor * scale
    proj_y = y * factor * scale
    return (proj_x, proj_y)

def draw_wireframe(image, vertices_3d, edges, rotation_x, rotation_y,
                    scale_x, scale_y, scale_z, center_2d, color):
    projected_points = []
    for vertex in vertices_3d:
        scaled = scale_point(vertex, scale_x, scale_y, scale_z)
        rotated = rotate_y(scaled, rotation_y)
        rotated = rotate_x(rotated, rotation_x)
        px, py = project(rotated)
        projected_points.append((int(px + center_2d[0]), int(py + center_2d[1])))

    for (i, j) in edges:
        cv2.line(image, projected_points[i], projected_points[j], color, thickness=2)


# ============================================================
# 3D SHAPE INSTANCES
# ============================================================

cube_v, cube_e = make_cube(size=1)
cylinder_v, cylinder_e = make_cylinder()
sphere_v, sphere_e = make_sphere()

shapes_3d = [
    {"name": "cube", "vertices": cube_v, "edges": cube_e, "center_2d": (220, 240),
     "rot_x": 0.3, "rot_y": 0.3, "scale_x": 1.0, "scale_y": 1.0, "scale_z": 1.0,
     "grab_radius": 120, "color": (0, 255, 0)},
    {"name": "cylinder", "vertices": cylinder_v, "edges": cylinder_e, "center_2d": (640, 240),
     "rot_x": 0.3, "rot_y": 0.3, "scale_x": 1.0, "scale_y": 1.0, "scale_z": 1.0,
     "grab_radius": 120, "color": (0, 200, 255)},
    {"name": "sphere", "vertices": sphere_v, "edges": sphere_e, "center_2d": (1060, 240),
     "rot_x": 0.3, "rot_y": 0.3, "scale_x": 1.0, "scale_y": 1.0, "scale_z": 1.0,
     "grab_radius": 120, "color": (255, 100, 100)},
]

def find_3d_shape_at_point(x, y):
    for shape in shapes_3d:
        cx, cy = shape["center_2d"]
        distance = ((x - cx) ** 2 + (y - cy) ** 2) ** 0.5
        if distance < shape["grab_radius"]:
            return shape
    return None


# ============================================================
# CAMERA SETUP
# ============================================================

cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

success, first_frame = cap.read()
h, w, _ = first_frame.shape
print(f"Actual resolution: {w}x{h}")

selected_3d_shape = None
last_right_hand_pos = None
ROTATION_SENSITIVITY = 0.01


# ============================================================
# MAIN LOOP
# ============================================================

while True:
    success, frame = cap.read()
    if not success:
        break

    frame = cv2.flip(frame, 1)
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb_frame)

    right_hand_point = None
    right_hand_pinching = False
    left_hand_point = None
    left_hand_open_distance = None

    if results.multi_hand_landmarks and results.multi_handedness:
        for hand_landmarks, handedness in zip(results.multi_hand_landmarks, results.multi_handedness):
            label = handedness.classification[0].label  # "Left" or "Right", BEFORE mirror correction

            # We flip the camera frame for a natural mirror view, which means
            # MediaPipe's raw left/right label needs to be swapped to match
            # what the person actually sees themselves doing
            actual_hand = "Right" if label == "Left" else "Left"

            index_tip = hand_landmarks.landmark[8]
            point = (int(index_tip.x * w), int(index_tip.y * h))

            if actual_hand == "Right":
                right_hand_point = point
                right_hand_pinching = is_pinching(hand_landmarks)
            elif actual_hand == "Left":
                left_hand_point = point
                thumb_tip = hand_landmarks.landmark[4]
                left_hand_open_distance = ((thumb_tip.x - index_tip.x) ** 2 +
                                           (thumb_tip.y - index_tip.y) ** 2) ** 0.5

    # Right hand: select + rotate
    if right_hand_pinching and right_hand_point is not None:
        if selected_3d_shape is None:
            selected_3d_shape = find_3d_shape_at_point(right_hand_point[0], right_hand_point[1])
            last_right_hand_pos = right_hand_point
        else:
            dx = right_hand_point[0] - last_right_hand_pos[0]
            dy = right_hand_point[1] - last_right_hand_pos[1]
            selected_3d_shape["rot_y"] += dx * ROTATION_SENSITIVITY
            selected_3d_shape["rot_x"] += dy * ROTATION_SENSITIVITY
            last_right_hand_pos = right_hand_point
    else:
        selected_3d_shape = None
        last_right_hand_pos = None

    # Left hand: stretch the Y-axis of whichever shape is currently selected
    if selected_3d_shape is not None and left_hand_open_distance is not None:
        stretch_value = float(np.interp(left_hand_open_distance, [0.02, 0.3], [0.5, 2.5]))
        selected_3d_shape["scale_y"] = stretch_value

    # Draw everything
    display = frame.copy()

    for shape in shapes_3d:
        is_selected = (shape is selected_3d_shape)
        draw_color = (255, 255, 255) if is_selected else shape["color"]
        draw_wireframe(display, shape["vertices"], shape["edges"],
                       shape["rot_x"], shape["rot_y"],
                       shape["scale_x"], shape["scale_y"], shape["scale_z"],
                       shape["center_2d"], draw_color)
        cv2.circle(display, shape["center_2d"], shape["grab_radius"], (80, 80, 80), 1)
        cv2.putText(display, shape["name"].upper(),
                    (shape["center_2d"][0] - 50, shape["center_2d"][1] + 150),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

    # Right hand cursor (yellow when pinching = active)
    if right_hand_point is not None:
        cursor_color = (0, 255, 255) if right_hand_pinching else (200, 200, 200)
        cv2.circle(display, right_hand_point, 10, cursor_color, 2)
        cv2.circle(display, right_hand_point, 3, cursor_color, -1)
        cv2.putText(display, "R", (right_hand_point[0] + 15, right_hand_point[1]),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, cursor_color, 2)

    # Left hand cursor (different color, always visible when tracked)
    if left_hand_point is not None:
        cv2.circle(display, left_hand_point, 10, (255, 150, 0), 2)
        cv2.circle(display, left_hand_point, 3, (255, 150, 0), -1)
        cv2.putText(display, "L", (left_hand_point[0] + 15, left_hand_point[1]),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 150, 0), 2)

    status = "Right hand: pinch+drag to rotate | Left hand: spread fingers to stretch height"
    if selected_3d_shape is not None:
        status += f" | Active: {selected_3d_shape['name']} (scale_y={selected_3d_shape['scale_y']:.2f})"
    cv2.putText(display, status, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)

    cv2.imshow("Dome - two-hand 3D control test", display)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()