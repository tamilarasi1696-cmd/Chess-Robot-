#!/usr/bin/env python3
"""
chess_robot_sim.py

A software-only simulation of a chess-playing robot arm.
PyBullet (Franka Panda) + python-chess + Stockfish. CPU only, no camera, no hardware.

You type your move in the terminal. The arm picks the piece up, lifts it,
carries it over the other pieces and puts it down on the target square.
Captures go to a tray beside the board; castling, en passant and promotion
are handled move by move.

Every move is checked afterwards: each piece must still be on its square and
upright, and the count must match the real chess position. The run ends with
seconds per robot move and the number of failed checks.

Run:
    python3 chess_robot_sim.py                 # window if you have a display
    python3 chess_robot_sim.py --headless      # no window
    python3 chess_robot_sim.py --video out.mp4 # record the session
    python3 chess_robot_sim.py --autoplay --max-moves 20   # engine vs engine

Typing a move: e2e4, Nf3, O-O, e7e8q. Commands: board, fen, help, quit.

Not in this version: camera and board detection (the human move is typed, not
seen). That is the next step.
"""

import argparse
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time

try:
    import pybullet as p
    import pybullet_data
    import chess
except ImportError as exc:
    sys.stderr.write(
        "Missing package: %s\nInstall what is needed with:\n"
        "  pip install pybullet python-chess\n" % exc)
    raise SystemExit(1)

# ----------------------------------------------------------------------------
# Board and table geometry (metres)
# ----------------------------------------------------------------------------
SQ = 0.065                # square size: a 52 cm board, sized to the Panda gripper
X0 = 0.31                 # x of the centre of rank 1 (nearest the robot)
Y0 = -0.2275              # y of the centre of file a
BOARD_TOP = 0.012         # top surface of the board, above the table
GRASP_Z = BOARD_TOP + 0.022   # fingertip height when gripping a piece
TRAVEL_Z = BOARD_TOP + 0.150  # fingertip height when carrying a piece
TRAY_TOP = 0.0                # captured pieces go on the table itself
TRAY_X0, TRAY_Y0 = 0.33, 0.33
TRAY_DX, TRAY_DY = 0.075, 0.075
TRAY_COLS, TRAY_ROWS = 6, 2
BOARD_CX = X0 + 3.5 * SQ      # centre of the board in x
ROBOT_COLOR = chess.WHITE     # the side the arm plays; set in main()
BASE_X = 0.0                  # where the arm stands; set in main()

# Piece body: (radius, height). Heights differ so the arm grips each at a
# sensible point and so you can tell them apart in the render.
PIECE_SPEC = {
    "p": (0.0125, 0.032),
    "r": (0.0140, 0.034),
    "n": (0.0140, 0.036),
    "b": (0.0140, 0.040),
    "q": (0.0150, 0.044),
    "k": (0.0150, 0.046),
}
WHITE_RGB = [0.92, 0.90, 0.85, 1.0]
BLACK_RGB = [0.12, 0.12, 0.15, 1.0]
PIECE_MASS = 0.05

# ----------------------------------------------------------------------------
# Arm constants
# ----------------------------------------------------------------------------
EE = 11                   # panda_grasptarget_hand: the point between the fingertips
ARM_FORCE = 800
FINGER_OPEN = 0.030   # wider than this and the finger slabs reach the next square
FINGER_CLOSED = 0.0125
HOME_Q = [0.0, -0.785, 0.0, -2.356, 0.0, 1.571, 0.785]
SIM_HZ = 240

ROB = None

# ----------------------------------------------------------------------------
# Chess piece shapes: turned profiles for the lathe pieces, a cut-out head for
# the horse. Collision stays a simple cylinder so the grip stays predictable.
# ----------------------------------------------------------------------------
import math


class Mesh:
    def __init__(self):
        self.v = []
        self.f = []

    def vert(self, p):
        self.v.append((float(p[0]), float(p[1]), float(p[2])))
        return len(self.v) - 1

    def quad(self, a, b, c, d):
        self.f.append((a, b, c, d))

    def tri(self, a, b, c):
        self.f.append((a, b, c))

    # ---- primitives -------------------------------------------------
    def lathe(self, profile, seg=24, cap=True):
        """profile: [(r, z), ...] from bottom to top. r may be 0 at the ends."""
        rings = []
        for r, z in profile:
            if r <= 1e-9:
                rings.append([self.vert((0, 0, z))])
            else:
                ring = []
                for j in range(seg):
                    a = 2 * math.pi * j / seg
                    ring.append(self.vert((r * math.cos(a), r * math.sin(a), z)))
                rings.append(ring)
        for i in range(len(rings) - 1):
            lo, hi = rings[i], rings[i + 1]
            if len(lo) == 1 and len(hi) == 1:
                continue
            if len(lo) == 1:
                for j in range(seg):
                    self.tri(lo[0], hi[j], hi[(j + 1) % seg])
            elif len(hi) == 1:
                for j in range(seg):
                    self.tri(lo[j], lo[(j + 1) % seg], hi[0])
            else:
                for j in range(seg):
                    k = (j + 1) % seg
                    self.quad(lo[j], lo[k], hi[k], hi[j])
        if cap and len(rings[0]) > 1:
            c = self.vert((0, 0, profile[0][1]))
            for j in range(seg):
                self.tri(c, rings[0][(j + 1) % seg], rings[0][j])
        if cap and len(rings[-1]) > 1:
            c = self.vert((0, 0, profile[-1][1]))
            for j in range(seg):
                self.tri(c, rings[-1][j], rings[-1][(j + 1) % seg])

    def box(self, c, h):
        x, y, z = c
        hx, hy, hz = h
        i = [self.vert((x + sx * hx, y + sy * hy, z + sz * hz))
             for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]
        # index = 4*(sx>0) + 2*(sy>0) + (sz>0)
        self.quad(i[0], i[1], i[3], i[2])   # bottom
        self.quad(i[4], i[6], i[7], i[5])   # top
        self.quad(i[0], i[4], i[5], i[1])   # -y
        self.quad(i[2], i[3], i[7], i[6])   # +y
        self.quad(i[0], i[2], i[6], i[4])   # -x
        self.quad(i[1], i[5], i[7], i[3])   # +x

    def sphere(self, c, r, seg=16, rings=8, z0=None):
        prof = []
        for k in range(rings + 1):
            t = math.pi * k / rings
            prof.append((r * math.sin(t), -r * math.cos(t)))
        verts = []
        for rr, zz in prof:
            if rr <= 1e-9:
                verts.append([self.vert((c[0], c[1], c[2] + zz))])
            else:
                ring = []
                for j in range(seg):
                    a = 2 * math.pi * j / seg
                    ring.append(self.vert((c[0] + rr * math.cos(a),
                                           c[1] + rr * math.sin(a), c[2] + zz)))
                verts.append(ring)
        for i in range(len(verts) - 1):
            lo, hi = verts[i], verts[i + 1]
            if len(lo) == 1:
                for j in range(seg):
                    self.tri(lo[0], hi[(j + 1) % seg], hi[j])
            elif len(hi) == 1:
                for j in range(seg):
                    self.tri(lo[j], lo[(j + 1) % seg], hi[0])
            else:
                for j in range(seg):
                    k = (j + 1) % seg
                    self.quad(lo[j], lo[k], hi[k], hi[j])

    def prism(self, poly, y0, y1):
        """poly: [(x, z), ...] counter-clockwise; extruded along y."""
        a = [self.vert((x, y0, z)) for x, z in poly]
        b = [self.vert((x, y1, z)) for x, z in poly]
        n = len(poly)
        for i in range(n):
            j = (i + 1) % n
            self.quad(a[i], a[j], b[j], b[i])
        for ring, flip in ((a, False), (b, True)):
            cx = sum(p[0] for p in poly) / n
            cz = sum(p[1] for p in poly) / n
            c = self.vert((cx, y0 if not flip else y1, cz))
            for i in range(n):
                j = (i + 1) % n
                if flip:
                    self.tri(c, ring[i], ring[j])
                else:
                    self.tri(c, ring[j], ring[i])

    def write_obj(self, path):
        with open(path, "w") as fh:
            for x, y, z in self.v:
                fh.write("v %.6f %.6f %.6f\n" % (x, y, z))
            for face in self.f:
                fh.write("f " + " ".join(str(i + 1) for i in face) + "\n")


# ---------------------------------------------------------------------------
# Piece profiles
# ---------------------------------------------------------------------------
def pawn():
    m = Mesh()
    m.lathe([(0.0, 0.0), (0.0115, 0.0), (0.0115, 0.0025), (0.0095, 0.0045),
             (0.0062, 0.0075), (0.0050, 0.0130), (0.0060, 0.0170),
             (0.0090, 0.0185), (0.0075, 0.0200), (0.0055, 0.0205)], seg=24, cap=False)
    m.sphere((0, 0, 0.0255), 0.0068, seg=16, rings=8)
    return m


def rook():
    m = Mesh()
    m.lathe([(0.0, 0.0), (0.0135, 0.0), (0.0135, 0.0030), (0.0110, 0.0050),
             (0.0082, 0.0085), (0.0078, 0.0215), (0.0092, 0.0245),
             (0.0122, 0.0265), (0.0122, 0.0285), (0.0098, 0.0290)], seg=24, cap=True)
    for k in range(6):
        a = 2 * math.pi * k / 6
        cx, cy = 0.0098 * math.cos(a), 0.0098 * math.sin(a)
        m.box((cx, cy, 0.0310), (0.0032, 0.0032, 0.0030))
    return m


def knight():
    m = Mesh()
    m.lathe([(0.0, 0.0), (0.0135, 0.0), (0.0135, 0.0030), (0.0108, 0.0050),
             (0.0085, 0.0090), (0.0088, 0.0150)], seg=24, cap=True)
    head = [(-0.0090, 0.0140), (-0.0105, 0.0230), (-0.0080, 0.0320),
            (-0.0035, 0.0355), (0.0010, 0.0350), (0.0035, 0.0310),
            (0.0110, 0.0290), (0.0135, 0.0265), (0.0115, 0.0245),
            (0.0045, 0.0230), (0.0060, 0.0195), (0.0035, 0.0165),
            (0.0010, 0.0140)]
    m.prism(head, -0.0062, 0.0062)
    return m


def bishop():
    m = Mesh()
    m.lathe([(0.0, 0.0), (0.0135, 0.0), (0.0135, 0.0030), (0.0105, 0.0050),
             (0.0078, 0.0085), (0.0075, 0.0150), (0.0095, 0.0180),
             (0.0075, 0.0195), (0.0068, 0.0240), (0.0090, 0.0285),
             (0.0070, 0.0330), (0.0040, 0.0360), (0.0022, 0.0370)], seg=24, cap=True)
    m.sphere((0, 0, 0.0378), 0.0026, seg=12, rings=6)
    return m


def queen():
    m = Mesh()
    m.lathe([(0.0, 0.0), (0.0145, 0.0), (0.0145, 0.0032), (0.0112, 0.0055),
             (0.0080, 0.0095), (0.0078, 0.0200), (0.0105, 0.0240),
             (0.0130, 0.0290), (0.0115, 0.0300), (0.0125, 0.0345),
             (0.0095, 0.0355)], seg=24, cap=True)
    for k in range(8):
        a = 2 * math.pi * k / 8
        m.sphere((0.0112 * math.cos(a), 0.0112 * math.sin(a), 0.0362), 0.0028,
                 seg=8, rings=4)
    m.sphere((0, 0, 0.0405), 0.0034, seg=12, rings=6)
    return m


def king():
    m = Mesh()
    m.lathe([(0.0, 0.0), (0.0150, 0.0), (0.0150, 0.0032), (0.0115, 0.0055),
             (0.0085, 0.0095), (0.0082, 0.0210), (0.0110, 0.0250),
             (0.0135, 0.0300), (0.0120, 0.0310), (0.0130, 0.0355),
             (0.0100, 0.0365)], seg=24, cap=True)
    m.box((0, 0, 0.0395), (0.0022, 0.0022, 0.0055))
    m.box((0, 0, 0.0415), (0.0060, 0.0020, 0.0018))
    return m


BUILDERS = {"p": pawn, "r": rook, "n": knight, "b": bishop, "q": queen, "k": king}


MESH_DIR = None
MESH = {}


def build_piece_meshes():
    """Write one .obj per piece type into a temp dir; pybullet loads them as visuals."""
    global MESH_DIR
    MESH_DIR = tempfile.mkdtemp(prefix="chess_pieces_")
    for letter, fn in BUILDERS.items():
        path = os.path.join(MESH_DIR, "piece_%s.obj" % letter)
        fn().write_obj(path)
        MESH[letter] = path

REC = None                # Recorder or None
STATS = {"moves": 0, "seconds": [], "collisions": 0, "checks": 0, "fails": []}


# ----------------------------------------------------------------------------
# Small maths helpers
# ----------------------------------------------------------------------------
def mat_to_quat(m):
    """3x3 rotation matrix (row-major lists) -> quaternion [x, y, z, w]."""
    tr = m[0][0] + m[1][1] + m[2][2]
    if tr > 0:
        s = math.sqrt(tr + 1.0) * 2
        q = [(m[2][1] - m[1][2]) / s, (m[0][2] - m[2][0]) / s,
             (m[1][0] - m[0][1]) / s, 0.25 * s]
    elif m[0][0] > m[1][1] and m[0][0] > m[2][2]:
        s = math.sqrt(1.0 + m[0][0] - m[1][1] - m[2][2]) * 2
        q = [0.25 * s, (m[0][1] + m[1][0]) / s,
             (m[0][2] + m[2][0]) / s, (m[2][1] - m[1][2]) / s]
    elif m[1][1] > m[2][2]:
        s = math.sqrt(1.0 + m[1][1] - m[0][0] - m[2][2]) * 2
        q = [(m[0][1] + m[1][0]) / s, 0.25 * s,
             (m[1][2] + m[2][1]) / s, (m[0][2] - m[2][0]) / s]
    else:
        s = math.sqrt(1.0 + m[2][2] - m[0][0] - m[1][1]) * 2
        q = [(m[0][2] + m[2][0]) / s, (m[1][2] + m[2][1]) / s,
             0.25 * s, (m[1][0] - m[0][1]) / s]
    n = math.sqrt(sum(v * v for v in q))
    return [v / n for v in q]


def down_quat(yaw=0.0):
    """Tool frame with its z axis pointing straight down (top-down grasp)."""
    zx, zy, zz = 0.0, 0.0, -1.0
    xx, xy = math.cos(yaw), math.sin(yaw)
    yx, yy, yz = zy * 0.0 - zz * xy, zz * xx - zx * 0.0, zx * xy - zy * xx
    return mat_to_quat([[xx, yx, zx], [xy, yy, zy], [0.0, yz, zz]])


DOWN_ORN = down_quat(0.0)


def square_xy(square):
    """chess square -> world (x, y) of its centre."""
    return (X0 + chess.square_rank(square) * SQ,
            Y0 + chess.square_file(square) * SQ)


def tray_xy(i):
    """Captured pieces sit on the table behind the board, on the arm's side."""
    slot = i % (TRAY_COLS * TRAY_ROWS)
    row, col = divmod(slot, TRAY_COLS)
    x = TRAY_X0 + col * TRAY_DX
    if ROBOT_COLOR == chess.BLACK:
        x = 2 * BOARD_CX - x
    return (x, TRAY_Y0 + row * TRAY_DY)


def grasp_height(kind):
    """Grip each piece around the middle of its body, not at one fixed height."""
    return BOARD_TOP + 0.5 * PIECE_SPEC[kind][1]


# ----------------------------------------------------------------------------
# Scene
# ----------------------------------------------------------------------------
def build_scene():
    build_piece_meshes()
    p.setAdditionalSearchPath(pybullet_data.getDataPath())
    p.setGravity(0, 0, -9.81)
    p.setTimeStep(1.0 / SIM_HZ)
    p.setPhysicsEngineParameter(numSolverIterations=30)

    # plain table top: a static slab, no texture
    top_vis = p.createVisualShape(p.GEOM_BOX, halfExtents=[2.0, 2.0, 0.01],
                                  rgbaColor=[0.62, 0.63, 0.65, 1.0])
    top_col = p.createCollisionShape(p.GEOM_BOX, halfExtents=[2.0, 2.0, 0.01])
    table = p.createMultiBody(0, top_col, top_vis, [0, 0, -0.01])
    p.changeDynamics(table, -1, lateralFriction=1.0, restitution=0.0)

    # Board: a plate plus 64 thin tiles, all resting on the table.
    half = 4 * SQ + 0.03
    cx = X0 + 3.5 * SQ
    plate_vis = p.createVisualShape(p.GEOM_BOX, halfExtents=[half, half, BOARD_TOP / 2],
                                    rgbaColor=[0.35, 0.22, 0.12, 1.0])
    plate_col = p.createCollisionShape(p.GEOM_BOX, halfExtents=[half, half, BOARD_TOP / 2])
    p.createMultiBody(0, plate_col, plate_vis, [cx, 0.0, BOARD_TOP / 2])
    for f in range(8):
        for r in range(8):
            light = (f + r) % 2 == 1
            tile = p.createVisualShape(
                p.GEOM_BOX, halfExtents=[SQ / 2, SQ / 2, 0.0008],
                rgbaColor=[0.86, 0.80, 0.68, 1.0] if light else [0.30, 0.20, 0.14, 1.0])
            p.createMultiBody(0, -1, tile,
                              [X0 + r * SQ, Y0 + f * SQ, BOARD_TOP + 0.0008])


def make_piece(kind, color, xy, z_top):
    radius, height = PIECE_SPEC[kind]
    vis = p.createVisualShape(p.GEOM_MESH, fileName=MESH[kind],
                              rgbaColor=WHITE_RGB if color == chess.WHITE else BLACK_RGB)
    col = p.createCollisionShape(p.GEOM_CYLINDER, radius=radius, height=height,
                                 collisionFramePosition=[0, 0, height / 2.0])
    body = p.createMultiBody(PIECE_MASS, col, vis, [xy[0], xy[1], z_top])
    p.changeDynamics(body, -1, lateralFriction=1.2, spinningFriction=0.02,
                     rollingFriction=0.001, restitution=0.0, linearDamping=0.04,
                     angularDamping=0.1)
    return body


def build_pieces(board):
    """square -> body id, for every piece in the starting position."""
    bodies = {}
    for square, piece in board.piece_map().items():
        bodies[square] = make_piece(piece.symbol().lower(), piece.color,
                                    square_xy(square), BOARD_TOP)
    return bodies


# ----------------------------------------------------------------------------
# Arm
# ----------------------------------------------------------------------------
def load_arm(base_x=0.0, yaw=0.0):
    """The arm stands behind the side it plays, facing the board."""
    global ROB, DOWN_ORN, PARK_XY
    ROB = p.loadURDF("franka_panda/panda.urdf", [base_x, 0, 0],
                     p.getQuaternionFromEuler([0, 0, yaw]), useFixedBase=True)
    DOWN_ORN = down_quat(yaw)
    PARK_XY = (base_x + (0.12 if abs(yaw) < 0.01 else -0.12), 0.40)
    for j in range(p.getNumJoints(ROB)):
        p.setJointMotorControl2(ROB, j, p.VELOCITY_CONTROL, force=0.0)
    for j in range(7):
        p.resetJointState(ROB, j, HOME_Q[j])
    for j in (9, 10):
        p.resetJointState(ROB, j, FINGER_OPEN)
    for j in range(7):
        p.setJointMotorControl2(ROB, j, p.POSITION_CONTROL, HOME_Q[j], force=ARM_FORCE)
    for j in (9, 10):
        p.setJointMotorControl2(ROB, j, p.POSITION_CONTROL, FINGER_OPEN, force=60)
    for _ in range(120):
        step()
    global PARK_Q
    PARK_Q = solve_ik([PARK_XY[0], PARK_XY[1], 0.32])
    arm_park()


def arm_park(steps=160):
    """Rest the arm beside the board so the board stays clear between moves."""
    if PARK_Q is None:
        return
    for j in range(7):
        p.setJointMotorControl2(ROB, j, p.POSITION_CONTROL, PARK_Q[j], force=ARM_FORCE)
    for j in (9, 10):
        p.setJointMotorControl2(ROB, j, p.POSITION_CONTROL, FINGER_OPEN, force=60)
    step(steps)


def step(n=1):
    for _ in range(n):
        p.stepSimulation()
        if REC is not None:
            REC.frame()


def tcp():
    return list(p.getLinkState(ROB, EE, computeForwardKinematics=True)[4])


def solve_ik(target):
    lo = [p.getJointInfo(ROB, i)[8] for i in range(7)]
    hi = [p.getJointInfo(ROB, i)[9] for i in range(7)]
    rng = [h - l for h, l in zip(hi, lo)]
    rest = [p.getJointState(ROB, i)[0] for i in range(7)]
    return p.calculateInverseKinematics(ROB, EE, target, DOWN_ORN,
                                        lowerLimits=lo, upperLimits=hi,
                                        jointRanges=rng, restPoses=rest,
                                        maxNumIterations=400,
                                        residualThreshold=1e-9)


def drive(q, n=1):
    for j in range(7):
        p.setJointMotorControl2(ROB, j, p.POSITION_CONTROL, q[j], force=ARM_FORCE)
    step(n)


def move_tcp(target, max_step=0.006, substeps=4, settle=True):
    """Straight-line move of the fingertips to target, keeping the tool vertical."""
    start = tcp()
    dist = math.dist(start, target)
    n = max(2, int(math.ceil(dist / max_step)))
    for k in range(1, n + 1):
        t = k / float(n)
        pos = [start[i] + (target[i] - start[i]) * t for i in range(3)]
        drive(solve_ik(pos), substeps)
    if settle:
        for _ in range(4):
            if math.dist(tcp(), target) < 0.0015:
                break
            drive(solve_ik(target), 15)
    return math.dist(tcp(), target)


def gripper(closed, n=50):
    v = FINGER_CLOSED if closed else FINGER_OPEN
    for j in (9, 10):
        p.setJointMotorControl2(ROB, j, p.POSITION_CONTROL, v, force=60)
    step(n)


def set_robot_piece_collision(piece, enable):
    """All of the robot's links against one piece: the fingers are narrower than
    a piece when closed, so they must not push the piece they are holding."""
    for link in range(-1, p.getNumJoints(ROB)):
        p.setCollisionFilterPair(ROB, piece, link, -1, enable)


def attach(piece):
    """Grip: the fingers close on the piece and it is held firmly by the hand.

    The pinch itself is a real position-controlled close; a fixed joint is then
    used so the grip cannot slip while the arm accelerates. It is removed on
    release, so the piece drops back onto the board under gravity."""
    hp, ho = p.getLinkState(ROB, EE, computeForwardKinematics=True)[4:6]
    pp, po = p.getBasePositionAndOrientation(piece)
    ip, io = p.invertTransform(hp, ho)
    rp, ro = p.multiplyTransforms(ip, io, pp, po)
    cid = p.createConstraint(ROB, EE, piece, -1, p.JOINT_FIXED, [0, 0, 0],
                             rp, [0, 0, 0], ro, [0, 0, 0, 1])
    p.changeConstraint(cid, maxForce=3000)
    return cid


def detach(cid):
    p.removeConstraint(cid)


def pick(xy, grasp_z):
    move_tcp([xy[0], xy[1], TRAVEL_Z])
    # narrow the fingers first: at full opening they are wider than a square
    # and would sweep the pieces next door on the way down
    gripper(True, 30)
    move_tcp([xy[0], xy[1], grasp_z])


def lift():
    xy = tcp()
    move_tcp([xy[0], xy[1], TRAVEL_Z])


def place(xy, grasp_z):
    move_tcp([xy[0], xy[1], TRAVEL_Z])
    move_tcp([xy[0], xy[1], grasp_z])


# ----------------------------------------------------------------------------
# Chess moves, executed with the arm
# ----------------------------------------------------------------------------
def relocate(piece, from_xy, to_xy, from_grasp_z=GRASP_Z, to_grasp_z=GRASP_Z):
    """Pick the piece up, lift, carry it over the board, put it down, let go."""
    set_robot_piece_collision(piece, 0)
    pick(from_xy, from_grasp_z)
    cid = attach(piece)
    gripper(True, 20)
    lift()
    place(to_xy, to_grasp_z)
    # open the fingers before letting go: the grip is narrower than a piece,
    # so releasing first would fling the piece off its square
    gripper(False, 45)
    detach(cid)
    lift()
    # collisions come back only once the hand is clear of the piece
    set_robot_piece_collision(piece, 1)


def execute_move(board, move, bodies, tray):
    """Animate one legal move on the simulated board. Returns the tray counter."""
    mover_color = board.turn
    promo = move.promotion

    # 1. a capture is cleared away first, so the target square is free
    cap = None
    if board.is_en_passant(move):
        cap = chess.square(chess.square_file(move.to_square),
                           chess.square_rank(move.from_square))
    elif board.is_capture(move):
        cap = move.to_square
    captured_body = None
    if cap is not None:
        cgz = grasp_height(board.piece_at(cap).symbol().lower())
        captured_body = bodies.pop(cap)
        relocate(captured_body, square_xy(cap), tray_xy(tray), cgz, cgz - BOARD_TOP)
        tray += 1

    # 2. the moving piece itself
    gz = grasp_height(board.piece_at(move.from_square).symbol().lower())
    piece = bodies.pop(move.from_square)
    relocate(piece, square_xy(move.from_square), square_xy(move.to_square), gz, gz)
    bodies[move.to_square] = piece

    # 3. promotion: the pawn is swapped for a queen once it is on the last rank
    if promo:
        p.removeBody(piece)
        bodies[move.to_square] = make_piece(chess.piece_symbol(promo), mover_color,
                                            square_xy(move.to_square), BOARD_TOP)

    # 4. castling moves the rook as well
    if board.is_castling(move):
        rank = chess.square_rank(move.from_square)
        kingside = chess.square_file(move.to_square) > chess.square_file(move.from_square)
        rook_from = chess.square(7 if kingside else 0, rank)
        rook_to = chess.square(5 if kingside else 3, rank)
        rook = bodies.pop(rook_from)
        rgz = grasp_height("r")
        relocate(rook, square_xy(rook_from), square_xy(rook_to), rgz, rgz)
        bodies[rook_to] = rook

    return tray, captured_body


def check_placement(board, bodies):
    """Physical check after a move: every piece is on its square, upright."""
    problems = []
    if set(bodies) != set(board.piece_map()):
        missing = [chess.square_name(s) for s in sorted(set(board.piece_map()) - set(bodies))]
        extra = [chess.square_name(s) for s in sorted(set(bodies) - set(board.piece_map()))]
        problems.append("squares differ: missing %s extra %s" % (missing, extra))
    for sq, body in bodies.items():
        pos, orn = p.getBasePositionAndOrientation(body)
        ex, ey = square_xy(sq)
        off = math.hypot(pos[0] - ex, pos[1] - ey)
        up = p.getMatrixFromQuaternion(orn)[8]
        if off > 0.006 or up < 0.90 or pos[2] < BOARD_TOP - 0.004:
            problems.append("%s off by %.1f mm, upright %.2f at (%.3f, %.3f)"
                            % (chess.square_name(sq), off * 1000, up, pos[0], pos[1]))
    return problems


# ----------------------------------------------------------------------------
# Chess engines
# ----------------------------------------------------------------------------
VAL = {"p": 100, "n": 320, "b": 330, "r": 500, "q": 900, "k": 0}


def _eval(board):
    if board.is_checkmate():
        return -100000 if board.turn else 100000
    score = 0
    for sq, pc in board.piece_map().items():
        v = VAL[pc.symbol().lower()]
        if pc.symbol().lower() != "k":
            f, r = chess.square_file(sq), chess.square_rank(sq)
            v += 4 - abs(3.5 - f) - abs(3.5 - r)
        score += v if pc.color == chess.WHITE else -v
    return score if board.turn == chess.WHITE else -score


def _search(board, depth, alpha, beta):
    if depth == 0 or board.is_game_over():
        return _eval(board)
    best = -1e9
    moves = sorted(board.legal_moves,
                   key=lambda m: (board.is_capture(m), m.promotion is not None),
                   reverse=True)
    for m in moves:
        board.push(m)
        sc = -_search(board, depth - 1, -beta, -alpha)
        board.pop()
        if sc > best:
            best = sc
        if sc > alpha:
            alpha = sc
        if alpha >= beta:
            break
    return best


class FallbackEngine:
    """Plain alpha-beta, used when Stockfish is not installed."""

    name = "built-in alpha-beta (depth 3)"

    def __init__(self, depth=3):
        self.depth = depth

    def play(self, board):
        best, best_move = -1e9, None
        for m in sorted(board.legal_moves,
                        key=lambda m: (board.is_capture(m), m.promotion is not None),
                        reverse=True):
            board.push(m)
            sc = -_search(board, self.depth - 1, -1e9, 1e9)
            board.pop()
            if sc > best:
                best, best_move = sc, m
        return best_move

    def close(self):
        pass


class StockfishEngine:
    def __init__(self, path, move_time=0.5):
        import chess.engine
        self.engine = chess.engine.SimpleEngine.popen_uci(path)
        self.limit = chess.engine.Limit(time=move_time)
        self.name = "Stockfish (%s)" % path

    def play(self, board):
        return self.engine.play(board, self.limit).move

    def close(self):
        self.engine.quit()


def find_stockfish(explicit=None):
    for cand in [explicit, os.environ.get("STOCKFISH_PATH"), shutil.which("stockfish"),
                 "/usr/games/stockfish", "/usr/local/bin/stockfish", "/usr/bin/stockfish",
                 "/opt/homebrew/bin/stockfish", "./stockfish"]:
        if cand and os.path.isfile(cand) and os.access(cand, os.X_OK):
            return cand
    return None


def make_engine(path, move_time):
    if path:
        try:
            return StockfishEngine(path, move_time)
        except Exception as exc:
            print("Stockfish at %s did not start (%s)." % (path, exc))
    return FallbackEngine()


# ----------------------------------------------------------------------------
# Video
# ----------------------------------------------------------------------------
class Recorder:
    """Renders frames with the CPU-only tiny renderer and encodes them with ffmpeg."""

    def __init__(self, out_path, fps, width, height, ffmpeg=None):
        self.out = out_path
        self.fps = fps
        self.w, self.h = width, height
        self.ffmpeg = ffmpeg or shutil.which("ffmpeg")
        self.dir = tempfile.mkdtemp(prefix="chessframes_")
        self.every = max(1, int(round(SIM_HZ / float(fps))))
        self.tick = 0
        self.count = 0
        self.view = p.computeViewMatrixFromYawPitchRoll(
            cameraTargetPosition=CAM["target"], distance=CAM["dist"],
            yaw=CAM["yaw"], pitch=CAM["pitch"], roll=0, upAxisIndex=2)
        self.proj = p.computeProjectionMatrixFOV(fov=CAM["fov"],
                                                 aspect=width / float(height),
                                                 nearVal=CAM["near"], farVal=CAM["far"])

    def frame(self, force=False):
        self.tick += 1
        if not force and self.tick % self.every:
            return
        img = p.getCameraImage(self.w, self.h, self.view, self.proj,
                               renderer=p.ER_TINY_RENDERER, shadow=1,
                               lightDirection=[1, 1, 2])
        rgb = bytearray(bytes(img[2]))
        del rgb[3::4]
        with open(os.path.join(self.dir, "f%06d.ppm" % self.count), "wb") as fh:
            fh.write(b"P6\n%d %d\n255\n" % (self.w, self.h))
            fh.write(bytes(rgb))
        self.count += 1

    def finish(self):
        if self.count == 0:
            print("No frames recorded.")
            return None
        if not self.ffmpeg:
            print("ffmpeg not found. Frames are in %s" % self.dir)
            return None
        cmd = [self.ffmpeg, "-y", "-loglevel", "error", "-framerate", str(self.fps),
               "-i", os.path.join(self.dir, "f%06d.ppm"),
               "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "23", self.out]
        try:
            subprocess.run(cmd, check=True)
        except Exception as exc:
            print("ffmpeg failed (%s). Frames are in %s" % (exc, self.dir))
            return None
        print("Video written to %s (%d frames)" % (self.out, self.count))
        return self.out



# ----------------------------------------------------------------------------
# Camera, mouse picking and on-screen status
# ----------------------------------------------------------------------------
CAM = {"target": [0.5375, 0.0, 0.04], "dist": 0.95, "yaw": 8.0, "pitch": -55.0,
       "fov": 50.0, "near": 0.05, "far": 4.0}
# the window uses a much wider lens than the recorded frames, so it needs its own distance
GUI_DIST = 0.66
GUI = False
HUD_ID = None
HILITE = []


def set_camera():
    if GUI:
        p.resetDebugVisualizerCamera(cameraDistance=GUI_DIST, cameraYaw=CAM["yaw"],
                                     cameraPitch=CAM["pitch"],
                                     cameraTargetPosition=CAM["target"])


def camera_matrices(width, height):
    """Live view/projection from the window, or the fixed camera when headless."""
    if GUI:
        try:
            info = p.getDebugVisualizerCamera()
            if len(info) >= 4 and any(abs(v) > 1e-6 for v in info[2]):
                return (info[0] or width, info[1] or height, list(info[2]), list(info[3]))
        except Exception:
            pass
    view = p.computeViewMatrixFromYawPitchRoll(CAM["target"], CAM["dist"], CAM["yaw"],
                                               CAM["pitch"], 0, 2)
    proj = p.computeProjectionMatrixFOV(CAM["fov"], width / float(height),
                                        CAM["near"], CAM["far"])
    return width, height, list(view), list(proj)


def _mat_mul(a, b):
    out = [0.0] * 16
    for c in range(4):
        for r in range(4):
            out[c * 4 + r] = sum(a[k * 4 + r] * b[c * 4 + k] for k in range(4))
    return out


def _mat_vec(m, v):
    return [sum(m[k * 4 + r] * v[k] for k in range(4)) for r in range(4)]


def _mat_inv(m):
    """4x4 inverse of a column-major matrix (Gauss-Jordan on the row-major form)."""
    a = [[m[c * 4 + r] for c in range(4)] + [1.0 if r == j else 0.0 for j in range(4)]
         for r in range(4)]
    for col in range(4):
        piv = max(range(col, 4), key=lambda r: abs(a[r][col]))
        if abs(a[piv][col]) < 1e-12:
            return None
        a[col], a[piv] = a[piv], a[col]
        d = a[col][col]
        a[col] = [v / d for v in a[col]]
        for r in range(4):
            if r != col and abs(a[r][col]) > 1e-15:
                f = a[r][col]
                a[r] = [a[r][k] - f * a[col][k] for k in range(8)]
    return [a[r][4 + c] for c in range(4) for r in range(4)]


def pixel_ray(px, py, width, height):
    w, h, view, proj = camera_matrices(width, height)
    inv = _mat_inv(_mat_mul(proj, view))
    if inv is None:
        return None, None
    nx = 2.0 * px / float(w) - 1.0
    ny = 1.0 - 2.0 * py / float(h)
    near = _mat_vec(inv, [nx, ny, -1.0, 1.0])
    far = _mat_vec(inv, [nx, ny, 1.0, 1.0])
    if abs(near[3]) < 1e-9 or abs(far[3]) < 1e-9:
        return None, None
    near = [near[i] / near[3] for i in range(3)]
    far = [far[i] / far[3] for i in range(3)]
    return near, far


def square_at_xy(x, y):
    fi = (y - Y0) / SQ
    ri = (x - X0) / SQ
    f, r = int(round(fi)), int(round(ri))
    if 0 <= f <= 7 and 0 <= r <= 7:
        return chess.square(f, r)
    return None


def square_from_pixel(px, py, bodies, width=640, height=480):
    """Which board square did the click land on? Pieces are hit directly so a
    click on a tall piece counts as its own square, not the square behind it."""
    near, far = pixel_ray(px, py, width, height)
    if near is None:
        return None
    by_body = {b: s for s, b in bodies.items()}
    hit = p.rayTest(near, far)[0]
    if hit and hit[0] in by_body:
        return by_body[hit[0]]
    d = [far[i] - near[i] for i in range(3)]
    if abs(d[2]) < 1e-9:
        return None
    t = (BOARD_TOP - near[2]) / d[2]
    if t < 0:
        return None
    return square_at_xy(near[0] + d[0] * t, near[1] + d[1] * t)


def project_point(pt, width, height):
    """World point -> pixel, used by the tests to know where to click."""
    w, h, view, proj = camera_matrices(width, height)
    clip = _mat_vec(_mat_mul(proj, view), [pt[0], pt[1], pt[2], 1.0])
    if abs(clip[3]) < 1e-9:
        return None
    return ((clip[0] / clip[3] + 1.0) * 0.5 * w, (1.0 - clip[1] / clip[3]) * 0.5 * h)


class Clicker:
    """Turns GUI mouse events into click positions, one action per physical click."""

    def __init__(self):
        self.last = (0.0, -1.0, -1.0)

    def poll(self):
        clicks = []
        if not GUI:
            return clicks
        try:
            events = p.getMouseEvents()
        except Exception:
            return clicks
        for e in events:
            if len(e) < 5:
                continue
            etype, mx, my, btn, state = e[0], e[1], e[2], e[3], e[4]
            if etype != 2:                 # 1 is pointer motion, 2 is a button
                continue
            if btn not in (0, -1):         # left button only
                continue
            pressed = state & (p.KEY_WAS_TRIGGERED | p.KEY_IS_DOWN)
            if not pressed:
                continue
            now = time.time()
            if now - self.last[0] < 0.30 and abs(mx - self.last[1]) < 8 \
                    and abs(my - self.last[2]) < 8:
                continue
            self.last = (now, mx, my)
            clicks.append((mx, my))
        return clicks


def set_status(text, colour=(1.0, 0.95, 0.35)):
    """One line of status above the board, in the window only."""
    global HUD_ID
    print(text)
    if not GUI:
        return
    try:
        if HUD_ID is not None:
            p.removeUserDebugItem(HUD_ID)
        HUD_ID = p.addUserDebugText(text, [0.44, -0.44, 0.06], textColorRGB=list(colour),
                                    textSize=1.2)
    except Exception:
        HUD_ID = None


BIG_ID = None


def announce_big(text, colour=(1.0, 0.3, 0.2)):
    """Unmistakable end-of-game text in the window."""
    global BIG_ID
    if not GUI:
        return
    try:
        if BIG_ID is not None:
            p.removeUserDebugItem(BIG_ID)
        BIG_ID = p.addUserDebugText(text, [0.30, -0.10, 0.26],
                                    textColorRGB=list(colour), textSize=2.2)
    except Exception:
        BIG_ID = None


def clear_hilite():
    for item in HILITE:
        try:
            p.removeUserDebugItem(item)
        except Exception:
            pass
    del HILITE[:]


def hilite_square(square, colour, size=0.9):
    if not GUI:
        return
    x, y = square_xy(square)
    h = SQ * 0.5 * size
    z = BOARD_TOP + 0.002
    corners = [(x - h, y - h), (x + h, y - h), (x + h, y + h), (x - h, y + h)]
    for i in range(4):
        a = corners[i]
        b = corners[(i + 1) % 4]
        HILITE.append(p.addUserDebugLine([a[0], a[1], z], [b[0], b[1], z],
                                         lineColorRGB=list(colour), lineWidth=2.5))


def show_selection(board, selected, human_colour):
    clear_hilite()
    if selected is None:
        return
    hilite_square(selected, (0.1, 1.0, 0.1))
    for mv in board.legal_moves:
        if mv.from_square == selected:
            hilite_square(mv.to_square, (1.0, 0.55, 0.0), size=0.45)


def make_turn_markers():
    """Two small blocks on the board border; the side to move is the raised one."""
    markers = {}
    for colour, y in ((chess.WHITE, 0.262), (chess.BLACK, -0.262)):
        vis = p.createVisualShape(p.GEOM_BOX, halfExtents=[0.011, 0.011, 0.011],
                                  rgbaColor=WHITE_RGB if colour == chess.WHITE else BLACK_RGB)
        markers[colour] = p.createMultiBody(0, -1, vis, [0.262, y, BOARD_TOP + 0.011])
    return markers


def set_turn_marker(markers, side):
    for colour, body in markers.items():
        y = 0.262 if colour == chess.WHITE else -0.262
        z = BOARD_TOP + 0.011 + (0.016 if colour == side else 0.0)
        p.resetBasePositionAndOrientation(body, [0.262, y, z], [0, 0, 0, 1])

# ----------------------------------------------------------------------------
# Playing: your move, then the robot's
# ----------------------------------------------------------------------------
PIECE_NAMES = {"p": "soldier", "n": "horse", "b": "elephant", "r": "rook",
               "q": "queen", "k": "king"}


def piece_name(piece):
    return PIECE_NAMES[piece.symbol().lower()]


def describe(board, move):
    tags = []
    if board.is_castling(move):
        tags.append("castling")
    if board.is_en_passant(move):
        tags.append("en passant")
    if board.is_capture(move):
        tags.append("capture")
    if move.promotion:
        tags.append("promotion to " + chess.piece_name(move.promotion))
    return board.san(move) + (" [%s]" % ", ".join(tags) if tags else "")


def result_text(board, resigned_by=None):
    """Plain words for how the game ended."""
    if resigned_by is not None:
        winner = "White" if resigned_by == chess.BLACK else "Black"
        return "Resignation. %s wins." % winner
    if board.is_checkmate():
        winner = "White" if board.turn == chess.BLACK else "Black"
        return "Checkmate. %s wins." % winner
    if board.is_stalemate():
        return "Stalemate. Draw."
    if board.is_insufficient_material():
        return "Draw: not enough material left to mate."
    if board.is_seventyfive_moves():
        return "Draw: 75 moves without a capture or a pawn move."
    if board.is_fivefold_repetition():
        return "Draw: the same position five times."
    if board.can_claim_threefold_repetition():
        return "Draw: the same position three times."
    if board.can_claim_fifty_moves():
        return "Draw: 50 moves without a capture or a pawn move."
    return "Draw."


def legal_targets(board, square):
    return sorted({m.to_square for m in board.legal_moves if m.from_square == square})


def squares_text(squares):
    return ", ".join(chess.square_name(s) for s in squares)


class Session:
    def __init__(self, args, board, bodies, engine, human, markers):
        self.args = args
        self.board = board
        self.bodies = bodies
        self.engine = engine
        self.human = human
        self.markers = markers
        self.selected = None
        self.tray = 0
        self.tray_bodies = []
        self.clicker = Clicker()
        self.script = None
        if args.script:
            self.script = args.script.replace(",", " ").split()
        self.played = 0
        self.stop = False
        self.resigned_by = None

    # -- helpers ----------------------------------------------------
    def pump(self):
        step(1)

    def set_side(self):
        set_turn_marker(self.markers, self.board.turn)

    def announce(self, text):
        set_status(text)

    # -- your turn --------------------------------------------------
    def human_turn(self):
        self.selected = None
        self.clicker.poll()          # drop clicks made while the arm was moving
        show_selection(self.board, None, self.human)
        self.announce("%s to move. Click a piece, then the square."
                      % ("White" if self.human == chess.WHITE else "Black"))
        while True:
            self.pump()
            for px, py in self.clicker.poll():
                move = self.on_click(px, py)
                if move is not None:
                    return move
            if self.script is not None:
                if not self.script:
                    return None
                line = self.script.pop(0)
                print("script> %s" % line)
                move = self.from_text(line)
                if move is not None:
                    return move
                continue
            if not GUI:
                try:
                    line = input("your move> ")
                except EOFError:
                    return None
                if line is None:
                    return None
                move = self.from_text(line.strip())
                if move is not None:
                    return move
                continue
            time.sleep(0.004)

    def on_click(self, px, py):
        if self.stop or self.board.is_game_over(claim_draw=True):
            return None
        square = square_from_pixel(px, py, self.bodies, self.args.width, self.args.height)
        if self.args.debug_clicks:
            print("click at (%.0f, %.0f) -> %s"
                  % (px, py, chess.square_name(square) if square is not None else "off the board"))
        if square is None:
            self.announce("That is off the board. Click a square.")
            return None
        piece = self.board.piece_at(square)
        if self.selected is None:
            if piece is None:
                self.announce("%s is empty. Click one of your pieces."
                              % chess.square_name(square))
                return None
            if piece.color != self.human:
                self.announce("%s holds the robot's %s. Click your own piece."
                              % (chess.square_name(square), piece_name(piece)))
                return None
            targets = legal_targets(self.board, square)
            if not targets:
                self.announce("Your %s on %s has no legal move."
                              % (piece_name(piece), chess.square_name(square)))
                return None
            self.selected = square
            show_selection(self.board, square, self.human)
            self.announce("Your %s on %s: where to? It can go to %s"
                          % (piece_name(piece), chess.square_name(square),
                             squares_text(targets)))
            return None
        # a destination is already selected
        if square == self.selected:
            self.selected = None
            show_selection(self.board, None, self.human)
            self.announce("Selection cleared.")
            return None
        if piece is not None and piece.color == self.human:
            targets = legal_targets(self.board, square)
            self.selected = square
            show_selection(self.board, square, self.human)
            self.announce("Your %s on %s: where to? It can go to %s"
                          % (piece_name(piece), chess.square_name(square),
                             squares_text(targets)))
            return None
        move, why = self.try_move(self.selected, square)
        if move is None:
            self.announce(why)
            return None
        return move

    def try_move(self, from_sq, to_sq):
        piece = self.board.piece_at(from_sq)
        name = piece_name(piece)
        promo_rank = 7 if piece.color == chess.WHITE else 0
        candidates = []
        if piece.piece_type == chess.PAWN and chess.square_rank(to_sq) == promo_rank:
            for kind in (chess.QUEEN, chess.ROOK, chess.BISHOP, chess.KNIGHT):
                candidates.append(chess.Move(from_sq, to_sq, promotion=kind))
        else:
            candidates.append(chess.Move(from_sq, to_sq))
        for mv in candidates:
            if mv in self.board.legal_moves:
                if mv.promotion and mv.promotion != chess.QUEEN:
                    print("promotion: %s" % chess.piece_name(mv.promotion))
                return mv, None
        targets = legal_targets(self.board, from_sq)
        if not targets:
            return None, ("Your %s on %s has no legal move."
                          % (name, chess.square_name(from_sq)))
        return None, ("A %s on %s cannot go to %s. It can go to %s. "
                      "The piece stays where it is."
                      % (name, chess.square_name(from_sq), chess.square_name(to_sq),
                         squares_text(targets)))

    def from_text(self, text):
        low = text.lower()
        if low in ("quit", "exit", "q"):
            self.stop = True
            return None
        if low in ("resign", "resigns"):
            self.resigned_by = self.human
            self.stop = True
            print("You resigned.")
            return None
        if low == "board":
            print(self.board)
            print("FEN:", self.board.fen())
            return None
        if low == "fen":
            print(self.board.fen())
            return None
        if low in ("help", "?"):
            print("Click a piece, then click the square. Or type e2e4 / Nf3 / O-O.")
            print("Commands: board, fen, help, quit")
            return None
        try:
            mv = self.board.parse_san(text)
            return mv
        except ValueError:
            pass
        try:
            mv = chess.Move.from_uci(low)
            if mv in self.board.legal_moves:
                return mv
        except ValueError:
            pass
        # "e2" then "e4" typed as two halves
        if len(low) == 2 and low[0] in "abcdefgh" and low[1] in "12345678":
            sq = chess.parse_square(low)
            piece = self.board.piece_at(sq)
            if piece is not None and piece.color == self.human:
                self.selected = sq
                show_selection(self.board, sq, self.human)
                self.announce("Your %s on %s: where to? It can go to %s"
                              % (piece_name(piece), low,
                                 squares_text(legal_targets(self.board, sq))))
                return None
            if self.selected is not None:
                mv, why = self.try_move(self.selected, sq)
                if mv is None:
                    self.announce(why)
                    return None
                return mv
        self.announce("Not a legal move here: %s" % text)
        return None

    # -- the robot's turn -------------------------------------------
    def robot_turn(self):
        self.selected = None
        show_selection(self.board, None, self.human)
        self.announce("Robot is thinking...")
        t0 = time.time()
        move = self.engine.play(self.board)
        print("Robot plays %s (thought %.1fs)" % (describe(self.board, move),
                                                  time.time() - t0))
        return move

    # -- play one move ----------------------------------------------
    def play(self, move):
        # her own moves happen at once; the arm only plays the robot's moves
        robot_move = self.board.turn != self.human
        animate = robot_move and not self.args.no_arm
        t0 = time.time()
        if animate:
            self.announce("Robot moving: %s" % describe(self.board, move))
            self.tray, cap_body = execute_move(self.board, move, self.bodies, self.tray)
            if cap_body is not None:
                self.tray_bodies.append(cap_body)
            arm_park()
        else:
            self.snap(move)
        self.board.push(move)
        self.played += 1
        elapsed = time.time() - t0
        STATS["moves"] += 1
        STATS["seconds"].append(elapsed)
        problems = check_placement(self.board, self.bodies) + self.check_tray()
        STATS["checks"] += 1
        if problems:
            STATS["collisions"] += 1
            STATS["fails"].append((self.board.fullmove_number, problems))
            print("  ! board check: %s" % "; ".join(problems))
        else:
            print("  done in %.1fs, board verified (%d pieces on their squares)"
                  % (elapsed, len(self.bodies)))
        self.set_side()

    def check_tray(self):
        """Captured pieces must be standing in the tray, not lying on the table."""
        bad = []
        for body in self.tray_bodies:
            pos, orn = p.getBasePositionAndOrientation(body)
            up = p.getMatrixFromQuaternion(orn)[8]
            if up < 0.90:
                bad.append("a captured piece fell over in the tray (upright %.2f)" % up)
        return bad

    def snap(self, move):
        """Her hand: the piece appears on its new square at once, no arm."""
        cap = None
        if self.board.is_en_passant(move):
            cap = chess.square(chess.square_file(move.to_square),
                               chess.square_rank(move.from_square))
        elif self.board.is_capture(move):
            cap = move.to_square
        if cap is not None:
            body = self.bodies.pop(cap)
            x, y = tray_xy(self.tray)
            p.resetBasePositionAndOrientation(body, [x, y, TRAY_TOP], [0, 0, 0, 1])
            self.tray_bodies.append(body)
            self.tray += 1
        body = self.bodies.pop(move.from_square)
        if move.promotion:
            p.removeBody(body)
            body = make_piece(chess.piece_symbol(move.promotion), self.board.turn,
                              square_xy(move.to_square), BOARD_TOP)
        self.bodies[move.to_square] = body
        if self.board.is_castling(move):
            rank = chess.square_rank(move.from_square)
            kingside = chess.square_file(move.to_square) > chess.square_file(move.from_square)
            rf = chess.square(7 if kingside else 0, rank)
            rt = chess.square(5 if kingside else 3, rank)
            self.bodies[rt] = self.bodies.pop(rf)
        for sq, b in self.bodies.items():
            x, y = square_xy(sq)
            p.resetBasePositionAndOrientation(b, [x, y, BOARD_TOP], [0, 0, 0, 1])
        step(20)

    def show_result(self):
        over = self.board.is_game_over(claim_draw=True) or self.resigned_by is not None
        if not over:
            print("\nStopped after %d moves. No result." % self.played)
            return
        text = result_text(self.board, self.resigned_by)
        clear_hilite()
        line = "=" * (len(text) + 4)
        print()
        print(line)
        print("  " + text)
        print(line)
        print("Start a new game:  python3 chess_robot_sim.py")
        print("Close the PyBullet window to exit.")
        announce_big(text)
        if GUI:
            self.announce("Game over. Start a new game: python3 chess_robot_sim.py")

    def run(self):
        self.set_side()
        while not self.board.is_game_over(claim_draw=True) \
                and self.played < self.args.max_moves and not self.stop:
            print()
            print(self.board)
            print("FEN:", self.board.fen())
            human_turn = (not self.args.autoplay) and self.board.turn == self.human
            if human_turn:
                move = self.human_turn()
                if move is None:
                    if self.stop or self.script is not None and not self.script:
                        break
                    break
            else:
                move = self.robot_turn()
            self.play(move)
            print()


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
def main(argv=None):
    global GUI
    ap = argparse.ArgumentParser(description="Chess robot arm: you play, the arm moves.")
    ap.add_argument("--gui", action="store_true", help="open the PyBullet window")
    ap.add_argument("--headless", action="store_true",
                    help="no window (default when there is no display)")
    ap.add_argument("--color", "--human-color", dest="human_color", default="white",
                    choices=["white", "black"], help="which side you play")
    ap.add_argument("--stockfish", default=None, help="path to the stockfish binary")
    ap.add_argument("--move-time", type=float, default=0.6,
                    help="engine seconds per move")
    ap.add_argument("--depth", type=int, default=3, help="depth for the built-in engine")
    ap.add_argument("--video", default=None, help="record the session to this .mp4")
    ap.add_argument("--fps", type=int, default=20)
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--script", default=None,
                    help="moves to play for you, e.g. 'e2e4 g1f3'")
    ap.add_argument("--autoplay", action="store_true",
                    help="engine plays both sides (demo or testing)")
    ap.add_argument("--instant-human", action="store_true",
                    help="your own moves appear at once instead of being played by the arm")
    ap.add_argument("--no-arm", action="store_true", help="chess only, no arm motion")
    ap.add_argument("--max-moves", type=int, default=200)
    ap.add_argument("--fen", default=chess.STARTING_FEN, help="starting position")
    ap.add_argument("--debug-clicks", action="store_true",
                    help="print where clicks land and the pixel of every square")
    args = ap.parse_args(argv)

    want_gui = args.gui or (not args.headless and os.environ.get("DISPLAY"))
    if want_gui:
        p.connect(p.GUI, options="--width=%d --height=%d" % (args.width, args.height))
        p.configureDebugVisualizer(p.COV_ENABLE_GUI, 0)
        p.configureDebugVisualizer(p.COV_ENABLE_SHADOWS, 1)
        GUI = True
    else:
        p.connect(p.DIRECT)
    global REC

    human = chess.WHITE if args.human_color == "white" else chess.BLACK
    global ROBOT_COLOR, BASE_X
    ROBOT_COLOR = chess.BLACK if human == chess.WHITE else chess.WHITE
    BASE_X = 0.0 if ROBOT_COLOR == chess.WHITE else 2.0 * BOARD_CX

    build_scene()
    load_arm(BASE_X, 0.0 if ROBOT_COLOR == chess.WHITE else math.pi)
    set_camera()

    board = chess.Board(args.fen)
    bodies = build_pieces(board)
    markers = make_turn_markers()
    step(120)
    if args.video:
        REC = Recorder(args.video, args.fps, args.width, args.height)
        REC.frame(force=True)

    engine = make_engine(find_stockfish(args.stockfish), args.move_time)

    print("=" * 64)
    print(" Chess robot arm - you against the arm")
    print(" Board 8x8 of %.1f cm squares, Franka Panda on a fixed base." % (SQ * 100))
    print(" Engine: %s" % engine.name)
    print(" You play %s. Click your piece, then click the square." % args.human_color)
    print(" The arm stands behind %s and only moves %s pieces."
          % ("white" if ROBOT_COLOR == chess.WHITE else "black",
             "white" if ROBOT_COLOR == chess.WHITE else "black"))
    print(" Wrong square: the piece stays put and you get the legal squares.")
    if GUI:
        print(" Or type moves in this terminal: e2e4, Nf3, O-O. 'help' for commands.")
    print("=" * 64)

    if args.debug_clicks:
        for sq in chess.SQUARES:
            x, y = square_xy(sq)
            pt = project_point([x, y, BOARD_TOP], args.width, args.height)
            if pt:
                print("pixel %s %.1f %.1f" % (chess.square_name(sq), pt[0], pt[1]))

    session = Session(args, board, bodies, engine, human, markers)
    session.run()

    print()
    print(board)
    session.show_result()
    if STATS["seconds"]:
        secs = STATS["seconds"]
        print("Moves played: %d, mean %.2fs per move, board checks failed: %d"
              % (STATS["moves"], sum(secs) / len(secs), STATS["collisions"]))
    for m in STATS["fails"][:5]:
        print("  failure at move %s: %s" % (m[0], m[1]))

    engine.close()
    if REC is not None:
        REC.finish()
        REC = None
    if GUI:
        print("Close the PyBullet window to exit.")
        try:
            while p.isConnected():
                step(1)
                time.sleep(1.0 / SIM_HZ)
        except Exception:
            pass
    p.disconnect()


if __name__ == "__main__":
    main()
