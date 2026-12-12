# Chess Robot Simulation

A robot arm that plays chess against you, fully in simulation. You click a piece and a square, and a Franka Panda arm picks up the piece and moves it. The robot thinks with Stockfish and answers your move.

This is a software-only robotics project: no hardware, no GPU, runs on a normal laptop.

## What it does

- You choose white or black. The arm plays the other side.
- Click your piece, then click a square. Illegal moves are refused and the legal squares are listed.
- The robot's pieces are moved by the arm: pick up, lift, carry over the board, place.
- Captured pieces go to a tray beside the board.
- Castling, en passant and promotion all work.
- The board is checked after every move, so pieces never drift.
- When the game ends it says so clearly: checkmate, stalemate, draw or resignation.

## Built with

- Python 3
- PyBullet for the physics simulation and the Franka Panda arm
- python-chess for the rules
- Stockfish as the chess engine
- An OpenGL window for the 3D view

## How to run

pip install pybullet python-chess
sudo apt install stockfish
python3 chess_robot_sim.py

To play black:

python3 chess_robot_sim.py --color black

Keep the file name as it is. Do not rename it to chess.py, that name hides the chess library.

## How it works

The arm and the board are built in PyBullet. python-chess holds the position and validates every move. Stockfish picks the robot's reply. For each robot move the arm plans a path above the board, grips the piece, carries it at a fixed height, and places it on the target square. The board is compared against the expected position after every move.

## What is not included yet

- No camera. You click on the screen, not on a real board. Reading a real board with a webcam is the next step.
- The robot's strength comes from Stockfish, not from a trained model.

