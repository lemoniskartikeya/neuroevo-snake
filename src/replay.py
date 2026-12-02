import os
import sys
import time

import numpy as np

from mlp import MLP
from snake_env import SnakeEnv
from show import draw
# draw() is the terminal drawing function from show.py.
# Importing it is safe because show.py's game loop sits behind
# the if __name__ == "__main__" guard.


def main():
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    # Which game to watch. "python src/replay.py 7" plays game number 7.

    root = os.path.join(os.path.dirname(__file__), "..")
    # Project root, one folder above src/.

    genome = np.load(os.path.join(root, "models", "best.npy"))
    # Load the best brain that evolve.py saved (548 numbers).

    net = MLP()
    net.load(genome)
    # Empty machine, then insert the trained settings.

    env = SnakeEnv(seed=seed)
    obs = env.observe()

    while not env.done:
        draw(env)
        # Show the current board.

        env.step(net.act(obs))
        # The trained brain picks the move.

        obs = env.observe()
        time.sleep(0.1)
        # Pause so you can watch. Smaller is faster.

    draw(env)
    print("game over")


if __name__ == "__main__":
    main()