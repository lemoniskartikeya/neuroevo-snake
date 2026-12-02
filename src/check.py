import os

import numpy as np

from evolve import play
from mlp import MLP
# Importing from evolve is safe because evolve.py's training code
# sits behind the if __name__ == "__main__" guard.


def avg_food(net, seeds):
    # Average foods eaten per game over the given seeds.

    return np.mean([play(net, s)[0] for s in seeds])
    # play() returns (foods eaten, steps survived) for one game.
    # [0] picks the food count. np.mean averages over all games.


def main():
    root = os.path.join(os.path.dirname(__file__), "..")
    # Project root, one folder above src/.

    genome = np.load(os.path.join(root, "models", "best.npy"))
    # The saved best brain (548 numbers).

    seeds = range(1000, 1100)
    # 100 games the brain was almost certainly not trained on.
    # Training drew its seeds at random from 0 to 1,000,000.

    net = MLP()
    # The empty machine. We load different brains into it.

    net.load(genome)
    trained = avg_food(net, seeds)
    print("trained brain, avg foods per game:", round(trained, 1))

    rng = np.random.default_rng(99)
    net.load(net.random_genome(rng))
    random_brain = avg_food(net, seeds)
    # A random brain as a baseline, tested on the same 100 games.
    print("random brain,  avg foods per game:", round(random_brain, 1))


if __name__ == "__main__":
    main()