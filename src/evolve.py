# Piece 1: Selection, crossover and mutation


import json
import os
import sys
import time

import numpy as np

from mlp import MLP
from snake_env import SnakeEnv

# These imports go at the very top of the file. Merge them with the
# ones you already have, don't repeat them

def play(net, seed):
    # Play one full game with a loaded brain. Returns (food eaten, steps survived).

    env = SnakeEnv(seed=seed)
    # Fresh game. The same seed always gives the same food positions.

    obs = env.observe()
    # What the snake sees at the start (12 numbers).

    while not env.done:
        # Keep playing until the snake dies or hits the idle limit.
        env.step(net.act(obs))
        # The brain picks a move from what it sees, and the game applies it.
        obs = env.observe()
        # Look at the new board for the next move.

    return env.score, env.steps
    # How many foods eaten, and how many moves survived.

def fitness(net, genome, seeds):
    # Score one genome by averaging over several games.

    net.load(genome)
    # Put this genome's weights into the brain.

    total = 0.0
    for s in seeds:
        # One game per seed. Every genome gets the same seeds,
        # so scores compare skill and not luck.
        score, steps = play(net, s)
        total += score * 100 + steps * 0.1
        # Eating counts most (100 each).
        # Surviving adds a small bonus (0.1 per step).

    return total / len(seeds)
    # Average over the games.

def tournament(pop, scores, rng, k=3):
    # Picks ONE parent. Take k random genomes (default 3) and return the
    # best of them. Better genomes win more often, but weak ones still
    # get an occasional chance, which keeps variety in the population.
    # pop    = list of genomes, scores = numpy array of their fitness values.

    idx = rng.integers(0, len(pop), k)
    # k random positions in the population, e.g. [57, 3, 140].
    # The same position can show up twice, which is fine.

    winner = idx[np.argmax(scores[idx])]
    # scores[idx] = the scores of those k contestants.
    # np.argmax gives the position of the highest one WITHIN the k.
    # idx[...] converts that back into a position in the full population.

    return pop[winner]
    # the winning genome


def crossover(a, b, rng):
    # Mixes two parents into one child. For each of the 548 numbers,
    # flip a coin: take it from parent a or from parent b.

    mask = rng.random(a.shape) < 0.5
    # 548 random decimals between 0 and 1, each compared to 0.5.
    # Result: a list of 548 True/False values. True means "take from a".

    return np.where(mask, a, b)
    # np.where(condition, x, y): where the condition is True use x, else y.
    # So the child copies a's number where mask is True, b's where False

def mutate(child, rng, rate=0.1, scale=0.3):
    # Adds small random noise to a few of the child's numbers.
    # rate  = fraction of numbers that get changed (0.1 means about 10%)
    # scale = how big the nudges are (0.3 means typically within +/- 0.6)

    hit = rng.random(child.shape) < rate
    # True/False list: which numbers get mutated this time.

    noise = rng.normal(0, scale, child.shape)
    # A random nudge for every position, centered on 0.

    return child + hit * noise
    # hit * noise: True counts as 1 and False as 0, so only the chosen
    # positions keep their noise. The rest are multiplied by 0 and
    # stay unchanged. Then the nudges are added to the child.


# Piece 2: One full run of evolution

def evolve(pop_size = 200, generations = 60, elite = 0.1, mut_rate = 0.1, mut_scale = 0.3, games = 3, seed = 0):
    # Runs the whole evolution and returns (best genome, history).
    # pop_size     = how many brains per generation
    # generations  = how many rounds of evolution
    # elite        = fraction of the best that is copied unchanged
    # games        = games each brain plays per generation
    # seed         = makes the whole run repeatable

    rng = np.random.default_rng(seed)
    # One random generator for the whole run (selection, mutation, seeds).

    net = MLP()
    # One brain object, reused for every genome (load swaps the settings).

    pop = [net.random_genome(rng) for _ in range(pop_size)]
    # Generation 0: 200 completely random genomes.

    history = []
    # Will collect best and average fitness per generation, for the graph.

    t0 = time.time()
    # Start time, so we can print how long it takes.

    for gen in range(generations):
        # One trip round this loop = one generation.

        seeds = [int(s) for s in rng.integers(0, 1_000_000, games)]
        # Pick 3 game seeds for this generation. EVERY genome plays these
        # same 3 games, so a higher score means a better brain, not luckier food.
        # int() turns numpy numbers into plain Python ints.

        scores = np.array([fitness(net, g, seeds) for g in pop])
        # Score every genome. One number per genome, as a numpy array.
        
        order = np.argsort(scores)[::-1]
        # argsort gives the positions that would sort scores from low to high.
        # [::-1] reverses that, so the best genome's position comes first.

        pop = [pop[i] for i in order]
        scores = scores[order]
        # Reorder both so the best genome is at pop[0] with scores[0].

        history.append({"gen": gen,
                        "best": float(scores[0]),
                        "avg": float(scores.mean())})
        # Record this generation. float() makes the numbers JSON-friendly.

        print(f"gen {gen:3d}  best {scores[0]:7.1f}  avg {scores.mean():7.1f}"
              f"  ({time.time() - t0:.0f}s)")
        # Progress line, so you can watch it learn.

        n_elite = max(2, int(pop_size * elite))
        # How many top genomes survive unchanged: 10% of 200 = 20.
        # At least 2, so there is always something to keep.

        nxt = [g.copy() for g in pop[:n_elite]]
        # Start the next generation with copies of the elite.
        # .copy() matters: without it two lists would share the same numbers.
        # This guarantees the best brain is never lost (it can't get worse
        # because of an unlucky mutation).

        while len(nxt) < pop_size:
            # Fill the rest of the generation with children.

            a = tournament(pop, scores, rng)
            b = tournament(pop, scores, rng)
            # Two parents, each chosen by a mini tournament.

            child = crossover(a, b, rng)
            # Mix the parents' numbers.

            child = mutate(child, rng, mut_rate, mut_scale)
            # Add a bit of random change.

            nxt.append(child)

        pop = nxt
        # The children become the new generation. Back to the top of the loop.

    return pop[0], history
    # pop[0] is a copy of the best genome from the last scored generation,
    # because the elite copies sit at the front of nxt


def save_results(best, history):
    # Saves the best genome and the fitness history to disk.

    root = os.path.join(os.path.dirname(__file__), "..")
    # The project root, one folder above src/. Using __file__ means this
    # works no matter which folder you run the command from.

    os.makedirs(os.path.join(root, "models"), exist_ok=True)
    os.makedirs(os.path.join(root, "results"), exist_ok=True)
    # Create the folders if they don't exist yet. exist_ok=True means
    # "no error if they are already there".

    np.save(os.path.join(root, "models", "best.npy"), best)
    # Save the best genome (548 numbers). replay.py will load this later.

    with open(os.path.join(root, "results", "history.json"), "w") as f:
        json.dump(history, f)
    # Save the fitness curve data. "w" means write.


if __name__ == "__main__":
    # Runs only when you run this file directly.

    print("starting")

    gens = int(sys.argv[1]) if len(sys.argv) > 1 else 60
    # sys.argv holds what you typed after the filename.
    # "python src/evolve.py 30" makes sys.argv[1] the text "30".
    # No number given means the default of 60.

    best, history = evolve(generations=gens)
    save_results(best, history)
    print("saved best genome and history")