neuroevo-snake

Snake agents that learn to play through neuroevolution. Each snake is controlled by a small neural network built from scratch in NumPy. There is no backpropagation and no ML framework: a population of random networks plays the game, the best ones survive, and their offspring get slightly mutated weights. Over generations, the snakes get much better.

After 1000 generations, the saved best snake eats an average of 47.5 foods per game on 100 games it never trained on. A randomly initialised network eats none.

Why this project

Most neural network projects train with gradient descent. This one asks a different question: can a plain MLP learn a task using only selection pressure, with no gradients at all? Evolution is a good fit when there is no labeled data and the only feedback is a score at the end of a game.

How it works
The game

A headless 12 x 12 Snake (src/snake_env.py). Actions are up, down, left and right. A U-turn into the snake's own neck is ignored. If the snake goes 100 moves without eating, the game ends, which stops snakes from circling forever. The game takes an optional seed, so the same seed always produces the same food positions.

The network

A plain feed-forward MLP (src/mlp.py), written in NumPy.

Layer	Size	Activation
Input	12	none
Hidden	16	tanh
Hidden	16	tanh
Output	4	argmax

All weights and biases are stored in one flat vector of 548 numbers (the "genome"), which makes crossover and mutation simple array operations.

The 12 inputs
Inputs	Count	Meaning
Danger	4	1 if the square next to the head (up, down, left, right) is a wall or the snake's body
Heading	4	One-hot encoding of the current direction
Food direction	4	1 if the food is above, below, left of, or right of the head
The evolution loop

src/evolve.py runs the following each generation:

Evaluate. Every network plays several games on the same random seeds, so scores compare skill and not luck. New seeds are drawn every generation.
Rank the population by fitness.
Keep the elite. The top 10% pass to the next generation unchanged.
Select parents with tournament selection (pick 3 at random, the best one wins).
Crossover. Each weight in the child comes from one of the two parents at random.
Mutate. A small fraction of weights get Gaussian noise added.

The population stays at 200 every generation: 20 elites plus 180 children.

Fitness
fitness = (food eaten * 100) + (steps survived * 0.1)

Eating dominates the score, so a fitness of 4000 means roughly 40 foods per game. The small survival bonus helps early generations that cannot eat yet.

Defaults in evolve(): population 200, elite 10%, mutation rate 0.1, mutation scale 0.3, 3 games per evaluation.

Results
Training

Training run of 1000 generations with a population of 200:

Metric	Final generation (gen 999)
Best fitness	6210 (about 62 foods per game)
Average fitness	4428 (about 44 foods per game)

For comparison, a short 60-generation run only reached an average fitness of roughly 20 to 50, which is under one food per game on average. Longer runs matter: the average kept climbing long after the first few dozen generations. The per-generation best and average fitness for the training run are saved in results/history.json.

Held-out test

Training scores come from games the networks were selected on, so src/check.py also tests the saved best network on 100 games it never trained on (seeds 1000 to 1099) and compares it with a randomly initialised network on the same games.

Network	Average foods per game (100 unseen games)
Trained	47.5
Random	0.0

The trained network's score on unseen games is close to the training averages, so the result is not just luck on the games it was selected on.

Example game

Watching the saved best snake on seed 7, it ate 62 foods in 2324 steps and then died by trapping itself between its own body and the wall.

Project structure
neuroevo-snake/
├── README.md
├── src/
│   ├── snake_env.py      # game logic
│   ├── mlp.py            # NumPy neural network
│   ├── evolve.py         # evolution loop, saves the best genome
│   ├── show.py           # draw a game in the terminal
│   ├── replay.py         # watch the trained snake play in the terminal
│   └── check.py          # evaluate the trained network on unseen games
├── models/
│   └── best.npy          # saved best genome (548 numbers)
└── results/
    └── history.json      # best and average fitness per generation
Getting started
bash
git clone https://github.com/lemoniskartikeya/neuroevo-snake.git
cd neuroevo-snake
pip install numpy

Train a population. The argument is the number of generations, and the run saves models/best.npy and results/history.json:

bash
python src/evolve.py 1000

Watch the best snake play in the terminal. The argument is the game seed, and any whole number works:

bash
python src/replay.py 7

Evaluate the best snake on 100 unseen games and compare it with a random network:

bash
python src/check.py

Draw a game with random moves, useful for checking the game rules:

bash
python src/show.py

Use a real terminal for the viewers. Some editors and notebooks do not clear the screen between frames.

Limitations
Noisy fitness. Each generation is scored on fresh random games, so the best score jumps around between generations even when the population is improving. The average score is the more reliable signal.
Short-sighted snake. The network only sees the four squares next to its head. It cannot tell that a pocket of free space is a dead end, so long snakes eventually trap themselves against their own body and a wall.
Last generation, not best ever. The saved genome is the best one from the final generation, which is not always the best brain found during the run.
Sample efficiency. Evolution needs thousands of games to find what gradient-based reinforcement learning might find with far fewer. The goal here is to show that it works at all, not that it is the best method.
Roadmap
[x] Evaluate the saved network on unseen games and compare with a random network
[ ] FastAPI WebSocket server that streams the trained snake's games
[ ] Browser dashboard that draws the live game on a canvas
[ ] Dockerfile for a one-command demo
[ ] Plot the fitness curve from results/history.json
[ ] Unit tests (wall collision, growth, ignored U-turns, seed repeatability)
[ ] Experiment: richer inputs (distance to obstacles, reachable free space) and compare fitness curves against this baseline
