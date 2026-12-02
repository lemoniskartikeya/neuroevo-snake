import numpy as np

class MLP:
    # MLP = multi-layer perceptron, the plain kind of neural network.
    # It takes 12 numbers in and gives 4 scores out

    def __init__(self, sizes=(12,16,16,4)):
        # Runs automatically when you build a brain.
        # sizes = how many numbers sit in each layer:
        # 12 inputs, two hidden layers of 16, 4 outputs.

        self.sizes = sizes

        self.shapes = list(zip(sizes[:-1], sizes[1:]))

        # One pair per layer: (numbers coming in, numbers going out).
        # sizes[:-1] = (12, 16, 16)  everything except the last
        # sizes[1:]  = (16, 16, 4)   everything except the first
        # zip pairs them up: [(12, 16), (16, 16), (16, 4)]

        self.n_params = sum(a*b +b for a, b in self.shapes)

        # Total numbers the brain owns.
        # For each layer: a*b weights (one per connection) + b biases (one per neuron).
        # (12*16+16) + (16*16+16) + (16*4+4) = 208 + 272 + 68 = 548

        self.W = []
        # Weight grids, one per layer. Empty until load() fills it.

        self.b = []
        # Bias lists, one per layer. Empty until load() fills it.

    def random_genome(self, rng):
        # A genome is one long list holding all 548 numbers of a brain.
        # rng is a numpy random generator, e.g. np.random.default_rng(0)

        return rng.normal(0, 0.5, self.n_params)
        # 548 random numbers centered on 0, mostly between -1 and 1.
        # 0 = center, 0.5 = how spread out they are.
        # Small starting weights keep early outputs gentle and varied.
    
    def load(self, genome):
        # Cut the long genome into weight grids and bias lists.

        self.W, self.b = [], []
        # Clear anything loaded before.

        i = 0
        # Bookmark: where we are in the genome. Start at the beginning.

        for a, b in self.shapes:
            # Once per layer. a = numbers coming in, b = numbers going out.

            self.W.append(genome[i:i + a*b].reshape(a, b))
            # Take the next a*b numbers and fold them into a grid
            # with a rows and b columns. This is the layer's weights.

            i += a*b
            # Move the bookmark past the weights we just used.

            self.b.append(genome[i: i+b])
            # Take the next b numbers as the biases (stay as a flat list).

            i += b
            # Move the bookmark past the biases.
        # After the loop, i should equal 548 (everything used, none left over).

    
    def forward(self, x):
        # Push the 12 input numbers through the layers to get 4 scores

        h = np.asarray(x, dtype=float)
        # Turn the list into a numpy array of decimals.
        # h = "the current numbers", it changes layer by layer.

        last = len(self.W) - 1
        # Index of the final layer. 3 layers means last = 2.

        for k, (W,b) in enumerate(zip(self.W, self.b)):

            # zip pairs each layer's weights with its biases.
            # enumerate adds a counter: k is 0, then 1, then 2

            h = h @ W+b
            # @ is matrix multiplication: every neuron multiplies each
            # incoming number by its own weight and adds them all up.
            # Then + b adds each neuron's bias.
            # Layer 1: 12 numbers @ (12 x 16 grid) gives 16 numbers.

            if k<last:
                # Every layer except the final one.
                h = np.tanh(h)
                # Squash every number into the range -1 to 1.
                # Without this, stacked layers collapse into one big
                # multiplication and the network cannot learn much.
                # We skip it on the output so we keep the raw scores.


        return h
        # The 4 output scores: [up, down, left, right]

    def act(self, x):
        # Choose a move from the 12 input numbers

        return int(np.argmax(self.forward(x)))
        # forward(x) gives 4 scores.
        # np.argmax gives the POSITION of the biggest score, not the score.
        # Example: [0.2, 0.9, -0.1, 0.4] gives 1 (down).
        # int() turns numpy's number type into a plain Python integer.
        # Ties go to the lower position.

if __name__ == "__main__":
    # Runs only when you run this file directly, not when imported.

    from snake_env import SnakeEnv

    net = MLP()
    print(net.n_params)
    # Expected: 548

    rng = np.random.default_rng(0)
    # Random generator with a fixed seed, so results repeat.

    net.load(net.random_genome(rng))
    # Make a random genome and load it into the brain.

    env = SnakeEnv(seed=1)
    # A fresh game to get a real observation

    print(net.forward(env.observe()))
    # Expected: four decimal numbers (the scores).

    print(net.act(env.observe()))
    # Expected: one number from 0 to 3 (the move).


    





