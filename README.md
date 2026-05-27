# Flappy Bird — Genetic Algorithm AI

A Flappy Bird clone in Python where birds are controlled by neural networks trained through a genetic algorithm. Each generation, the best-performing birds survive, reproduce, and mutate — gradually learning to navigate through the pipes.

## How It Works

### Game mechanics
- A bird moves only along the Y axis, passing through gaps between pipe pairs
- Pipe gap positions are randomized; pipe spacing varies randomly
- Collision is detected by comparing the bird's rectangle against each pipe's top and bottom sections
- Dead birds are still rendered (in red) but no longer updated

### Neural network (brain)
Each bird has a small feedforward neural network:

| Layer | Size |
|---|---|
| Input | 4 neurons |
| Hidden | 8 neurons |
| Output | 1 neuron |

**Inputs** (all normalized):
1. Bird's Y position
2. Bird's Y velocity
3. Horizontal distance to the next pipe
4. Vertical distance to the pipe gap center

**Output:** a value between 0 and 1 — if `> 0.5`, the bird jumps

### Genetic algorithm
- A population of N birds plays each round
- After each round, the top performers survive and are kept for the next generation
- Survivors are used as parents to generate offspring
- **Crossover:** each weight has a 50% chance of being inherited from either parent
- **Mutation:** after crossover, each weight matrix independently has a chance to be nudged by a small random matrix (scaled by 0.1)
- Weights are initialized randomly from a normal distribution

## Requirements

```
python >= 3.x
pygame
numpy
```

Install dependencies:
```bash
pip install pygame numpy
```

## Running

```bash
python src/flappybird-AG.py
```

![Neural network architecture](nn.svg)