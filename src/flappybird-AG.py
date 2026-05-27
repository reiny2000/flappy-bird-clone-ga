import pygame
import random
import numpy as np
import os
import pickle
import time
import sys
import csv
from datetime import datetime

# Rețea Neuronala
class NeuralNetwork:
    # 3 straturi
    def __init__(self, input_size=4, hidden_size=8, output_size=1):
        self.weights1 = np.random.randn(input_size, hidden_size)
        self.weights2 = np.random.randn(hidden_size, output_size)

    # propagarea datelor prin retea si decizie
    def forward(self, x):
        self.layer1 = self.sigmoid(np.dot(x, self.weights1))
        self.output = self.sigmoid(np.dot(self.layer1, self.weights2))
        return self.output

    def sigmoid(self, x):
        return 1 / (1 + np.exp(-x))

    def mutate(self, rate):
        if random.random() < rate:
            self.weights1 += np.random.randn(*self.weights1.shape) * 0.1
        if random.random() < rate:
            self.weights2 += np.random.randn(*self.weights2.shape) * 0.1

    def crossover(self, partner):
        child = NeuralNetwork()
        for i in range(self.weights1.shape[0]):
            for j in range(self.weights1.shape[1]):
                child.weights1[i, j] = self.weights1[i, j] if random.random() < 0.5 else partner.weights1[i, j]
        for i in range(self.weights2.shape[0]):
            for j in range(self.weights2.shape[1]):
                child.weights2[i, j] = self.weights2[i, j] if random.random() < 0.5 else partner.weights2[i, j]
        return child

# Pasare controlata de AI
class Bird:
    def __init__(self, brain=None, width=400, height=600):
        self.WIDTH = width
        self.HEIGHT = height
        self.x = 50
        self.y = height // 2
        self.width = 30
        self.height = 30
        self.velocity = 0
        self.gravity = 0.5
        self.jump_strength = -8
        self.alive = True
        self.score = 0
        self.fitness = 0
        self.brain = brain if brain else NeuralNetwork()

    def update(self):
        if self.alive:
            self.velocity += self.gravity
            self.y += self.velocity

    def jump(self):
        if self.alive:
            self.velocity = self.jump_strength

    # Decide daca sare sau nu
    def think(self, pipes, pipe_width):
        if not self.alive or not pipes:
            return
        pipe = next((p for p in pipes if p[0] + pipe_width > self.x), None)
        if not pipe:
            return
        # Reteaua primeste pozitia pasarii pe Y, viteza pasarii, distanta orizontala pana la urmatoarea teava si distanta verticala pana la deschizatura tevii, toate normalizate
        inputs = [self.y / self.HEIGHT, self.velocity / 10, (pipe[0] - self.x) / self.WIDTH, (pipe[1] - self.y) / self.HEIGHT]
        if self.brain.forward(np.array(inputs)) > 0.5:
            self.jump()

    def draw(self, surface, color_alive=(255, 255, 0), color_dead=(255, 0, 0)):
        pygame.draw.rect(surface, color_alive if self.alive else color_dead, (self.x, self.y, self.width, self.height), 2 if not self.alive else 0)

    def check_collision(self, pipes, pipe_width, pipe_gap, ground_height):
        if self.y + self.height >= self.HEIGHT - ground_height:
            return True
        for pipe in pipes:
            if self.x + self.width > pipe[0] and self.x < pipe[0] + pipe_width and (self.y < pipe[1] or self.y + self.height > pipe[1] + pipe_gap):
                return True
        return False

    def calculate_fitness(self):
        self.fitness = self.score
        return self.fitness

# Algoritm genetic
class AG:
    def __init__(self, populatie=50, width=400, height=600):
        self.WIDTH = width
        self.HEIGHT = height
        self.populatie = populatie
        self.population = [Bird(width=width, height=height) for _ in range(populatie)]
        self.generation = 1
        self.best_fitness = 0
        self.best_bird = None
        self.history = []

    # Verifica daca mai sunt pasari in viata, decide daca sare sau nu si actualizeaza pozitia
    def update(self, pipes, pipe_width, pipe_gap, ground_height):
        all_dead = True
        for bird in self.population:
            if bird.alive:
                all_dead = False
                bird.think(pipes, pipe_width)
                bird.update()
                if bird.check_collision(pipes, pipe_width, pipe_gap, ground_height):
                    bird.alive = False
        return all_dead

    def calculate_fitness(self):
        for bird in self.population:
            bird.calculate_fitness()
            if bird.fitness > self.best_fitness:
                self.best_fitness = bird.fitness
                self.best_bird = bird
        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        self.history.append({
            'generation': self.generation,
            'score': self.best_bird.score if self.best_bird else 0,
            'time': now
        })

    # Selectie prin elitism si copii
    def natural_selection(self, parinti_count, mutatie):
        self.population.sort(key=lambda bird: bird.fitness, reverse=True)
        parinti = self.population[:parinti_count]
        new_population = [Bird(bird.brain, width=self.WIDTH, height=self.HEIGHT) for bird in parinti]
        while len(new_population) < self.populatie:
            parent1, parent2 = random.choices(parinti, k=2)
            child = Bird(parent1.brain.crossover(parent2.brain), width=self.WIDTH, height=self.HEIGHT)
            child.brain.mutate(mutatie)
            new_population.append(child)
        self.population = new_population
        self.generation += 1

    def draw(self, surface, color_alive=(255, 255, 0), color_dead=(255, 0, 0)):
        for bird in self.population:
            bird.draw(surface, color_alive, color_dead)

# Funcții pentru salvarea și încărcarea creierului
def save_best_brain(brain, generation, score):
    os.makedirs("best_brains", exist_ok=True)
    filename = f"best_brains/best_brain_gen{generation}_score{score}.pkl"
    with open(filename, "wb") as f:
        pickle.dump(brain, f)
    return True
    
def save_statistics(history):
    filename = "best_brains/statistics.csv"
    with open(filename, mode='w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['generation', 'score', 'time'])
        writer.writeheader()
        writer.writerows(history)

def load_best_brain(filename):
    with open(filename, "rb") as f:
        brain = pickle.load(f)
    return brain

def main():
    pygame.init()
    WIDTH, HEIGHT = 400, 600
    screen = pygame.display.set_mode((WIDTH, HEIGHT))
    clock = pygame.time.Clock()
    font = pygame.font.SysFont(None, 30)
    game_speed = 60

    SKY_BLUE = (135, 206, 250)
    YELLOW = (255, 255, 0)
    GREEN = (0, 255, 0)
    BROWN = (165, 42, 42)
    WHITE = (255, 255, 255)
    RED = (255, 0, 0)

    # Setari AG
    populatie = 500
    mutatie = 0.25
    parinti = 50
    fast_mode = False # Mod rapid pentru antrenare
    
    # Tevi
    pipes = []
    pipe_width = 60
    pipe_gap = 150
    pipe_speed = 3
    pipe_range = (200, 300)
    
    # Teren
    ground_height = 100
    
    score = 0

    def spawn_pipe():
        pipe_height = random.randint(100, 400)
        distance = random.randint(*pipe_range)
        pipes.append([pipes[-1][0] + distance if pipes else WIDTH, pipe_height])

    def reset():
        nonlocal pipes, score
        pipes = []
        score = 0
        spawn_pipe()

    ga = AG(populatie, WIDTH, HEIGHT)
    spawn_pipe()

    # Incarca un set antrenat daca TRUE
    LOAD_MODE = True
    best_brain = None
    if LOAD_MODE:
        best_brain = load_best_brain("best_brains/best_brain_gen123_score1425.pkl")
        if best_brain:
            ga.population = [Bird(best_brain, width=WIDTH, height=HEIGHT)]

    def draw_text(surface, text, pos, color=WHITE):
        text_surface = font.render(text, True, color)
        surface.blit(text_surface, pos)

    def draw_stats(surface, score):
        draw_text(surface, f"Generation: {ga.generation}", (10, 10))
        draw_text(surface, f"Population: {sum(1 for bird in ga.population if bird.alive)}/{populatie}", (10, 40))
        draw_text(surface, f"Current Score: {score}", (10, 70))
        draw_text(surface, f"Best Score: {ga.best_bird.score if ga.best_bird else 0}", (10, 100))
        
    running = True
    
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_s and ga.best_bird:
                    success = save_best_brain(ga.best_bird.brain, ga.generation, ga.best_bird.score)
                    if success:
                        save_statistics(ga.history)
                        draw_text(screen, "salvat", (WIDTH//2 - 100, HEIGHT//2))
                        pygame.display.flip()
                        time.sleep(1)

        for pipe in pipes:
            pipe[0] -= pipe_speed

        if pipes and pipes[0][0] < -pipe_width:
            pipes.pop(0)
            for bird in ga.population:
                if bird.alive:
                    bird.score += 1
                    score = bird.score
            spawn_pipe()

        if pipes and pipes[-1][0] < WIDTH - pipe_range[0]:
            spawn_pipe()

        all_dead = ga.update(pipes, pipe_width, pipe_gap, ground_height)

        if all_dead:
            if not LOAD_MODE:
                ga.calculate_fitness()
                ga.natural_selection(parinti, mutatie)
                reset()
            else:
                pygame.quit()

        screen.fill(SKY_BLUE)
        for pipe in pipes:
            pygame.draw.rect(screen, GREEN, (pipe[0], 0, pipe_width, pipe[1]))
            pygame.draw.rect(screen, GREEN, (pipe[0], pipe[1] + pipe_gap, pipe_width, HEIGHT - pipe[1] - pipe_gap))
        pygame.draw.rect(screen, BROWN, (0, HEIGHT - ground_height, WIDTH, ground_height))
        ga.draw(screen, YELLOW, RED)
        draw_stats(screen, score)
        pygame.display.flip()
            
        if not fast_mode:
            clock.tick(game_speed)
        else:
            time.sleep(0.001)

    pygame.quit()

if __name__ == "__main__":
    main()
