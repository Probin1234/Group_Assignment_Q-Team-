import pygame
import torch
from agent import DQNAgent
from snake_game import SnakeGame
from enum import Enum
from collections import namedtuple

# Initialize Pygame for rendering
pygame.init()

# Colors
WHITE = (255, 255, 255)
RED = (200, 0, 0)
GREEN = (0, 255, 0)
BLACK = (0, 0, 0)

def draw_game(game, screen, block_size):
    screen.fill(BLACK)

    # Draw food
    pygame.draw.rect(screen, RED, pygame.Rect(game.food.x, game.food.y, block_size, block_size))

    # Draw snake
    for segment in game.snake:
        pygame.draw.rect(screen, GREEN, pygame.Rect(segment.x, segment.y, block_size, block_size))

    pygame.display.flip()

def play():
    # Game settings
    block_size = 20
    width = 200
    height = 200
    game = SnakeGame(w=width, h=height, block_size=block_size)
    agent = DQNAgent()
    
    # Load trained model
    agent.load("snake_agent.pth")
    agent.model.eval()

    screen = pygame.display.set_mode((width, height))
    clock = pygame.time.Clock()

    running = True
    while running:
        # Handle quitting the game
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False

        state = game.get_state()
        action_idx = agent.get_action(state, training=False)
        action = [0, 0, 0]
        action[action_idx] = 1

        next_state, reward, done, score = game.step(action)

        draw_game(game, screen, block_size)
        clock.tick(10)  # Adjust speed

        if done:
            print("Score:", score)
            game.reset()

    pygame.quit()

if __name__ == "__main__":
    play()
