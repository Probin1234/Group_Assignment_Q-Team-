import matplotlib.pyplot as plt
from snake_game import SnakeGame
from agent import DQNAgent
import numpy as np

def train(episodes=500):
    game = SnakeGame(w=200, h=200, block_size=10)
    agent = DQNAgent(state_size=11, action_size=3)

    scores = []
    mean_scores = []

    for episode in range(episodes):
        state = game.reset()
        total_reward = 0
        done = False

        while not done:
            action_idx = agent.get_action(state, training=True)
            action = [0, 0, 0]
            action[action_idx] = 1

            next_state, reward, done, score = game.step(action)
            agent.remember(state, action_idx, reward, next_state, done)

            state = next_state
            total_reward += reward

        loss = agent.train_step()

        scores.append(game.score)
        mean_score = np.mean(scores[-100:])
        mean_scores.append(mean_score)

        if (episode + 1) % 10 == 0:
            print(f"Episode {episode + 1}: Score={game.score}, "
                  f"Mean(100)={mean_score:.2f}, Eps={agent.epsilon:.3f}")

    agent.save('snake_agent.pth')

    # Plot
    plt.figure(figsize=(10, 6))
    plt.plot(scores, alpha=0.6, label='Score')
    plt.plot(mean_scores, linewidth=2, label='Mean Score (100)')
    plt.xlabel('Episode')
    plt.ylabel('Score')
    plt.title('Training Progress')
    plt.legend()
    plt.grid(True)
    plt.savefig('training_results.png')
    print("Training complete! Model saved.")

if __name__ == "__main__":
    train(episodes=500)