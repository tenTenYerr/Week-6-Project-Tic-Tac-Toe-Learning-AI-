# play_game.py
import argparse
from tic_tac_toe import TicTacToe
from q_learning_agent import QLearningAgent
import os


def human_vs_agent(q_table_path='results/q_table.pkl'):
    env = TicTacToe()
    agent = QLearningAgent()
    if os.path.exists(q_table_path):
        agent.load(q_table_path)
    else:
        print('No trained Q-table found at', q_table_path)
        return

    state = env.reset()
    while True:
        env.render()
        # human plays as O (2), agent is X (1) and moves first
        # agent move
        avail = env.available_actions()
        action = agent.select_action(state, avail, explore=False)
        state, reward, done = env.step(action, 1)
        print(f'Agent moved to {action}')
        if done:
            env.render()
            if reward == 1:
                print('Agent (X) wins!')
            else:
                print('Draw!')
            break

        env.render()
        # human move
        avail = env.available_actions()
        print('Available moves:', avail)
        while True:
            try:
                human_action = int(input('Your move (0-8): ').strip())
                if human_action in avail:
                    break
                else:
                    print('Invalid move, choose from', avail)
            except Exception:
                print('Enter a number 0-8')
        state, reward, done = env.step(human_action, 2)
        if done:
            env.render()
            if env.current_winner == 2:
                print('You (O) win!')
            else:
                print('Draw!')
            break

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--q', type=str, default='results/q_table.pkl')
    args = parser.parse_args()
    human_vs_agent(args.q)
