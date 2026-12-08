"""A line-for-line port of the parts of simple_rl (neevparikh fork) this assignment uses:
GridWorldMDP, ValueIteration.run_vi_histories, QLearningAgent, RandomAgent and
run_agents_on_mdp. States are (x, y) tuples, 1-indexed, y pointing up."""
import random
import time
from collections import defaultdict
import numpy as np

ACTIONS = ["up", "down", "left", "right"]
PERP = {"up": ["left", "right"], "down": ["left", "right"], "left": ["up", "down"], "right": ["up", "down"]}
MOVE = {"up": (0, 1), "down": (0, -1), "left": (-1, 0), "right": (1, 0)}


class GridWorld:
    def __init__(self, width=4, height=3, init_loc=(1, 1), goal_locs=((3, 3),), lava_locs=((3, 2),),
                 walls=((2, 2),), gamma=0.95, slip_prob=0.05, step_cost=0.1, lava_cost=1.0):
        self.width, self.height, self.init_loc = width, height, tuple(init_loc)
        self.goals, self.lava, self.walls = set(map(tuple, goal_locs)), set(map(tuple, lava_locs)), set(map(tuple, walls))
        self.gamma, self.slip_prob, self.step_cost, self.lava_cost = gamma, slip_prob, step_cost, lava_cost
        self.cur_state = self.init_loc

    def is_terminal(self, s):
        return s in self.goals or s in self.lava

    def states(self):
        # same construction order as get_all_agent_states, then a set, as in _compute_reachable_state_space
        return list(set((x, y) for x in range(1, self.width + 1) for y in range(1, self.height + 1)
                        if (x, y) not in self.walls))

    def reward(self, s, a, s2):
        if s2 in self.goals:
            return 1.0 - self.step_cost
        if s2 in self.lava:
            return -self.lava_cost
        return -self.step_cost

    def _move(self, s, a):
        x, y = s[0] + MOVE[a][0], s[1] + MOVE[a][1]
        if 1 <= x <= self.width and 1 <= y <= self.height and (x, y) not in self.walls:
            return (x, y)
        return s

    def transition(self, s, a):
        if self.is_terminal(s):
            return s
        if self.slip_prob > random.random():
            a = random.choice(PERP[a])
        return self._move(s, a)

    def execute_agent_action(self, a):
        s2 = self.transition(self.cur_state, a)
        r = self.reward(self.cur_state, a, s2)
        self.cur_state = s2
        return r, s2

    def reset(self):
        self.cur_state = self.init_loc


def value_iteration(mdp, delta=0.0001, max_iterations=500, sample_rate=1000):
    """Port of ValueIteration.run_vi_histories: T(s'|s,a) estimated from samples, in-place backups."""
    t0 = time.perf_counter()
    states = mdp.states()
    T = {s: {a: defaultdict(float) for a in ACTIONS} for s in states}
    for s in states:
        for a in ACTIONS:
            for _ in range(sample_rate):
                T[s][a][mdp.transition(s, a)] += 1.0 / sample_rate

    def q(s, a):
        if mdp.is_terminal(s):
            return 0.0
        return sum(p * mdp.reward(s, a, s2) + mdp.gamma * p * V[s2] for s2, p in T[s][a].items())

    t1 = time.perf_counter()
    V, policy = defaultdict(float), defaultdict(str)
    values, policies, diffs = [], [], []
    max_diff, it = float("inf"), 0
    while max_diff > delta and it < max_iterations:
        max_diff = 0
        for s in states:
            if mdp.is_terminal(s):
                continue
            best = float("-inf")
            for a in ACTIONS:
                qa = q(s, a)
                if qa > best:
                    best, policy[s] = qa, a
            max_diff = max(abs(V[s] - best), max_diff)
            V[s] = best
        values.append(dict(V))
        policies.append(dict(policy))
        diffs.append(max_diff)
        it += 1
    t2 = time.perf_counter()
    return dict(iterations=it, values=values, policies=policies, diffs=diffs,
                t_model=t1 - t0, t_sweeps=t2 - t1, t_total=t2 - t0)


class RandomAgent:
    name = "random"

    def reset(self):
        pass

    def act(self, state, reward):
        return random.choice(ACTIONS)

    def end_of_episode(self):
        pass


class QLearningAgent:
    def __init__(self, alpha=0.2, gamma=0.95, epsilon=0.1, explore="uniform", anneal=False, beta=0.2):
        self.alpha_init, self.gamma, self.epsilon_init = alpha, gamma, epsilon
        self.explore, self.anneal, self.beta = explore, anneal, beta
        self.name = "Q-learning" + ("-softmax" if explore == "softmax" else "")
        self.reset()

    def reset(self):
        self.alpha, self.epsilon = self.alpha_init, self.epsilon_init
        self.q = defaultdict(lambda: defaultdict(float))
        self.step_number, self.episode_number = 0, 0
        self.prev_state = self.prev_action = None

    def act(self, state, reward, learning=True):
        if learning:
            self.update(self.prev_state, self.prev_action, reward, state)
        if self.explore == "softmax":
            qs = np.array([self.q[state][a] for a in ACTIONS])
            p = np.exp(qs / self.beta)
            action = np.random.choice(ACTIONS, 1, p=p / p.sum())[0]
        elif np.random.random() > self.epsilon:
            action = self.max_q(state)[1]
        else:
            action = np.random.choice(ACTIONS)
        self.prev_state, self.prev_action = state, action
        self.step_number += 1
        if learning and self.anneal:
            self._anneal()
        return action

    def update(self, s, a, r, s2):
        if s is None:
            self.prev_state = s2
            return
        target = r if self.terminal(s2) else r + self.gamma * self.max_q(s2)[0]
        self.q[s][a] = (1 - self.alpha) * self.q[s][a] + self.alpha * target

    def max_q(self, s):
        best_a, best = random.choice(ACTIONS), float("-inf")
        order = ACTIONS[:]
        random.shuffle(order)
        for a in order:
            if self.q[s][a] > best:
                best, best_a = self.q[s][a], a
        return best, best_a

    def _anneal(self):
        f = 1.0 + (self.step_number / 1000.0) * (self.episode_number + 1) / 2000.0
        self.alpha, self.epsilon = self.alpha_init / f, self.epsilon_init / f

    def end_of_episode(self):
        self.prev_state = self.prev_action = None
        self.episode_number += 1
        if self.anneal:
            self._anneal()


def run_agent(agent, mdp, instances=5, episodes=60, steps=200):
    """Port of run_agents_on_mdp / run_single_agent_on_mdp: returns reward[instance][episode]."""
    agent.terminal = mdp.is_terminal
    out = np.zeros((instances, episodes))
    for i in range(instances):
        for e in range(episodes):
            mdp.reset()
            state, reward = mdp.cur_state, 0
            for _ in range(steps):
                action = agent.act(state, reward)
                if mdp.is_terminal(state):
                    break
                reward, state = mdp.execute_agent_action(action)
                out[i, e] += reward
            agent.end_of_episode()
        agent.reset()
    return out
