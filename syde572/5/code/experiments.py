import json
import random
import numpy as np
from gridworld import GridWorld, value_iteration, QLearningAgent, RandomAgent, run_agent

# Problem 1 worlds (1-indexed, x right, y up)
WORLD = dict(width=4, height=4, init_loc=(1, 1), goal_locs=[(4, 4)], lava_locs=[(4, 3)], walls=[(1, 2)])
BLOCKED = dict(width=4, height=4, init_loc=(1, 1), goal_locs=[(4, 4)], lava_locs=[], walls=[(1, 2), (2, 1), (2, 2)])

# Problem 2: defaults of q_learning_viz_example.py
Q_WALLS = [(2, 1), (3, 1), (4, 1), (10, 1), (6, 2), (7, 2), (8, 2), (9, 2), (10, 2), (1, 3), (2, 3), (4, 3), (1, 4),
           (2, 4), (4, 4), (5, 4), (6, 4), (10, 4), (1, 5), (4, 5), (5, 5), (6, 5), (7, 5), (9, 5), (10, 5), (1, 6),
           (4, 6), (5, 6), (6, 6), (7, 6), (8, 6), (9, 6), (10, 6), (1, 7), (7, 7), (8, 7), (9, 7), (10, 7), (4, 8),
           (5, 8), (7, 8), (1, 9), (2, 9), (3, 9), (4, 9), (5, 9), (7, 9), (9, 9), (10, 9), (1, 10), (2, 10),
           (3, 10), (9, 10), (10, 10)]
Q_WORLD = dict(width=10, height=10, init_loc=(1, 1), goal_locs=[(10, 8)],
               lava_locs=[(9, 1), (8, 5), (2, 5), (8, 3), (1, 8)], walls=Q_WALLS)
Q_BLOCKED = {**Q_WORLD, "walls": Q_WALLS + [(1, 2), (2, 2)]}


def seed(k=0):
    random.seed(k)
    np.random.seed(k)


def grid(mdp, run, k=-1):
    """Snapshot k of a VI run as JSON: value and greedy action per open cell."""
    V, P = run["values"][k], run["policies"][k]
    return {f"{x},{y}": [V.get((x, y), 0.0), P.get((x, y), "")] for x in range(1, mdp.width + 1)
            for y in range(1, mdp.height + 1) if (x, y) not in mdp.walls}


def outcomes(agent, mdp, instances=30, episodes=60, steps=200):
    agent.terminal = mdp.is_terminal
    end = np.zeros((instances, episodes))
    for i in range(instances):
        for e in range(episodes):
            mdp.reset()
            s, r = mdp.cur_state, 0
            for _ in range(steps):
                a = agent.act(s, r)
                if mdp.is_terminal(s):
                    break
                r, s = mdp.execute_agent_action(a)
            end[i, e] = 1 if s in mdp.goals else -1 if s in mdp.lava else 0
            agent.end_of_episode()
        agent.reset()
    last = end[:, -20:]
    return dict(goal=float(np.mean(last == 1)), lava=float(np.mean(last == -1)), timeout=float(np.mean(last == 0)))


def main():
    R = {"p1": {}, "p2": {}}

    # (a), (b): discount factors, delta fixed at 0.0001
    for g in (0.95, 0.9, 0.7, 0.1, 0.001, 1.0):
        seed()
        mdp = GridWorld(gamma=g, **WORLD)
        run = value_iteration(mdp)
        R["p1"][f"gamma_{g}"] = dict(iterations=run["iterations"], grid=grid(mdp, run))

    # (b)(ii) a world where gamma = 1 cannot converge: the start can never reach a terminal state
    seed()
    run = value_iteration(GridWorld(gamma=1.0, **BLOCKED))
    R["p1"]["gamma1_blocked"] = dict(iterations=run["iterations"], v_start=run["values"][-1][(1, 1)], last_diff=run["diffs"][-1])

    # (c): delta, gamma fixed at 0.95
    R["p1"]["delta"] = {}
    for d in (1, 0.1, 0.01, 0.001, 0.0001):
        seed()
        run = value_iteration(GridWorld(gamma=0.95, **WORLD), delta=d)
        R["p1"]["delta"][str(d)] = dict(iterations=run["iterations"], diffs=run["diffs"], v_start=run["values"][-1][(1, 1)])

    # (d): start walled in
    seed()
    mdp = GridWorld(**BLOCKED)
    run = value_iteration(mdp)
    R["p1"]["blocked"] = dict(iterations=run["iterations"], grid=grid(mdp, run),
                              v_start=[v[(1, 1)] for v in run["values"]])

    # (e): grid sizes, all other parameters default (goal (3,3), lava (3,2), wall (2,2))
    R["p1"]["sizes"] = []
    for n in (5, 10, 15, 20, 25):
        runs = []
        for k in range(3):
            seed(k)
            runs.append(value_iteration(GridWorld(width=n, height=n)))
        best = min(runs, key=lambda r: r["t_total"])
        R["p1"]["sizes"].append(dict(n=n, states=n * n - 1, iterations=best["iterations"], t_model=best["t_model"],
                                     t_sweeps=best["t_sweeps"], t_total=best["t_total"]))

    # Problem 2: the demo's "agent" mode, 5 instances x 60 episodes x 200 steps, Q-learning vs random
    seed()
    mdp = GridWorld(gamma=0.95, **Q_WORLD)
    run = value_iteration(mdp)
    R["p2"]["vi"] = dict(grid=grid(mdp, run), v_start=run["values"][-1][(1, 1)])

    configs = {
        "default": {}, "epsilon_0.01": dict(epsilon=0.01), "epsilon_0.5": dict(epsilon=0.5),
        "epsilon_0.99": dict(epsilon=0.99), "epsilon_1": dict(epsilon=1.0), "epsilon_0": dict(epsilon=0.0),
        "alpha_0.01": dict(alpha=0.01), "alpha_0.5": dict(alpha=0.5), "alpha_0.99": dict(alpha=0.99),
        "softmax": dict(explore="softmax"), "anneal": dict(anneal=True),
    }
    seed()
    R["p2"]["random"] = dict(rewards=run_agent(RandomAgent(), mdp).tolist(), outcomes=outcomes(RandomAgent(), mdp))
    for name, kw in configs.items():
        seed()
        R["p2"][name] = dict(rewards=run_agent(QLearningAgent(**kw), mdp).tolist(),
                             outcomes=outcomes(QLearningAgent(**kw), mdp))

    # annealing schedule seen by the agent over one 60-episode instance
    agent = QLearningAgent(anneal=True)
    seed()
    eps = []
    agent.terminal = mdp.is_terminal
    for e in range(60):
        mdp.reset()
        s, r = mdp.cur_state, 0
        for _ in range(200):
            a = agent.act(s, r)
            if mdp.is_terminal(s):
                break
            r, s = mdp.execute_agent_action(a)
        eps.append(agent.epsilon)
        agent.end_of_episode()
    R["p2"]["anneal_epsilon"] = eps

    # (f): start walled in
    seed()
    mdp = GridWorld(gamma=0.95, **Q_BLOCKED)
    ag = QLearningAgent()
    R["p2"]["blocked"] = dict(rewards=run_agent(ag, mdp).tolist())
    seed()
    R["p2"]["blocked_random"] = dict(rewards=run_agent(RandomAgent(), mdp).tolist())

    json.dump(R, open("results.json", "w"))

    for g in (0.95, 0.9, 0.7, 0.1, 0.001, 1.0):
        print(f"gamma {g}: {R['p1'][f'gamma_{g}']['iterations']} iterations, V(start) {R['p1'][f'gamma_{g}']['grid']['1,1'][0]:.4f}")
    print("gamma 1 blocked:", R["p1"]["gamma1_blocked"])
    for d, v in R["p1"]["delta"].items():
        print(f"delta {d}: {v['iterations']} iterations, V(start) {v['v_start']:.4f}")
    b = R["p1"]["blocked"]
    print("blocked:", b["iterations"], "iterations, V(start)", b["v_start"][-1])
    for s in R["p1"]["sizes"]:
        print(s)
    print("VI value of Q-learning start:", R["p2"]["vi"]["v_start"])
    for k, v in R["p2"].items():
        if isinstance(v, dict) and "rewards" in v:
            r = np.array(v["rewards"])
            print(f"{k:14s} cumulative {r.sum(1).mean():8.1f}", v.get("outcomes", ""))


if __name__ == "__main__":
    main()
