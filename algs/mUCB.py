from envs.bandits import BanditSet, ContextDistribution
import numpy as np
import matplotlib.pyplot as plt

def mUCB(bandits, b_test, sigma, horizon, verbose=False):
    trajectory = []
    m = len(bandits)
    counts = np.zeros(m)
    gain = np.zeros(m)
    for t in range(horizon):
        consistent = [s for s, b in enumerate(bandits) if gain[s] <= sigma * np.sqrt(6 * counts[s] * np.log(horizon))]
        max = -1
        for s in consistent:
            if np.max(bandits[s].theta) >= max:
                max = np.max(bandits[s].theta)
                b = s
        a_max = np.argmax(bandits[b].theta)
        r = b_test.pull(a_max)
        gain[b] = gain[b] + (bandits[b].theta[a_max] - r)
        counts[b] = counts[b] + 1
        trajectory = trajectory + [r]
        if verbose:
            print()
            print("step: ", t)
            print("counts: ", counts)
            print("gain: ", gain)
            print("consistent: ", consistent)
            print("belief: ", b)
            print("a_max: ", a_max)
            print("r: ", r)
            print("trajectory: ", trajectory)

    return trajectory

def mUCBcontextual(bandits, b_test, sigma, horizon, context_dist, verbose=False):
    trajectory = []
    trajectory_star = []
    m = len(bandits)
    counts = np.zeros(m)
    gain = np.zeros(m)
    for t in range(horizon):
        consistent = [s for s, b in enumerate(bandits) if gain[s] <= sigma * np.sqrt(6 * counts[s] * np.log(horizon))]
        x = context_dist.sample(1)
        max = -1
        for s in consistent:
            if np.max(bandits[s].optimal_value(x)) >= max:
                max = np.max(bandits[s].optimal_value(x))
                b = s
        a_max = np.argmax(bandits[b].optimal_arm(x))
        r = b_test.pull(a_max, x=x).item()
        gain[b] = gain[b] + (bandits[b].optimal_value(x) - r)
        counts[b] = counts[b] + 1
        trajectory = trajectory + [r]
        trajectory_star = trajectory_star + [b_test.optimal_value(x)]
        if verbose:
            print()
            print("step: ", t)
            print("counts: ", counts)
            print("gain: ", gain)
            print("consistent: ", consistent)
            print("belief: ", b)
            print("a_max: ", a_max)
            print("r: ", r)
            print("trajectory: ", trajectory)

    return trajectory, trajectory_star


# test mUCB
# separation = 0.2
# sigma = 0.2
# horizon = 1000
# collection = BanditSet(arms=10, context_size=1, separation=separation)
# collection.random_collection(collection_size=20, reward_dist='Gaussian', sigma=sigma, rmax=10)
# task_id = np.random.choice(len(collection.bandits))
# b_test = collection.bandits[task_id]
# a_star = np.argmax(b_test.theta)
# mUCB_trajectory = mUCB(collection.bandits, b_test, sigma, horizon)
# mUCB_regret = np.cumsum(np.max(b_test.theta) - np.array(mUCB_trajectory))
# plt.plot(mUCB_regret, label='mUCB')
# plt.xlabel('Time')
# plt.ylabel('Cumulative Regret')
# plt.title('Comparison of Cumulative Regret over Time')
# plt.legend()
# plt.show()

# test mUCBcontextual
# separation = 0.2
# sigma = 0.5
# horizon = 10000
# collection = BanditSet(arms=5, context_size=2, separation=separation)
# context_dist = ContextDistribution(collection.context_size)
# collection.random_collection(collection_size=1, reward_dist='Bernoulli', sigma=sigma, heteroscedastic=True, rmax=10, context_distribution=context_dist)
# task_id = np.random.choice(len(collection.bandits))
# b_test = collection.bandits[task_id]
# a_star = np.argmax(b_test.theta)
# mUCB_trajectory, mUCB_trajectory_star = mUCBcontextual(collection.bandits, b_test, sigma, horizon, context_dist)
# mUCB_regret = np.cumsum(np.array(mUCB_trajectory_star) - np.array(mUCB_trajectory))
# plt.plot(mUCB_regret, label='mUCB')
# plt.xlabel('Time')
# plt.ylabel('Cumulative Regret')
# plt.title('Comparison of Cumulative Regret over Time')
# plt.legend()
# plt.show()

