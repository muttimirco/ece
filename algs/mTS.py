from envs.bandits import BanditSet
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import bernoulli

def mTS(bandits, b_test, prior, horizon, verbose=False):
    trajectory = []
    m = len(bandits)
    for t in range(horizon):
        b = np.random.choice(m, p=prior)
        a_max = np.argmax(bandits[b].theta)
        r = b_test.pull(a_max)
        trajectory = trajectory + [r]
        for s in range(m):
            prior[s] = prior[s] * bernoulli.pmf(r, bandits[s].theta[a_max]).item()
        prior = prior / np.sum(prior)
        if verbose:
            print()
            print("step: ", t)
            print("belief: ", b)
            print("a_max: ", a_max)
            print("r: ", r)
            # print("trajectory: ", trajectory)
            print("prior: ", prior)

    return trajectory


# test mTS
# separation = 0.02
# sigma = 0.2
# horizon = 10000
# collection = BanditSet(arms=40, context_size=1, separation=separation)
# # collection.random_collection(collection_size=40, reward_dist='Bernoulli')
# collection.hard_collectionTS(collection_size=20, horizon=horizon)
# task_id = np.random.choice(len(collection.bandits))
# b_test = collection.bandits[task_id]
# a_star = np.argmax(b_test.theta)
# prior = [1 / len(collection.bandits) for _ in range(len(collection.bandits))]
# mTS_trajectory = mTS(collection.bandits, b_test, prior, horizon, verbose=False)
# mTS_regret = np.cumsum(np.max(b_test.theta) - np.array(mTS_trajectory))
# plt.plot(mTS_regret, label='mTS')
# plt.xlabel('Time')
# plt.ylabel('Cumulative Regret')
# plt.title('Comparison of Cumulative Regret over Time')
# plt.legend()
# plt.show()
