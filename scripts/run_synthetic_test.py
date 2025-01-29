from envs.bandits import BanditSet
from algs.dt_ece import meta_training, test
from algs.mUCB import mUCB
import numpy as np
import matplotlib.pyplot as plt

# Create a synthetic bandit set (non contextual, no misspecification)
separation = 0.2
sigma = 0.5
collection = BanditSet(arms=10, context_size=1, separation=separation)
collection.random_collection(collection_size=20, reward_dist='Bernoulli', sigma=sigma, heteroscedastic=True, rmax=10)
est_bandits, tree = meta_training(collection, context_dist=None, n_est=0)

# extract a test task
task_id = np.random.choice(len(est_bandits.bandits))
b_test = est_bandits.bandits[task_id]
a_star = np.argmax(b_test.theta)

# test run
horizon = 1000
n_samples = 20 # int(np.ceil(np.log(horizon) / (separation ** 2)))
trajectory = test(b_test, tree, n_samples=n_samples, horizon=horizon, adaptive=True, verbose=True)
print("a_star: ", a_star)
print()

# plot regret
regret = np.cumsum(np.max(b_test.theta) - np.array(trajectory))
plt.plot(regret)
plt.xlabel('Time')
# plt.ylim(0, horizon)
plt.ylabel('Cumulative Regret')
plt.title('Cumulative Regret over Time')
plt.show()

# mUCB
mUCB_trajectory = mUCB(est_bandits.bandits, b_test, sigma, horizon)
# plot mUCB regret
mUCB_regret = np.cumsum(np.max(b_test.theta) - np.array(mUCB_trajectory))
plt.plot(mUCB_regret, label='mUCB')
plt.plot(regret, label='DT-ECE')
plt.xlabel('Time')
plt.ylabel('Cumulative Regret')
plt.title('Comparison of Cumulative Regret over Time')
plt.legend()
plt.show()