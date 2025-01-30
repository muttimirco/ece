import numpy as np
import matplotlib.pyplot as plt

class Bandit():

    def __init__(self, arms=10, context_size=1, reward_dist='Bernoulli', sigma=0.1, heteroscedastic=False, rmax=None, params=None):
        if params is not None:
            self.arms, self.context_size = np.shape(params)
            self.theta = params
        else:
            self.arms, self.context_size = arms, context_size
            self.theta = np.random.rand(arms, context_size)
        if reward_dist == 'Gaussian':
            if heteroscedastic is True:
                self.sigma = np.random.rand(arms) * sigma
            else:
                self.sigma = [sigma for _ in range(arms)]
        self.reward_dist = reward_dist
        self.rmax = rmax

    def pull(self, k, x=None):
        if x is None:
            x = np.ones(self.context_size)
        if self.reward_dist == 'Gaussian':
            r = x @ self.theta[k, :] + np.random.normal(0, self.sigma[k])
        if self.reward_dist == 'Bernoulli':
            r = np.random.binomial(1, np.clip(x @ self.theta[k, :], 0, 1))
        return np.clip(r, 0, self.rmax)
    
    def compute_contextual_mean(self, context_distrubution, n_context=1000):
        contexts = [context_distrubution.sample() for _ in range(samples)]
        mean = np.zeros(self.arms)
        for k in range(self.arms):
            r = [self.pull(k, x

    
class BanditSet():

    def __init__(self, arms, context_size, separation=0):
        self.arms = arms
        self.context_size = context_size
        self.bandits = []
        self.collection_size = 0
        self.separation = separation

    def random_collection(self, collection_size, reward_dist='Gaussian', sigma=0.1, heteroscedastic=False, rmax=1, params=None):
        self.bandits.append(Bandit(self.arms, self.context_size, reward_dist, sigma, heteroscedastic, rmax, params))
        self.collection_size += 1
        for _ in range(collection_size - 1):
            # rejection sampling based on separation
            reject = True
            while(reject):
                bandit = Bandit(self.arms, self.context_size, reward_dist, sigma, heteroscedastic, rmax, params)
                reject = False
                for b in self.bandits:
                    if np.max(np.abs(b.theta - bandit.theta)) < self.separation:
                        reject = True
                        break
            self.bandits.append(bandit)
            self.collection_size += 1

    def hard_collection(self, collection_size, horizon):
        if self.arms < 2 * collection_size:
            raise ValueError("Number of arms is not enough for the ahrd instance (arms < 2 * collection_size)")
        for i in range(collection_size):
            theta = np.zeros(shape=(self.arms, self.context_size))
            theta[0:collection_size] = 1 - 1 / np.sqrt(horizon)
            theta[i] = 1
            theta[collection_size:] = 1 - 1 / np.sqrt(horizon) - self.separation - 0.01
            theta[collection_size + i] = 1 - 1 / np.sqrt(horizon)
            self.bandits.append(Bandit(self.arms, self.context_size, reward_dist='Bernoulli', params=theta))

    def hard_collectionTS(self, collection_size, horizon):
        if self.arms < 2 * collection_size:
            raise ValueError("Number of arms is not enough for the ahrd instance (arms < 2 * collection_size)")
        for i in range(collection_size):
            theta = np.zeros(shape=(self.arms, self.context_size))
            theta[0:collection_size] = 0.5
            theta[i] = 0.5 + 1 / np.sqrt(horizon)
            theta[collection_size:] = 0.5 - self.separation - 0.01
            theta[collection_size + i] = 0.5
            self.bandits.append(Bandit(self.arms, self.context_size, reward_dist='Bernoulli', params=theta))

    def add_bandit(self, bandit):
        for b in self.bandits:
            assert np.max(np.abs(b.theta - bandit.theta)) > self.separation, "Separation condition not met"
        self.bandits.append(bandit)
        self.collection_size += 1  

    def extract_test(self):
        i = np.random.choice(self.collection_size)
        return i, self.bandits[i]
    

class ContextDistribution():

    def __init__(self, context_size, context_bound, dist='uniform'):
        self.context_size = context_size
        self.context_bound = context_bound
        self.dist = dist

    def sample(self):
        if self.dist == 'uniform':
            return np.random.uniform(0, self.context_bound, self.context_size)



# test bandit
# arms = 10
# context_size = 3
# bandit = Bandit(arms=arms, context_size=2, reward_dist='Gaussian', sigma=10, heteroscedastic=True, rmax=10)
# samples=10
# avg = np.ndarray(shape=bandit.arms)
# std = np.ndarray(shape=bandit.arms)
# for k in np.arange(bandit.arms):
#     contexts = np.random.rand(samples, bandit.context_size)
#     print(contexts[4])
#     r = [bandit.pull(k, x) for x in contexts] 
#     avg[k] = np.mean(r)
#     std[k] = np.std(r)
# plt.bar(np.arange(bandit.arms), avg, yerr=std/np.sqrt(samples), capsize=5)
# plt.xlabel('Arm')
# plt.ylabel('Average Reward')
# plt.title('Average Reward with Standard Deviation for Each Arm')
# plt.show()

# test collection
# arms = 2
# context_size = 1
# collection_size = 2
# set = BanditSet(arms, context_size, separation=0.3)
# set.random_collection(collection_size, reward_dist='Gaussian')
# set.add_bandit(Bandit(arms, context_size))

# fig, axs = plt.subplots(1, set.collection_size, figsize=(15, 5))
# for i, bandit in enumerate(set.bandits):
#     avg_theta = np.mean(bandit.theta, axis=1)
#     std_theta = np.std(bandit.theta, axis=1)
#     axs[i].bar(np.arange(bandit.arms), avg_theta, yerr=std_theta, capsize=5)
#     axs[i].set_title(f'Bandit {i+1}')
#     axs[i].set_xlabel('Arm')
#     axs[i].set_ylabel('Theta Value')
#     axs[i].set_ylim(0, 1)
# plt.tight_layout()
# plt.show()

# test hard collection
# arms = 20
# context_size = 1
# collection_size = 10
# collection = BanditSet(arms, context_size, separation=0.4)
# collection.hard_collection(collection_size, horizon=1000)