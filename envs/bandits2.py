import numpy as np
import matplotlib.pyplot as plt

class Bandit():

    def __init__(self, arms=10, context_size=1, reward_dist='Gaussian', sigma=0.1, heteroscedastic=False, rmax=None, params=None):
        if params is not None:
            self.arms, self.contex_size = arms, context_size = np.shape(params)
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

# test
arms = 10
context_size = 3
bandit = Bandit(arms=arms, context_size=2, reward_dist='Gaussian', sigma=10, heteroscedastic=True, rmax=10)
samples=10
avg = np.ndarray(shape=bandit.arms)
std = np.ndarray(shape=bandit.arms)
for k in np.arange(bandit.arms):
    contexts = np.random.rand(samples, bandit.context_size)
    print(contexts[4])
    r = [bandit.pull(k, x) for x in contexts] 
    avg[k] = np.mean(r)
    std[k] = np.std(r)
plt.bar(np.arange(bandit.arms), avg, yerr=std/np.sqrt(samples), capsize=5)
plt.xlabel('Arm')
plt.ylabel('Average Reward')
plt.title('Average Reward with Standard Deviation for Each Arm')
plt.show()