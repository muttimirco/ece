import numpy as np
import matplotlib.pyplot as plt

class Bandit():

    def __init__(self, K=10, dist='Gaussian', sigma=0.1, rmax=None, params=None):
        if params is not None:
            self.K = K = len(params)
            self.theta = params
        else:
            self.K = K
            self.theta = np.random.rand(K)
        if dist == 'Gaussian':
            self.sigma = sigma
        self.dist = dist
        self.rmax = rmax

    def pull(self, k, n):
        if self.dist == 'Gaussian':
            r = np.random.normal(self.theta[k], self.sigma, n)
        if self.dist == 'Bernoulli':
            r = np.random.binomial(1, self.theta[k], n)
        return np.clip(r, 0, self.rmax)


class ContextualBandit():

    def __init__(self, K=10, d=10, dist='Gaussian', sigma=0.1, rmax=None, params=None):
        if params is not None:
            self.K, self.d = K, d = np.shape(params)
            self.theta = params
        else:
            self.K, self.d = K, d
            self.theta = np.random.rand(K, d)
        if dist == 'Gaussian':
            self.sigma = sigma
        self.dist = dist
        self.rmax = rmax

    def pull(self, k, x, n):
        if self.dist == 'Gaussian':
            print(x.T, self.theta[k,:])
            r = x.T @ self.theta[k, :] + np.random.normal(0, self.sigma, n)
        if self.dist == 'Bernoulli':
            r = np.random.binomial(1, x @ self.theta[k, :], n)
        return np.clip(r, 0, self.rmax)

# testing bandit
# K = 10
# bandit = Bandit(K=K, dist='Gaussian', rmax=1)
# print('paramters vector: ', bandit.mu)
# samples=10
# avg = np.ndarray(shape=bandit.K)
# std = np.ndarray(shape=bandit.K)
# for k in np.arange(bandit.K):
#     r = bandit.pull(k, samples)
#     avg[k] = np.mean(r)
#     std[k] = np.std(r)
# plt.bar(np.arange(bandit.K), avg, yerr=std/np.sqrt(samples), capsize=5)
# plt.xlabel('Arm')
# plt.ylabel('Average Reward')
# plt.title('Average Reward with Standard Deviation for Each Arm')
# plt.show()

# testing contextual bandit
K = 5
d = 2
bandit = ContextualBandit(K=K, d=d, dist='Gaussian', rmax=1)
samples=10
avg = np.ndarray(shape=bandit.K)
std = np.ndarray(shape=bandit.K)
for k in np.arange(bandit.K):
    x = np.random.rand(1, d)
    r = bandit.pull(k, x[0], samples)
    avg[k] = np.mean(r)
    std[k] = np.std(r)
plt.bar(np.arange(bandit.K), avg, yerr=std/np.sqrt(samples), capsize=5)
plt.xlabel('Arm')
plt.ylabel('Average Reward')
plt.title('Average Reward with Standard Deviation for Each Arm')
plt.show()