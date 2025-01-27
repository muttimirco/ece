from envs.bandits import BanditSet
from algs.dt_ece import meta_training, test
from algs.mUCB import mUCB
import numpy as np
import matplotlib.pyplot as plt
import os
import csv

# experiment parameters
collection_size = 40
arms = 40
separation = 0.04
reward_dist = 'Bernoulli'
sigma = 0.5
heteroscedastic = False
rmax=5
context_size = 1
algorithms = ['DT-ECE', 'mUCB']
dt_ece_n_samples = 500
horizon = 10000
runs = 20
misspecification = False
n_est = 0


# setting up
output_dir = '/Users/mirco/Research/meta/output_coding/repo/data/synthetic/bandits' + str(collection_size) + '_arms' + str(arms) + '_lambda' + str(separation).replace('.', '_') + '_distribution' + str(reward_dist)
os.makedirs(output_dir, exist_ok=True)
seeds = np.random.randint(0, 1000, runs)
regret = np.zeros((runs, horizon, len(algorithms)))


# run seed
for s, seed in enumerate(seeds):
    np.random.seed(seed)
    print("seed: ", s)

    # create random instance
    collection = BanditSet(arms=arms, context_size=context_size, separation=separation)
    collection.random_collection(collection_size=collection_size, reward_dist=reward_dist, sigma=sigma, heteroscedastic=heteroscedastic, rmax=rmax)
    ######### context distribution

    # meta training
    est_bandits, tree = meta_training(collection, context_dist=None, n_est=n_est)

    # extract a test task
    task_id = np.random.choice(len(est_bandits.bandits))
    b_test = est_bandits.bandits[task_id]

    # run algorithms
    for i, alg in enumerate(algorithms):
        if alg == 'DT-ECE':
            trajectory = test(b_test, tree, n_samples=dt_ece_n_samples, horizon=horizon)
        elif alg == 'mUCB':
            trajectory = mUCB(est_bandits.bandits, b_test, sigma, horizon)
        regret[s, :, i] = np.cumsum(np.max(b_test.theta) - np.array(trajectory))


# results
mean_regret = np.mean(regret, axis=0)
std_regret = np.std(regret, axis=0)
conf_interval = 1.96 * std_regret / np.sqrt(runs)

# plot mean regret with confidence intervals
plt.figure()
for i, alg in enumerate(algorithms):
    plt.plot(mean_regret[:, i], label=f'{alg} Mean Regret')
    plt.fill_between(range(horizon), 
                        mean_regret[:, i] - conf_interval[:, i], 
                        mean_regret[:, i] + conf_interval[:, i], 
                        alpha=0.2)
plt.xlabel('Time')
plt.ylabel('Cumulative Regret')
plt.title('Mean Cumulative Regret with 95% Confidence Interval\n (Lambda: {:.2f})'.format(separation))
plt.legend()
plt.savefig(f'{output_dir}/regret.pdf')
# seeds to a CSV file
with open(f'{output_dir}/seeds.csv', 'w', newline='') as f:
    writer = csv.writer(f)
    writer.writerow(['Run', 'Seed'])
    for i, seed in enumerate(seeds):
        writer.writerow([i, seed])
# save regret arrays to a CSV file
for i, alg in enumerate(algorithms):
    with open(f'{output_dir}/regret_{alg}.csv', 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['Time', 'Mean Regret', 'Confidence Interval'])
        for t in range(horizon):
            writer.writerow([t, mean_regret[t, i], conf_interval[t, i]])