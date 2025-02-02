from envs.bandits import Bandit, BanditSet
from scipy.stats import binomtest
import numpy as np
import matplotlib.pyplot as plt

class Node():
    def __init__(self, bandits):
        self.bandits = bandits
        self.test = None
        self.left = None
        self.right = None

def compute_even_split(bandits, separation, thresh_type='discretized'):
    split_index = -1
    for arm in range(bandits[0].arms):
        params = [b.mu[arm] for b in bandits]
        if thresh_type == 'median':
            thresh = np.median(params)
            left = np.sum(params <= thresh - separation / 2)
            right = np.sum(params > thresh + separation / 2)
            index = min(left, right)
            if index >= split_index:
                split_index = index
                split_thresh = thresh
                split_arm = arm
        if thresh_type == 'discretized':
            for thresh in np.linspace(0, 1, 100):
                left = np.sum(params <= thresh - separation / 2)
                right = np.sum(params > thresh + separation / 2)
                index = min(left, right)
                if index >= split_index:
                    split_index = index
                    split_thresh = thresh
                    split_arm = arm
    return (split_arm, split_thresh)

def compute_decision_tree(node, separation):
    bandits = node.bandits
    if len(bandits) == 1:
        return
    test = compute_even_split(bandits, separation)
    left = [b for b in bandits if b.mu[test[0]] <= test[1] + separation / 2]
    right = [b for b in bandits if b.mu[test[0]] > test[1] - separation / 2]
    node.test, node.left, node.right = test, Node(left), Node(right)
    compute_decision_tree(node.left, separation)
    compute_decision_tree(node.right, separation)

def compute_depth(node, depth=0):
    if node.left is None:
        return depth
    return max(compute_depth(node.left, depth + 1), compute_depth(node.right, depth + 1))

def compute_separation(bandits):
    true_separation = 1
    for i, b in enumerate(bandits):
        for j in range(i+1, len(bandits)):
            sep = np.max(np.abs(b.mu - bandits[j].mu))
            if sep < true_separation:
                true_separation = sep
    return sep

def meta_training(bandits, context_dist=None, n_est=0):
    collection_size = bandits.collection_size
    arms = bandits.arms
    context_size = bandits.context_size
    context_dist = context_dist

    # estimation
    est_bandits = BanditSet(arms, context_size)
    if n_est > 0:
        for b in bandits:
            for k in range(arms):
                # ... linear regressiom
                pass
            est_bandit = Bandit(arms, context_size)
            est_bandits.append(est_bandit)
    else:
        est_bandits = bandits

    # decision tree
    root = Node(est_bandits.bandits)
    compute_decision_tree(root, est_bandits.separation)

    return est_bandits, root

def test(b_test, tree, n_samples, horizon, adaptive=False, verbose=False):
    step = 0
    trajectory = []
    while(step < horizon):
        test = tree.test
        if adaptive:
            if verbose:
                print("adaptive sampling")
            samples = []
            successes = 0
            confidence = 0.05
            for m in range(1, min(n_samples, horizon - step)):
                sample = b_test.pull(test[0])
                step = step + 1
                if sample == 1:
                    successes += 1
                samples = samples + [sample]
                statistic = binomtest(successes, m, test[1], 'two-sided')
                if verbose:
                    print()
                    print("m: ", m)
                    print("successes:", successes)
                    print("pvalue:", statistic.pvalue)
                    print("confidence:", confidence)
                    print("samples: ", samples)
                    print()
                if statistic.pvalue < confidence:
                    break
        else:
            step = step + min(n_samples, horizon - step)
            samples = [b_test.pull(test[0]) for _ in range(n_samples)]
        trajectory = trajectory + samples
        if verbose:
            print()
            print("step: ", step)
            print("test: ", test)
            true_separation = compute_separation(tree.bandits)
            print("true separation", true_separation)
            print("n_samples", n_samples)
        if np.mean(samples) <= test[1]:
            tree = tree.left
            if verbose:
                print("mean: ", np.mean(samples), " <= ", test[1], " go left")
        else:
            tree = tree.right
            if verbose:
                print("mean: ", np.mean(samples), " > ", test[1], " go right")
        if len(tree.bandits) == 1:
            if verbose:
                print("task identified!")
            break
    b_hat = tree.bandits[0]
    a_hat = np.argmax(b_hat.theta)
    if verbose:
        print("best arm: ", a_hat)
    samples = [b_test.pull(a_hat) for _ in range(horizon - step)]
    trajectory = trajectory + samples
    return trajectory

def test_contextual(b_test, context_dist, tree, n_samples, horizon, adaptive=False, verbose=False):
    step = 0
    trajectory = []
    trajectory_star = []
    while(step < horizon):
        test = tree.test
        samples = []
        samples_star = []
        if adaptive:
            if verbose:
                print("adaptive sampling")
            successes = 0
            confidence = 0.05
        for m in range(1, min(n_samples, horizon - step)):
            x_sample = context_dist.sample(1)
            sample = b_test.pull(test[0], x=x_sample)
            step = step + 1
            samples = samples + [sample.item()]
            samples_star = samples_star + [b_test.optimal_value(x_sample)]
            if adaptive:
                if sample == 1:
                    successes += 1
                statistic = binomtest(successes, m, test[1], 'two-sided')
                if verbose:
                    print()
                    print("m: ", m)
                    print("successes:", successes)
                    print("pvalue:", statistic.pvalue)
                    print("confidence:", confidence)
                    print("samples: ", samples)
                    print()
                if statistic.pvalue < confidence:
                    break
        trajectory = trajectory + samples
        trajectory_star = trajectory_star + samples_star
        if verbose:
            print()
            print("step: ", step)
            print("test: ", test)
            true_separation = compute_separation(tree.bandits)
            print("true separation", true_separation)
            print("n_samples", n_samples)
        if np.mean(samples) <= test[1]:
            tree = tree.left
            if verbose:
                print("mean: ", np.mean(samples), " <= ", test[1], " go left")
        else:
            tree = tree.right
            if verbose:
                print("mean: ", np.mean(samples), " > ", test[1], " go right")
        if len(tree.bandits) == 1:
            if verbose:
                print("task identified!")
            break
    b_hat = tree.bandits[0]
    for t in range(horizon - step):
        x_sample = context_dist.sample(1)
        a_hat = b_hat.optimal_arm(x_sample)
        sample = b_test.pull(a_hat, x=x_sample)
        trajectory = trajectory + [sample.item()]
        trajectory_star = trajectory_star + [b_test.optimal_value(x_sample)]
        if verbose:
            a_star = b_test.optimal_arm(x_sample)
            print("x: ", x_sample)
            print("mu_hat: ", b_hat.optimal_value(x_sample))
            print("best arm: ", a_hat)
            print("mu_star: ", b_test.optimal_value(x_sample))
            print("true best arm: ", a_star)
    return trajectory, trajectory_star





# # TEST
# collection = BanditSet(arms=5, context_size=1, separation=0.2)
# collection.random_collection(collection_size=10, reward_dist='Bernoulli')
# est_bandits, tree = meta_training(collection, context_dist=None, n_est=0)
## test run on test task
# b_test = est_bandits.bandits[0]
# a_star = np.argmax(b_test.theta)
# trajectory = test(b_test, tree, n_samples=100, horizon=10000, verbose=True)
# print("a_star: ", a_star)
## test of meta training
# print(compute_depth(tree))
# depth = 0
# while(True):
#     print()
#     print("depth: ", depth)
#     print("Number of tasks: ", len(tree.bandits))
#     print("Test: ", tree.test)
#     print("Split: ", len(tree.left.bandits), len(tree.right.bandits))
#     fig, axs = plt.subplots(1, len(tree.bandits), figsize=(15, 5))
#     for i, bandit in enumerate(tree.bandits):
#         avg_theta = np.mean(bandit.theta, axis=1)
#         std_theta = np.std(bandit.theta, axis=1)
#         axs[i].bar(np.arange(bandit.arms), avg_theta, yerr=std_theta, capsize=5)
#         axs[i].set_title(f'Bandit {i+1}')
#         axs[i].set_xlabel('Arm')
#         axs[i].set_ylabel('Theta Value')
#         axs[i].set_ylim(0, 1)
#     plt.tight_layout()
#     plt.show()
#     tree = tree.left
#     depth += 1
#     if len(tree.bandits) == 1:
#         break