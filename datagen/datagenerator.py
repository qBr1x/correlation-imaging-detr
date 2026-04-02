import numpy as np
import scipy.io as sio

import os
import itertools


def get_relaxation_rate(min_rate, max_rate, seed=None):
    # random number, uniformly distributed within range
    rng = np.random.default_rng(seed)
    t = rng.random() * (max_rate - min_rate) + min_rate
    t /= max_rate
    return t


def get_weights(n_comps, min_weight=0.05, seed=None):
    # random set of n_comps weights that
    #  a) have a minimum value of min_weight
    #  b) sum up to 1
    rng = np.random.default_rng(seed)
    weights_raw = rng.dirichlet(np.ones(n_comps))
    weights = weights_raw * (1.0 - n_comps*min_weight) + min_weight
    return weights


def get_multi_comp_signal(comp_signals):
    comp_count = np.size(comp_signals, axis=0)

    # random weighting for every compartment signal
    weights = get_weights(comp_count)

    weighted_signals = []
    for t_idx in range(comp_count):
        # weighted signal for every single compartment
        weighted_comp = np.multiply(weights[t_idx], comp_signals[t_idx])
        weighted_signals.append(weighted_comp)

    # summed up weighted compartment signals build a voxel signal
    voxel_signals = np.sum(weighted_signals, axis=0).reshape(-1)

    return voxel_signals, weighted_signals, weights


def get_all_combinations(v1, v2):
    # all combinations of two vectors as array of shape (nv1*nv2, 2).
    # first column: entries of v1, second column: corresponding v2-entries
    return np.array(list(itertools.product(*[v1, v2])))


def compute_signal(t1, t2, ti, te, tr):
    # simulating signals from a given list of TI/TE
    # t1-decay (ti-t1 and tr-t1)
    k1 = 1.0 - 2.0 * np.exp(-np.outer(ti, np.power(t1, -1.0))) + np.exp(-np.outer(tr, np.power(t1, -1.0)))
    # t2-decay (te-t2)
    k2 = np.exp(-np.outer(te, np.power(t2, -1.0)))
    # kernel / dictionary considering all combinations of t1, t2, ti and te. array of shape (nTI*nTE, nT1*nT2)
    signal = np.multiply(k1, k2).tolist()

    return signal


class DataGenerator:
    def __init__(self, args):
        super().__init__()

        # load scan protocol
        ti_te_dict_file = os.path.join(os.path.dirname(__file__), "ti_te_dict.mat")
        self.ti_te_dict = sio.loadmat(ti_te_dict_file)

        # lambda 1 parameters in gm distribution 
        self.limits_t1 = [50.0, 3500.0]
        self.limits_t2 = [5.0, 400.0]

    def generate_voxel(self, n_comp: int):

        # generate voxel signal and compartment metrics
        signal_list = []
        t1_list = []
        t2_list = []

        # for each compartment in one voxel
        for c in range(n_comp):
            # generate three random eigenvalues from define distribution
            t1 = get_relaxation_rate(self.limits_t1[0], self.limits_t1[1])
            t2 = get_relaxation_rate(self.limits_t2[0], self.limits_t2[1])

            # signal simulation
            comp_signals = []

            # scan parameters from protocol
            ti = np.unique(self.ti_te_dict['ti'].reshape(-1, 1))
            te = np.unique(self.ti_te_dict['te'].reshape(-1, 1))
            tr = np.unique(self.ti_te_dict['tr'].reshape(-1, 1))
            ti_te_combinations = get_all_combinations(ti, te)

            # ti for every ti-te-combination
            ti = ti_te_combinations[:, 0]
            # te for every ti-te-combination
            te = ti_te_combinations[:, 1]

            comp_signal = compute_signal(t1, t2, ti, te, tr)
            comp_signals.append(comp_signal)
            comp_signals = comp_signals[0]

            # save compartment signals
            signal_list.append(comp_signals)

            # store t1 and t2 values
            t1_list.append(t1)
            t2_list.append(t2)

        # sum of random weighted compartment signals build the complete voxel signal
        signals, _, weight_list = get_multi_comp_signal(signal_list)

        # add gaussian noise to voxel signal
        # noise = np.random.normal(0, self.noise_level, signals.shape)
        # signals += noise

        # return voxel signal and metrics of each compartment
        return signals, t1_list, t2_list, weight_list
