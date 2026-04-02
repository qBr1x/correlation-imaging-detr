import pandas as pd
import numpy as np
from tqdm import tqdm

import os
import argparse

import datagenerator as gen


def get_args_parser():
    parser = argparse.ArgumentParser('Set dataset generator', add_help=False)

    # dataset
    parser.add_argument('--n_samples', default=100000, type=int, help="number of samples to generate.")
    parser.add_argument('--n_comp_list', nargs="+", default=[1, 2, 3, 4], type=int, help="list with possible numbers of compartments in a sample.")

    # save path
    parser.add_argument('--save_file_name', default="multi_compartment_dataset.csv", type=str)

    return parser


def main(args):
    # maximum number of compartments in dataset
    comp_list = args.n_comp_list

    # loop generating samples
    dataset = []
    for n_comp in tqdm(comp_list):
        for i in tqdm(range(int(np.ceil(args.n_samples/len(comp_list))))):
            # generator initialization
            generator = gen.DataGenerator(args)

            # generate signal and ground truth with n_comp compartments
            signal, t1, t2, f = generator.generate_voxel(n_comp)

            # building vector with voxel signal and ground truth for each compartment
            sample = list(signal)

            for c in range(n_comp):

                # T1 and T2 from all compartments in one voxel
                sample.append(t1[c])
                sample.append(t2[c])

                # weights from all compartments in one voxel
                sample.append(f[c])

            # save sample including mri signal (S), T1, T2, and signal fractions (f) for all compartments, and number of compartments (n_comp)
            sample.extend([np.nan] * 3 * (np.max(comp_list) - n_comp))
            sample.append(n_comp)

            dataset.append(sample)

    # signal values defined in columns named 'mri_sigX' with X between 0 and (signal size - 1)
    signal_label = ["mri_sig" + str(s) for s in range(len(signal))]

    # compartment metric columns
    base_labels = ["T1", "T2", "weight"]

    # metric columns named for example 'T1_comp1' describing every metric all compartments per sample
    comp_label = [f"{label}_comp{i}" for i in range(1, np.max(comp_list) + 1) for label in base_labels]

    # last column describes number of compartments per sample
    comp_label.append("n_comp")

    # save dataset in csv file
    column_label = signal_label + comp_label

    df = pd.DataFrame(dataset, columns=column_label)
    df.to_csv(os.path.normpath(os.path.join(os.path.dirname(__file__), '../data', args.save_file_name)), index_label='idx')


# code initialization
if __name__ == '__main__':
    argparser = argparse.ArgumentParser('DETR training and evaluation script', parents=[get_args_parser()])
    args = argparser.parse_args()

    # run data generation
    main(args)
