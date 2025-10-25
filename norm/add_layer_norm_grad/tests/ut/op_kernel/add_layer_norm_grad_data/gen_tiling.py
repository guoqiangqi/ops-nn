import numpy as np
import sys


case1_params = [
    40,
    133,
    40,
    1,
    1,
    133,
    85,
    133,
    133,
    1,
    1,
    133,
    1,
    1,
    544,
    32,
    1,
    1,
    133,
    1,
    1,
    544,
    32,
    1,
    3,
    7,
    136,
    544,
    8,
    544,
]

params_info = {
    "case0": case1_params
    # "case1": case1_params,
    # "case2": case0_params,
    # "case3": case1_params,
    # "case4": case0_params,
    # "case5": case1_params,
}


def main():
    params_list = params_info[sys.argv[1]]  # python gen_tiling.py case0  sys.argv[1]="case0"
    base_params = np.array(params_list, dtype=np.int64)
    tiling_file = open("tiling.bin", "wb")
    base_params.tofile(tiling_file)


if __name__ == "__main__":
    main()
