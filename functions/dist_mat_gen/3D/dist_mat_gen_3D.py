import os
import sys

# use the shared library in functions/ (two levels up from this script's folder)
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
import centralFunctions as cf
from numpy.random import Generator, PCG64
import h5py
import numpy as np


def main():
    sigAliasList = ["sig_A", "sig_h0", "sig_hch", "sig_LQ"]
    sigFilenameList = [
        "Ato4l_lepFilter_13TeV_filtered.h5",
        "hToTauTau_13TeV_PU20_filtered.h5",
        "hChToTauNu_13TeV_PU20_filtered.h5",
        "leptoquark_LOWMASS_lepFilter_13TeV_filtered.h5",
    ]

    # -- Set base directory and data directory path --#
    # repo root: three levels up from functions/dist_mat_gen/3D/
    basePath = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")) + "/"
    dataPath = "data/ADC2021/"

    bkgPath = basePath + dataPath + "background_for_training.h5"
    sigPathList = []
    for x in sigFilenameList:
        sigPathList.append(basePath + dataPath + x)

    # Create a dictionary to store the data
    dataDict = {}
    dataDict["bkg"] = h5py.File(bkgPath, "r")

    for i in range(len(sigAliasList)):
        alias = sigAliasList[i]
        sigPath = sigPathList[i]
        dataDict[alias] = h5py.File(sigPath, "r")

    # store data in dictionary as numpy arrays of float32
    bkg_data = dataDict["bkg"]["Particles"][:, :, 0:3].astype(np.float32)
    sig_data = {}

    for alias in sigAliasList:
        sig_data[alias] = dataDict[alias]["Particles"][:, :, 0:3].astype(np.float32)

    # set basic parameters
    nEvents = 20000
    random_state = Generator(PCG64(1))
    np.random.seed(100)

    OTSCHEME = {}
    OTSCHEME["normPT"] = False
    OTSCHEME["balanced"] = True
    OTSCHEME["noZeroPad"] = False
    OTSCHEME["individualOT"] = False
    OTSCHEME["2DpTDiff"] = False

    COSTSCHEME = "3D"

    computation_scheme = "3D"
    # save into this ground space's folder in data/dist_mat/, where the OT+ML scripts read the matrices
    dist_mat_path = basePath + "data/dist_mat/" + computation_scheme + "/"
    os.makedirs(dist_mat_path, exist_ok=True)

    events = {}

    events["bkg"] = cf.randomDataSample(bkg_data, nEvents, random_state)

    neighbor_list = list(range(3, int(nEvents**0.5), 2))
    avg_aucs = []
    std_aucs = []
    avg_ks = []
    std_ks = []

    # Loop over the signals and sample the data
    for alias in sigAliasList:
        events[alias] = cf.randomDataSample(sig_data[alias], nEvents, random_state)

    del sig_data, bkg_data

    print(events["bkg"].shape)

    train_events = {}
    train_events["bkg"] = events["bkg"][:10000]
    train_events["sig_A"] = events["sig_A"][:10000]
    train_events["sig_h0"] = events["sig_h0"][:10000]
    train_events["sig_hch"] = events["sig_hch"][:10000]
    train_events["sig_LQ"] = events["sig_LQ"][:10000]

    test_events = {}
    test_events["bkg"] = events["bkg"][10000:]
    test_events["sig_A"] = events["sig_A"][10000:]
    test_events["sig_h0"] = events["sig_h0"][10000:]
    test_events["sig_hch"] = events["sig_hch"][10000:]
    test_events["sig_LQ"] = events["sig_LQ"][10000:]

    print(train_events["bkg"].shape)
    print(train_events["sig_A"].shape)
    print(train_events["sig_h0"].shape)
    print(train_events["sig_hch"].shape)
    print(train_events["sig_LQ"].shape)

    print(test_events["bkg"].shape)
    print(test_events["sig_A"].shape)
    print(test_events["sig_h0"].shape)
    print(test_events["sig_hch"].shape)
    print(test_events["sig_LQ"].shape)

    aug_bkg_path = basePath + "data/AnomalyAugmentedBackground/anomalyAugmented_background_for_training.h5"
    aug_bkg_data = h5py.File(aug_bkg_path, "r")["augBkg"][:, :, 0:3].astype(np.float32)

    train_events["aug_bkg"] = cf.randomDataSample(
        aug_bkg_data, nEvents // 2, random_state
    )

    del aug_bkg_data

    print(train_events["aug_bkg"].shape)

    # event_type = ["bkg", "sig_A", "sig_h0", "sig_hch", "sig_LQ"]

    # for i in range(len(event_type)):
    #     for j in range(len(event_type)):
    #         if i != 0 and j != 0 and i != j:
    #             continue
    #         if i == j:
    #             dist_mat = cf.parallel_calcOTDistance_square(
    #                 xEvents=train_events[event_type[i]],
    #                 yEvents=train_events[event_type[j]],
    #                 OTSCHEME=OTSCHEME,
    #                 COSTSCHEME=COSTSCHEME,
    #                 events_per_thread=20,

    #             )
    #             # dist_mat = cf.calcOTDistance(xEvents=train_events[event_type[i]], yEvents=train_events[event_type[j]], OTSCHEME=OTSCHEME, COSTSCHEME=COSTSCHEME, Matrix=True)
    #         else:
    #             dist_mat = cf.parallel_calcOTDistance_non_square(
    #                 xEvents=train_events[event_type[i]],
    #                 yEvents=train_events[event_type[j]],
    #                 OTSCHEME=OTSCHEME,
    #                 COSTSCHEME=COSTSCHEME,
    #                 events_per_thread=20,

    #             )
    #         np.save(
    #             f"{event_type[i]}_{event_type[j]}_{computation_scheme}_train.npy",
    #             dist_mat.astype(np.float32),
    #         )
    #         print(f"{event_type[i]}_{event_type[j]}_{computation_scheme}_train.npy saved")

    event_type = ["bkg", "sig_A", "sig_h0", "sig_hch", "sig_LQ"]

    for i in range(len(event_type)):
        for j in range(len(event_type)):
            if i != 0 and j != 0 and i != j:
                continue
            dist_mat = cf.parallel_calcOTDistance_non_square(
                xEvents=train_events[event_type[i]],
                yEvents=test_events[event_type[j]],
                OTSCHEME=OTSCHEME,
                COSTSCHEME=COSTSCHEME,
                events_per_thread=20,
            )
            np.save(
                dist_mat_path + f"{event_type[i]}_{event_type[j]}_{computation_scheme}_test.npy",
                dist_mat.astype(np.float32),
            )
            print(
                f"{event_type[i]}_{event_type[j]}_{computation_scheme}_test.npy saved"
            )

    event_type = ["bkg", "aug_bkg"]

    for i in range(len(event_type)):
        for j in range(len(event_type)):
            if i == 0 and j == 0:
                continue
            if i == j:
                dist_mat = cf.parallel_calcOTDistance_square(
                    xEvents=train_events[event_type[i]],
                    yEvents=train_events[event_type[j]],
                    OTSCHEME=OTSCHEME,
                    COSTSCHEME=COSTSCHEME,
                    events_per_thread=20,
                )
                # dist_mat = cf.calcOTDistance(xEvents=train_events[event_type[i]], yEvents=train_events[event_type[j]], OTSCHEME=OTSCHEME, COSTSCHEME=COSTSCHEME, Matrix=True)
            else:
                dist_mat = cf.parallel_calcOTDistance_non_square(
                    xEvents=train_events[event_type[i]],
                    yEvents=train_events[event_type[j]],
                    OTSCHEME=OTSCHEME,
                    COSTSCHEME=COSTSCHEME,
                    events_per_thread=20,
                )

            np.save(
                dist_mat_path + f"{event_type[i]}_{event_type[j]}_{computation_scheme}_train.npy",
                dist_mat.astype(np.float32),
            )
            print(
                f"{event_type[i]}_{event_type[j]}_{computation_scheme}_train.npy saved"
            )

    event_type_1 = ["aug_bkg"]
    event_type_2 = ["bkg", "sig_A", "sig_h0", "sig_hch", "sig_LQ"]

    for i in range(len(event_type_1)):
        for j in range(len(event_type_2)):
            dist_mat = cf.parallel_calcOTDistance_non_square(
                xEvents=train_events[event_type_1[i]],
                yEvents=test_events[event_type_2[j]],
                OTSCHEME=OTSCHEME,
                COSTSCHEME=COSTSCHEME,
                events_per_thread=20,
            )
            np.save(
                dist_mat_path + f"{event_type_1[i]}_{event_type_2[j]}_{computation_scheme}_test.npy",
                dist_mat.astype(np.float32),
            )
            print(
                f"{event_type_1[i]}_{event_type_2[j]}_{computation_scheme}_test.npy saved"
            )


if __name__ == "__main__":
    main()
