import os
os.environ.setdefault("DCDM_DATA_ROOT", r"E:\run\deep")

import time
import copy
import numpy as np
import torch
from torch.utils.data import DataLoader
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import confusion_matrix

import resnet_EL_87 as resnet_module


DATA_ROOT = os.environ["DCDM_DATA_ROOT"]
WEIGHT_PATH = os.path.join(
    DATA_ROOT,
    "EL_model_save",
    "resnet_EL_87_seed42_final_best.pth",
)
FOLD_INDEX = 1  # 1-based index of the fold to evaluate


def _compute_norm_stats(label_num_subset):
    data_read_1 = np.zeros([1, 18, 601])
    data_read_2 = np.zeros([1, 18, 601])
    data_read_3 = np.zeros([1, 18, 601])

    for label_num1 in label_num_subset:
        data_read1 = np.loadtxt(
            os.path.join(DATA_ROOT, "dataset_timeseries3", f"ImageData{label_num1}.txt"),
            delimiter=",",
        )
        data_read = data_read1.reshape([1, 54, 601])
        data_read_1 = np.vstack([data_read_1, data_read[:, 0:18, :]])
        data_read_2 = np.vstack([data_read_2, data_read[:, 18:36, :]])
        data_read_3 = np.vstack([data_read_3, data_read[:, 36:54, :]])

    data_read_1 = data_read_1[1:, :, :]
    data_read_2 = data_read_2[1:, :, :]
    data_read_3 = data_read_3[1:, :, :]

    eps = 1e-6
    stats = {
        "mean1": np.mean(data_read_1, axis=(0, 2), keepdims=True),
        "std1": np.std(data_read_1, axis=(0, 2), keepdims=True) + eps,
        "mean2": np.mean(data_read_2, axis=(0, 2), keepdims=True),
        "std2": np.std(data_read_2, axis=(0, 2), keepdims=True) + eps,
        "mean3": np.mean(data_read_3, axis=(0, 2), keepdims=True),
        "std3": np.std(data_read_3, axis=(0, 2), keepdims=True) + eps,
    }
    return stats


def _set_global_norm_stats(stats):
    resnet_module.data_read_1_mean = stats["mean1"]
    resnet_module.data_read_1_std = stats["std1"]
    resnet_module.data_read_2_mean = stats["mean2"]
    resnet_module.data_read_2_std = stats["std2"]
    resnet_module.data_read_3_mean = stats["mean3"]
    resnet_module.data_read_3_std = stats["std3"]


def measure_cpu_ait():
    device = torch.device("cpu")

    Label_all, group, id_num, label_num = resnet_module.get_y_label()
    skf = StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=42)

    target_fold = FOLD_INDEX
    current_fold = 0

    for train_index, test_index in skf.split(Label_all, Label_all, group):
        current_fold += 1
        if current_fold != target_fold:
            continue

        y_train = Label_all[train_index]
        y_test = Label_all[test_index]
        label_num_train = label_num[train_index]
        label_num_test = label_num[test_index]

        stats = _compute_norm_stats(label_num_train)
        _set_global_norm_stats(stats)

        test_dataset = resnet_module.subDataset_test(y_test, label_num_test)
        test_loader = DataLoader(
            test_dataset,
            batch_size=len(y_test),
            shuffle=False,
            num_workers=0,
            drop_last=False,
        )

        model = resnet_module.ResNet()
        state_dict = torch.load(WEIGHT_PATH, map_location=device)
        model.load_state_dict(state_dict)
        model = model.to(device)
        model.eval()

        total_time = 0.0
        total_samples = 0
        confusion = np.zeros((2, 2), dtype=np.int64)

        with torch.no_grad():
            for inputs, labels in test_loader:
                inputs = inputs.to(device)
                labels = labels.to(device)
                batch_start = time.time()
                outputs, outputs_softmax = model(inputs)
                batch_end = time.time()

                total_time += batch_end - batch_start
                total_samples += len(inputs)

                _, predicted = torch.max(outputs_softmax, 1)
                confusion += confusion_matrix(
                    labels.cpu().numpy(),
                    predicted.cpu().numpy(),
                    labels=[0, 1],
                )

        ait_seconds = total_time / max(total_samples, 1)
        print(f"[AIT] ResNet CPU inference time: {ait_seconds:.6f} s/sample")
        print(f"Evaluated samples: {total_samples}, fold: {target_fold}")
        print("Confusion matrix:")
        print(confusion)
        print(f"Accuracy: {resnet_module.cal_acc(confusion):.4f}")
        break
    else:
        raise ValueError(f"Requested fold {target_fold} not found.")


if __name__ == "__main__":
    measure_cpu_ait()
