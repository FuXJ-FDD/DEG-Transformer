"""共享评估指标 (PyTorch)"""
import numpy as np

eps = np.finfo(np.float32).eps.item()


class Evaluator(object):
    def __init__(self, num_class):
        self.num_class = num_class
        self.confusion_matrix = np.zeros((self.num_class,) * 2)

    def Pixel_Accuracy(self):
        Acc = np.diag(self.confusion_matrix).sum() / (self.confusion_matrix.sum() + eps)
        return Acc

    def Pixel_Accuracy_Class(self):
        row_sum = self.confusion_matrix.sum(axis=1)
        row_sum[row_sum == 0] = eps
        Acc_classes = np.diag(self.confusion_matrix) / row_sum
        return Acc_classes, np.nanmean(Acc_classes)

    def F1(self):
        col_sum = self.confusion_matrix.sum(axis=0); col_sum[col_sum == 0] = eps
        row_sum = self.confusion_matrix.sum(axis=1); row_sum[row_sum == 0] = eps
        precision = np.diag(self.confusion_matrix) / col_sum
        recall = np.diag(self.confusion_matrix) / row_sum
        f1 = 2 * precision * recall / (precision + recall + eps)
        return np.nanmean(f1)

    def Kappa(self):
        p_o = self.Pixel_Accuracy()
        pre = np.sum(self.confusion_matrix, axis=0)
        label = np.sum(self.confusion_matrix, axis=1)
        total = self.confusion_matrix.sum()
        p_e = (pre * label).sum() / (total * total) if total > 0 else 0
        denom = 1 - p_e
        return (p_o - p_e) / denom if denom > 0 else 0

    def add_batch(self, gt_image, pre_image):
        mask = (gt_image >= 0) & (gt_image < self.num_class)
        label = self.num_class * gt_image[mask].astype('int') + pre_image[mask]
        count = np.bincount(label, minlength=self.num_class ** 2)
        self.confusion_matrix += count.reshape(self.num_class, self.num_class)

    def reset(self):
        self.confusion_matrix = np.zeros((self.num_class,) * 2)


class SpatialChangeDetectScore(object):
    def __init__(self):
        self.PreChange_LabChange = eps
        self.PreNoChange_LabChange = eps
        self.PreChange_LabNoChange = eps
        self.PreNoChange_LabNoChange = eps

    def addValue(self, label, pre):
        if len(label) != 0 and len(pre) != 0:
            self.PreChange_LabChange += 1
        elif len(label) == 0 and len(pre) == 0:
            self.PreNoChange_LabNoChange += 1
        elif len(label) == 0 and len(pre) != 0:
            self.PreChange_LabNoChange += 1
        elif len(label) != 0 and len(pre) == 0:
            self.PreNoChange_LabChange += 1

    def getScore(self):
        self.spatial_ua_change = self.PreChange_LabChange / (self.PreChange_LabChange + self.PreChange_LabNoChange)
        self.spatial_ua_Nochange = self.PreNoChange_LabNoChange / (self.PreNoChange_LabNoChange + self.PreNoChange_LabChange)
        self.spatial_pa_change = self.PreChange_LabChange / (self.PreChange_LabChange + self.PreNoChange_LabChange)
        self.spatial_pa_Nochange = self.PreNoChange_LabNoChange / (self.PreNoChange_LabNoChange + self.PreChange_LabNoChange)
        self.spatial_pa = (self.spatial_pa_change + self.spatial_pa_Nochange) / 2
        self.spatial_ua = (self.spatial_ua_change + self.spatial_ua_Nochange) / 2
        self.spatial_f1 = 2 * self.spatial_pa * self.spatial_ua / (self.spatial_pa + self.spatial_ua)


class TemporalChangeDetectScore(object):
    def __init__(self, series_length=64, error_rate=1):
        self.PreChange_LabChange = eps
        self.PreNoChange_LabChange = eps
        self.PreChange_LabNoChange = eps
        self.PreNoChange_LabNoChange = eps
        self.series_length = series_length
        self.error_rate = error_rate

    def addValue(self, label, pre):
        pre_list = list(pre)
        for lab in label:
            for p_idx in range(len(pre_list)):
                if abs(pre_list[p_idx] - lab) <= self.error_rate:
                    pre_list[p_idx] = lab
        better_pre = np.unique(pre_list)
        hot_label = np.zeros(self.series_length)
        if len(label) != 0:
            hot_label[np.array(label)] = 1
        hot_pre = np.zeros(self.series_length)
        if len(better_pre) != 0:
            hot_pre[np.array(better_pre)] = 1
        self.PreChange_LabChange += np.where((hot_pre == 1) & (hot_label == 1))[0].shape[0]
        self.PreNoChange_LabChange += np.where((hot_pre != 1) & (hot_label == 1))[0].shape[0]
        self.PreChange_LabNoChange += np.where((hot_pre == 1) & (hot_label != 1))[0].shape[0]
        self.PreNoChange_LabNoChange += np.where((hot_pre != 1) & (hot_label != 1))[0].shape[0]

    def getScore(self):
        self.temporal_ua_change = self.PreChange_LabChange / (self.PreChange_LabChange + self.PreChange_LabNoChange)
        self.temporal_ua_Nochange = self.PreNoChange_LabNoChange / (self.PreNoChange_LabNoChange + self.PreNoChange_LabChange)
        self.temporal_pa_change = self.PreChange_LabChange / (self.PreChange_LabChange + self.PreNoChange_LabChange)
        self.temporal_pa_Nochange = self.PreNoChange_LabNoChange / (self.PreNoChange_LabNoChange + self.PreChange_LabNoChange)
        self.temporal_pa = (self.temporal_pa_change + self.temporal_pa_Nochange) / 2
        self.temporal_ua = (self.temporal_ua_change + self.temporal_ua_Nochange) / 2
        self.temporal_f1 = 2 * self.temporal_pa * self.temporal_ua / (self.temporal_pa + self.temporal_ua)


def FilteringSeries(data, method='NoFilter', window_size=3):
    series = data[None, :]
    if method == 'NoFilter':
        idx = np.where((series[0, 1:] - series[0, :-1]) != 0)[0]
        return data, idx, np.append(series[0, idx], series[0, -1])
    elif method == 'Majority':
        def block_fn(x, center_val):
            unique, counts = np.unique(x.ravel(), return_counts=True)
            if np.isnan(center_val): return np.nan
            elif center_val == 1: return 1.0
            else: return unique[np.argmax(counts)]
        res = np.zeros_like(series)
        for i in range(series.shape[1]):
            mi, ma = max(0, i - 1), min(series.shape[1] - 1, i + 1)
            res[0, i] = block_fn(series[0, mi:ma + 1], series[0, i])
        idx = np.where((res[0, 1:] - res[0, :-1]) != 0)[0]
        return res[0], idx, np.append(res[0, idx], res[0, -1])
