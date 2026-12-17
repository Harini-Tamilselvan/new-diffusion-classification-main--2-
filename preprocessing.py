"""
Preprocessing for the Two-Model UPF Architecture.

Splits the 5G-NIDD dataset's columns into two deliberately separate groups:

INFRASTRUCTURE FEATURES -- describe the network path's state, resource load,
and positioning (not what the traffic itself is doing). These feed Model 1
(clustering):
    sTtl, dTtl       -- how many hops a packet can still survive (position)
    sHops, dHops     -- actual hop counts (network topology position)
    Load, SrcLoad, DstLoad   -- network congestion / infra load
    SrcWin, DstWin   -- TCP buffer/window sizes (OS/stack-level infra state)
    Rate, SrcRate, DstRate   -- throughput capacity indicators

APPLICATION FEATURES -- describe what the communication session itself is
doing (content, behavior, protocol). These feed Model 2 (classification),
ALONGSIDE the cluster label Model 1 produces:
    Dur, RunTime, Mean, Sum, Min, Max       -- session duration stats
    TotPkts, SrcPkts, DstPkts               -- packet counts
    TotBytes, SrcBytes, DstBytes            -- byte volumes
    sMeanPktSz, dMeanPktSz                  -- average packet size
    Loss, SrcLoss, DstLoss, pLoss           -- application-perceived loss
    SrcGap, DstGap                          -- packet gap timing
    Proto, State, Cause, sDSb, dDSb         -- protocol/session behavior (categorical)
    sTos, dTos                              -- traffic priority marking
    TcpRtt, SynAck, AckDat                  -- handshake/session timing

TARGET: upf_label (6 classes -- 4 real UPFs + 2 "not applicable" categories).
"""
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, LabelEncoder

INFRA_NUMERIC_COLS = [
    "sTtl", "dTtl", "sHops", "dHops",
    "Load", "SrcLoad", "DstLoad",
    "SrcWin", "DstWin",
    "Rate", "SrcRate", "DstRate",
]

APP_NUMERIC_COLS = [
    "Dur", "RunTime", "Mean", "Sum", "Min", "Max",
    "TotPkts", "SrcPkts", "DstPkts",
    "TotBytes", "SrcBytes", "DstBytes",
    "sMeanPktSz", "dMeanPktSz",
    "Loss", "SrcLoss", "DstLoss", "pLoss",
    "SrcGap", "DstGap",
    "sTos", "dTos",
    "TcpRtt", "SynAck", "AckDat",
]

APP_CATEGORICAL_COLS = ["Proto", "State", "Cause", "sDSb", "dDSb"]

TARGET_COL = "upf_label"

ALL_USECOLS = list(set(INFRA_NUMERIC_COLS + APP_NUMERIC_COLS + APP_CATEGORICAL_COLS + [TARGET_COL]))


def load_dataframe(path, nrows=None):
    return pd.read_csv(path, usecols=ALL_USECOLS, low_memory=False, nrows=nrows)


class InfraFeaturePreprocessor:
    """Prepares the infrastructure-feature block that Model 1 (clustering) uses."""

    def __init__(self):
        self.scaler = StandardScaler()
        self.cols = INFRA_NUMERIC_COLS
        self._medians = None

    def fit_transform(self, df):
        num = df[self.cols].apply(pd.to_numeric, errors="coerce")
        self._medians = num.median()
        num = num.fillna(self._medians).clip(lower=0)
        num = np.log1p(num)  # these are all skewed, non-negative counts/rates
        return self.scaler.fit_transform(num.values).astype(np.float32)

    def transform(self, df):
        num = df[self.cols].apply(pd.to_numeric, errors="coerce")
        num = num.fillna(self._medians).clip(lower=0)
        num = np.log1p(num)
        return self.scaler.transform(num.values).astype(np.float32)


class AppFeaturePreprocessor:
    """Prepares the application-feature block that Model 2 (classifier) uses,
    BEFORE the cluster label from Model 1 gets appended to it."""

    def __init__(self):
        self.scaler = StandardScaler()
        self.numeric_cols = APP_NUMERIC_COLS
        self.categorical_cols = APP_CATEGORICAL_COLS
        self.cat_categories = {}
        self.label_encoder = LabelEncoder()
        self._medians = None
        self.n_classes = None

    def _onehot(self, df):
        blocks = []
        for c in self.categorical_cols:
            cats = self.cat_categories[c]
            codes = pd.Categorical(df[c].fillna("__MISSING__"), categories=cats).codes
            oh = np.zeros((len(df), len(cats)), dtype=np.float32)
            valid = codes >= 0
            oh[np.arange(len(df))[valid], codes[valid]] = 1.0
            blocks.append(oh)
        return np.concatenate(blocks, axis=1) if blocks else np.zeros((len(df), 0), dtype=np.float32)

    def fit_transform(self, df):
        num = df[self.numeric_cols].apply(pd.to_numeric, errors="coerce")
        self._medians = num.median()
        num = num.fillna(self._medians).clip(lower=0)
        num = np.log1p(num)
        num_arr = self.scaler.fit_transform(num.values).astype(np.float32)

        for c in self.categorical_cols:
            cats = sorted(df[c].fillna("__MISSING__").unique().tolist())
            self.cat_categories[c] = cats
        cat_arr = self._onehot(df)

        X = np.concatenate([num_arr, cat_arr], axis=1).astype(np.float32)
        y = self.label_encoder.fit_transform(df[TARGET_COL].values)
        self.n_classes = len(self.label_encoder.classes_)
        return X, y

    def transform(self, df):
        num = df[self.numeric_cols].apply(pd.to_numeric, errors="coerce")
        num = num.fillna(self._medians).clip(lower=0)
        num = np.log1p(num)
        num_arr = self.scaler.transform(num.values).astype(np.float32)
        cat_arr = self._onehot(df)
        X = np.concatenate([num_arr, cat_arr], axis=1).astype(np.float32)
        y = self.label_encoder.transform(df[TARGET_COL].values)
        return X, y

    @property
    def class_names(self):
        return list(self.label_encoder.classes_)