import numpy as np
import pandas as pd
import scipy.linalg as la
import scipy.stats as st
import matplotlib.pyplot as plt
import tidyfinance as td


class HW1:

    def __init__(self, data=None, p=1, constant=True,
                 testStock=None):

        self.p = p
        self.constant = constant

        self.testStock = ["^GSPC"] if testStock is None else testStock

        if data is None:
            data = self.data_download()

        self.data = np.asarray(data, dtype=float)

        if self.data.ndim == 1:
            self.data = self.data.reshape(-1, 1)

        self.T, self.K = self.data.shape

    def mean(self):
        return sum(self.data) / self.T

    def varians(self):
        return sum((self.data - self.mean())**2) / (self.T-1)

    def std(self):
        return np.sqrt(self.varians())

    def covariance(self):
        X = self.data - self.mean()
        return (X.T @ X) / (self.T-1)

    def data_download(self, start_date="2014-01-01",
                      end_date="2026-01-01"):

        data = td.download_data(
            domain="Stock Prices",
            symbols=self.testStock,
            start_date=start_date,
            end_date=end_date
        )

        if not isinstance(data, pd.DataFrame):
            data = data.to_pandas()

        data = data.pivot(
            index="date",
            columns="symbol",
            values="adjusted_close"
        )

        data = data.sort_index().dropna()

        data = np.log(data)

        return data

test = HW1()

print(test.data)
print(test.mean())
print(test.varians())
print(test.std())
print(test.covariance())




