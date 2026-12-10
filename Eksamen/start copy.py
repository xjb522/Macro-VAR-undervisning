import numpy as np
import pandas as pd
import scipy.linalg as la
import scipy.stats as st
import matplotlib.pyplot as plt
import tidyfinance as td
import yfinance as yf


class HW1:

    def __init__(self, data=None, p=1, constant=True,
                 testStock=None):

        self.p = p
        self.constant = constant

        self.testStock = ["^GSPC"] if testStock is None else testStock

        if data is None:
            data = self.data_download()

        # Behold variabelnavne
        if isinstance(data, pd.DataFrame):
            self.names = list(data.columns)
        else:
            self.names = None

        self.data = np.asarray(data, dtype=float)

        if self.data.ndim == 1:
            self.data = self.data.reshape(-1, 1)

        self.T, self.K = self.data.shape

        if self.names is None:
            self.names = [f"X{i+1}" for i in range(self.K)]

    def mean(self):
        return sum(self.data) / self.T

    def varians(self):
        return sum((self.data - self.mean())**2) / (self.T-1)

    def std(self):
        return np.sqrt(self.varians())

    def covariance(self):
        X = self.data - self.mean()
        return (X.T @ X) / (self.T-1)
    
    def symbol_to_name(self, symbol):

        try:
            info = yf.Ticker(symbol).info

            return (
                info.get("longName")
                or info.get("shortName")
                or symbol
            )

        except Exception:
            return symbol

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

        data = data.rename(columns=self.symbol_to_name)

        data = data.sort_index().dropna()

        data = np.log(data)

        return data

    def summary(self):
        """
        Here, all of the output will be avaliable. 
        
        
        
        """
        print("=" * 60)
        print("This is a Zwisler statistic")
        print("=" * 60)



        print("=" * 60)
        print("DESCRIPTIVE STATISTICS")
        print("=" * 60)

        print(f"Observations (T): {self.T}")
        print(f"Variables    (K): {self.K}")
        print(f"Lag length   (p): {self.p}")
        print(f"Constant        : {self.constant}")

        statistics = pd.DataFrame({
            "Mean": self.mean(),
            "Variance": self.varians(),
            "Std. Dev.": self.std()
        }, index=self.names)

        print("\nDescriptive statistics:")
        print(statistics.round(6))

        covariance_matrix = pd.DataFrame(
            self.covariance(),
            index=self.names,
            columns=self.names
        )

        print("\nCovariance matrix:")
        print(covariance_matrix.round(6))

        print("=" * 60)

test = HW1(testStock=["AAPL", "MSFT", "NVDA"])

test1 = HW1([1,3,4,5,6,7])






