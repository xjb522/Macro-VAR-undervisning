import numpy as np
import pandas as pd
import scipy.linalg as la
import scipy.stats as st
import matplotlib.pyplot as plt
import tidyfinance as td
import yfinance as yf


class HW1:
    """
    This is my exam preperation for data description. It will be followed by OLS and VAR-estimation, modelselektion, diagnostick test, VAR-model's dynamic relations and kointegrationa and vecm.

    """

    def __init__(
        self,
        data=None,
        p=1,
        constant=True,
        trend=False,
        exog=None,
        testStock=None,
        columns=None,
        index_col=None,
    ):

        self.p = p
        self.constant = constant
        self.trend = trend

        self.testStock = ["^GSPC"] if testStock is None else testStock

        # 1. Indlæs data
        if data is None:
            data = self.data_download()

        elif isinstance(data, str):
            if data.lower().endswith((".xlsx", ".xls")):
                data = pd.read_excel(data, index_col=index_col)

            elif data.lower().endswith(".csv"):
                data = pd.read_csv(data, index_col=index_col)

            else:
                raise ValueError("Unsupported file format")

        # 2. Behold variabelnavne og index
        if isinstance(data, pd.DataFrame):
            if columns is not None:
                data = data[columns]

            self.names = list(data.columns)
            self.index = data.index

        else:
            self.names = None
            self.index = None

        # 3. Konverter til NumPy
        self.data = np.asarray(data, dtype=float)

        if self.data.ndim == 1:
            self.data = self.data.reshape(-1, 1)

        self.T, self.K = self.data.shape

        # 4. Generer variabelnavne, hvis de ikke findes
        if self.names is None:
            self.names = [f"X{i + 1}" for i in range(self.K)]

        # 5. Eksogene variable
        self.exog = None

        if exog is not None:
            self.exog = np.asarray(exog, dtype=float)

            if self.exog.ndim == 1:
                self.exog = self.exog.reshape(-1, 1)

            if self.exog.shape[0] != self.T:
                raise ValueError("Exogenous variables must have T observations")

        # 6. Kontroller data
        if not np.isfinite(self.data).all():
            raise ValueError("Data contains NaN or infinite values")

    def mean(self):
        return sum(self.data) / self.T

    def varians(self):
        return sum((self.data - self.mean()) ** 2) / (self.T - 1)

    def std(self):
        return np.sqrt(self.varians())

    def covariance(self):
        X = self.data - self.mean()
        return (X.T @ X) / (self.T - 1)

    def symbol_to_name(self, symbol):

        try:
            info = yf.Ticker(symbol).info

            return info.get("longName") or info.get("shortName") or symbol

        except Exception:
            return symbol

    def data_download(self, start_date="2014-01-01", end_date="2026-01-01"):

        data = td.download_data(
            domain="Stock Prices",
            symbols=self.testStock,
            start_date=start_date,
            end_date=end_date,
        )

        if not isinstance(data, pd.DataFrame):
            data = data.to_pandas()

        data = data.pivot(index="date", columns="symbol", values="adjusted_close")

        data = data.rename(columns=self.symbol_to_name)

        data = data.sort_index().dropna()

        data = np.log(data)

        return data

    def plot(self, plotsstrech=False):

        plt.close()
        plt.figure(figsize=(14, 7))

        if plotsstrech == False:
            plt.plot(self.data)
            plt.legend(self.names)

        elif plotsstrech == True:
            plt.hist(self.data)
            plt.legend(self.names)

        plt.show()
        plt.grid()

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

        statistics = pd.DataFrame(
            {"Mean": self.mean(), "Variance": self.varians(), "Std. Dev.": self.std()},
            index=self.names,
        )

        print("\nDescriptive statistics:")
        print(statistics.round(6))

        covariance_matrix = pd.DataFrame(
            self.covariance(), index=self.names, columns=self.names
        )

        print("\nCovariance matrix:")
        print(covariance_matrix.round(6))

        print("=" * 60)

        print(self.plot())


test = HW1(testStock=["AAPL", "MSFT", "NVDA"])

test1 = HW1([1, 3, 4, 5, 6, 7])

test2 = HW1(
    data="Eksamen/VARSWE.xls",
    index_col=0,
    columns=["GDP", "Real effective exchange rate"],
)


kk = np.array(([1, 3, 4, 5])).reshape(-1, 1)

plt.close()

plt.plot(kk)
plt.title("Test array")
plt.xlabel("Time")
plt.ylabel("Valeu")

plt.axhline(3, linestyle=("--"), color="red")
plt.axvline(1, linestyle=("--"), color="red")

plt.show()
plt.grid()
