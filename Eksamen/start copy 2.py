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
        plotsstrech=False,
        islog=False,
    ):

        self.p = p
        self.constant = constant
        self.trend = trend
        self.plotsstrech = plotsstrech

        self.islog = islog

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

        if self.islog == True:
            self.data = np.log(self.data)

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

    # def log_transform(self):
    #     self.data = np.log(self.data)
    #     return self.data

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

    def plot(self):

        plt.close()
        plt.figure(figsize=(14, 7))

        if self.plotsstrech == False:
            plt.plot(self.index, self.data)
            plt.legend(self.names)

        elif self.plotsstrech == True:
            plt.hist(self.index, self.data)
            plt.legend(self.names)

        plt.title("Summary plot")

        plt.show()
        plt.grid()

        plt.text(
            0.75,
            0.25,
            "This is the plot for the summary",
            transform=plt.gca().transAxes,
            horizontalalignment="center",
            verticalalignment="center",
            bbox=dict(facecolor="red", alpha=0.3),
        )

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

        print(self.lag_matrix())

        print(self.plot())

    def lag_matrix(self):

        lags = []

        for i in range(1, self.p + 1):
            lag = self.data[self.p - i : self.T - i, :]

            lags.append(lag)

        return np.hstack(lags)

    def OLS(self):
        if self.constant == True:
            X = self.lag_matrix()
            Y = self.data[self.p :, :]

            X = np.hstack((np.ones((X.shape[0], 1)), X))

            ols = np.linalg.inv(X.T @ X) @ (X.T @ Y)

            # Fitted values
            Y_hat = X @ ols

            # Residuals
            self.residuals = Y - Y_hat

            return ols

        else:
            X = self.lag_matrix()
            Y = self.data

            ols = np.linalg.inv(X @ X.T) @ (X.T @ Y)

            return ols

    def VAR_OLS(self):
        pass

    def residualss(self):
        pass

    def log_likelihood(self):
        pass

    def standard_errors(self):
        pass


test = HW1(
    data="Eksamen/VARSWE.xls",
    index_col=0,
    columns=["GDP", "Real effective exchange rate"],
    islog=True,
)

print(test.lag_matrix().shape)

test.OLS()


gg = np.array(((1, 3, 4, 5, 6), (2, 5, 6, 7, 8))).T

T, K = gg.shape

print(len(gg))

lag = []

p = 2

for i in range(1, 2 + 1):
    lags = gg[p - i : T - i, :]

    lag.append(lags)

print(lag)


## test for plot
# kk = np.array(([1, 3, 4, 5])).reshape(-1, 1)

# plt.close()

# plt.plot(test.data)
# plt.title("Test array")
# plt.xlabel("Time")
# plt.ylabel("Valeu")

# plt.axhline(3, linestyle=("--"), color="red")
# plt.axvline(1, linestyle=("--"), color="red")

# plt.text(0.5, 0.5, 'matplotlib', horizontalalignment='center', verticalalignment='center')

# plt.show()
# plt.grid()

Excel = pd.read_excel("Eksamen/VARSWE.xls")
