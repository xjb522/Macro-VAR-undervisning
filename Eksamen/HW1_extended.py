"""Educational reduced-form VAR and Johansen toolkit (NumPy/SciPy).
Rows are observations, columns are variables. p is the VAR order in levels.
No automatic treatment of missing data, structural breaks or unit roots.
"""
import numpy as np
import pandas as pd
import scipy.linalg as la
import scipy.stats as st


class HW1:
    def __init__(self, data=None, p=1, constant=True, testStock=None,
                 exog=None, start_date="2014-01-01", end_date="2026-01-01"):
        """Use a T x K data matrix or download log adjusted stock prices.

        User-supplied data are not transformed. exog is aligned by row and
        enters unrestricted, contemporaneously. p is the VAR order in levels.
        """
        self.p = self._integer(p, 0, 'p')
        self.constant = bool(constant)
        self.testStock = (["^GSPC"] if testStock is None else
                          [testStock] if isinstance(testStock, str) else list(testStock))
        if data is None:
            data = self.data_download(start_date, end_date)
        self.index = data.index.copy() if isinstance(data, (pd.Series, pd.DataFrame)) else None
        if isinstance(data, pd.DataFrame):
            self.names = list(data.columns)
        elif isinstance(data, pd.Series) and data.name is not None:
            self.names = [data.name]
        else:
            self.names = None
        self.data = np.asarray(data, dtype=float)
        if self.data.ndim == 1:
            self.data = self.data.reshape(-1, 1)
        if self.data.ndim != 2 or not np.isfinite(self.data).all():
            raise ValueError('data must be a finite T x K array')
        self.T, self.K = self.data.shape
        if self.K < 1 or self.T < 2:
            raise ValueError('Need at least two observations and one variable')
        if self.names is None:
            self.names = [f"X{i+1}" for i in range(self.K)]
        if not pd.Index(self.names).is_unique:
            raise ValueError('Variable names must be unique')
        if (self.index is not None and isinstance(exog, (pd.Series, pd.DataFrame))
                and not self.index.equals(exog.index)):
            raise ValueError('exog index must match data index')
        self.exog = None if exog is None else np.asarray(exog, dtype=float)
        if self.exog is not None:
            if self.exog.ndim == 1:
                self.exog = self.exog[:, None]
            if (self.exog.ndim != 2 or len(self.exog) != self.T
                    or not np.isfinite(self.exog).all()):
                raise ValueError('exog must be finite and aligned with data')

    def symbol_to_name(self, symbol):
        """Use a company name when available, otherwise keep the ticker."""
        try:
            import yfinance as yf
            info = yf.Ticker(symbol).info
            return info.get('longName') or info.get('shortName') or symbol
        except Exception:
            return symbol

    def data_download(self, start_date="2014-01-01", end_date="2026-01-01"):
        """Download log adjusted prices; keep only common observation dates."""
        try:
            import tidyfinance as td
        except ImportError as e:
            raise ImportError('Install tidyfinance to download stock data') from e
        symbols = list(dict.fromkeys(self.testStock))
        if not symbols:
            raise ValueError('Provide at least one ticker')
        raw = td.download_data(domain='Stock Prices', symbols=symbols,
                               start_date=start_date, end_date=end_date)
        if not isinstance(raw, pd.DataFrame):
            raw = raw.to_pandas()
        prices = raw.pivot(index='date', columns='symbol', values='adjusted_close')
        missing = [symbol for symbol in symbols if symbol not in prices.columns]
        if missing:
            raise ValueError(f'No data for tickers: {missing}')
        prices = prices.reindex(columns=symbols).sort_index().dropna()
        if len(prices) < 2 or not np.isfinite(prices.to_numpy()).all() or (prices <= 0).any().any():
            raise ValueError('Need at least two common dates with finite, positive prices')
        names = [self.symbol_to_name(symbol) for symbol in symbols]
        if not pd.Index(names).is_unique:
            names = [f'{name} ({symbol})' for name, symbol in zip(names, symbols)]
        prices.columns = names
        self.tickers = dict(zip(names, symbols))
        return np.log(prices)

    @staticmethod
    def _integer(x, minimum, name):
        if not isinstance(x, (int, np.integer)) or x < minimum:
            raise ValueError(f'{name} must be an integer >= {minimum}')
        return int(x)

    @staticmethod
    def _ols(X, Y):
        if X.shape[1] == 0:
            return np.zeros((0, Y.shape[1])), Y.copy()
        B, _, rank, _ = np.linalg.lstsq(X, Y, rcond=None)
        if rank != X.shape[1]:
            raise ValueError('Regressor matrix is rank deficient')
        return B, Y - X @ B

    @staticmethod
    def _logdet(S):
        # Covariance matrices must be positive definite.
        try:
            L = la.cholesky(S, lower=True)
        except la.LinAlgError as e:
            raise ValueError('Covariance matrix is not positive definite') from e
        return float(2 * np.log(np.diag(L)).sum())

    def mean(self):
        return sum(self.data) / self.T

    def varians(self):
        return sum((self.data - self.mean())**2) / (self.T - 1)

    def std(self):
        return np.sqrt(self.varians())

    def covariance(self):
        X = self.data - self.mean()
        return X.T @ X / (self.T - 1)

    def correlation(self):
        s = self.std()
        if np.any(s == 0):
            raise ValueError('Correlation undefined for constant series')
        return self.covariance() / np.outer(s, s)

    def lag_matrix(self, p=None, start=None):
        p = self.p if p is None else self._integer(p, 0, 'p')
        start = p if start is None else self._integer(start, p, 'start')
        if start >= self.T:
            raise ValueError('Not enough observations')
        Y = self.data[start:]
        parts = []
        if self.constant:
            parts.append(np.ones((len(Y), 1)))
        if self.exog is not None:
            parts.append(self.exog[start:])
        parts.extend(self.data[start-j:self.T-j] for j in range(1, p+1))
        X = np.hstack(parts) if parts else np.empty((len(Y), 0))
        return Y, X

    def _estimate(self, p, start=None):
        Y, X = self.lag_matrix(p, start)
        n, q = X.shape
        if n - q < self.K:
            raise ValueError('Too few residual degrees of freedom')
        B, U = self._ols(X, Y)
        return Y, X, B, U, U.T @ U / n

    def fit(self, p=None):
        p = self.p if p is None else self._integer(p, 0, 'p')
        Y, X, B, U, S = self._estimate(p)
        self.p = p
        self.Y, self.X, self.B, self.U, self.Sigma = Y, X, B, U, S
        self.nobs, self.nreg = X.shape
        self.Sigma_unbiased = U.T @ U / (self.nobs - self.nreg)
        self.offset = int(self.constant) + (0 if self.exog is None else self.exog.shape[1])
        self.A = np.array([B[self.offset+j*self.K:self.offset+(j+1)*self.K].T
                           for j in range(p)]).reshape(p, self.K, self.K)
        self.intercept = B[0] if self.constant else np.zeros(self.K)
        self.residual_index = self.index[p:] if self.index is not None else None
        return self

    def _require_fit(self):
        if not hasattr(self, 'U'):
            raise RuntimeError('Call fit() first')

    def lag_selection(self, maxlags=12, minlags=1):
        """All orders are estimated on the same effective sample."""
        maxlags = self._integer(maxlags, 0, 'maxlags')
        minlags = self._integer(minlags, 0, 'minlags')
        if minlags > maxlags:
            raise ValueError('minlags > maxlags')
        rows = []
        for p in range(minlags, maxlags+1):
            Y, X, _, _, S = self._estimate(p, start=maxlags)
            n = len(Y)
            k = self.K * X.shape[1]
            d = self._logdet(S)
            rows.append(dict(p=p, AIC=d+2*k/n, BIC=d+np.log(n)*k/n,
                             HQIC=d+2*np.log(np.log(n))*k/n, nobs=n))
        selected = {c: min(rows, key=lambda row: row[c])['p']
                    for c in ('AIC', 'BIC', 'HQIC')}
        return {'table': rows, 'selected': selected}

    def top_down(self, maxlags=12, minlags=1, significance=0.05):
        """Sequential LR test on a common sample; H0: A_p = 0."""
        maxlags = self._integer(maxlags, 0, 'maxlags')
        minlags = self._integer(minlags, 0, 'minlags')
        if minlags > maxlags or not 0 < significance < 1:
            raise ValueError('Invalid lag range or significance')
        rows = []
        selected = minlags
        for p in range(maxlags, minlags, -1):
            Y, _, _, _, S_u = self._estimate(p, maxlags)
            *_, S_r = self._estimate(p-1, maxlags)
            LR = max(0., len(Y)*(self._logdet(S_r)-self._logdet(S_u)))
            df = self.K**2
            pv = float(st.chi2.sf(LR, df))
            rows.append(dict(p=p, statistic=LR, df=df, pvalue=pv))
            if pv < significance:
                selected = p
                break
        return dict(selected=selected, table=rows)

    def _serial_aux(self, h):
        self._require_fit()
        h = self._integer(h, 1, 'h')
        n, K = self.U.shape
        if h >= n:
            raise ValueError('Too many diagnostic lags')
        # BG convention: presample residuals set to zero, retain all n rows.
        lagged = np.zeros((n, K*h))
        for j in range(1, h+1):
            lagged[j:, (j-1)*K:j*K] = self.U[:-j]
        X = np.hstack((self.X, lagged))
        if n-X.shape[1] < K:
            raise ValueError('Too few residual degrees of freedom for serial test')
        _, e = self._ols(X, self.U)
        return self.Sigma, e.T @ e/n, n, X.shape[1]

    def breusch_godfrey(self, h=4):
        S_r, S_u, n, _ = self._serial_aux(h)
        K = self.K
        LM = max(0., n*(K-np.trace(la.solve(S_r, S_u, assume_a='pos'))))
        df = h*K*K
        return dict(statistic=float(LM), df=df, pvalue=float(st.chi2.sf(LM, df)))

    def edgerton_shukur(self, h=4):
        S_r, S_u, n, q_u = self._serial_aux(h)
        K, m = self.K, self.K*h
        # Rao's F transformation of Wilks' lambda (ES correction).
        a = (np.sqrt((K*K*m*m-4)/(K*K+m*m-5))
             if min(K, m) > 1 else 1.)
        N = n-q_u-(K-m+1)/2
        df1 = K*m
        df2_raw = N*a-(K*m/2-1)
        df2 = int(np.floor(df2_raw))
        if df2 <= 0:
            raise ValueError('Nonpositive F denominator degrees of freedom')
        log_lambda = min(0., self._logdet(S_u)-self._logdet(S_r))
        F = np.expm1(-log_lambda/a)*df2_raw/df1
        return dict(statistic=float(F), df1=df1, df2=df2,
                    pvalue=float(st.f.sf(F, df1, df2)))

    def normality_test(self):
        """Cholesky-whitened multivariate Jarque-Bera; ordering dependent."""
        self._require_fit()
        U = self.U - self.U.mean(axis=0)
        n, K = U.shape
        L = la.cholesky(U.T @ U/n, lower=True)
        Z = la.solve_triangular(L, U.T, lower=True).T
        skew = np.mean(Z**3, axis=0)
        kurt = np.mean(Z**4, axis=0)
        jb = n*(np.sum(skew**2)/6 + np.sum((kurt-3)**2)/24)
        return dict(statistic=float(jb), df=2*K, pvalue=float(st.chi2.sf(jb, 2*K)),
                    skewness=skew, kurtosis=kurt)

    def arch_test(self, h=1):
        """Multivariate ARCH-LM based on vech(u_t u_t')."""
        self._require_fit()
        h = self._integer(h, 1, 'h')
        i, j = np.tril_indices(self.K)
        V = self.U[:, i]*self.U[:, j]
        n = len(V)-h
        d = V.shape[1]
        if n <= 0:
            raise ValueError('Too many ARCH lags')
        Y = V[h:]
        X = np.column_stack([np.ones(n)] + [V[h-l:len(V)-l] for l in range(1,h+1)])
        if n-X.shape[1] < d:
            raise ValueError('Too few observations for multivariate ARCH-LM')
        _, e = self._ols(X, Y)
        e0 = Y-Y.mean(axis=0)
        S0, S1 = e0.T @ e0/n, e.T @ e/n
        LM = max(0., n*(d-np.trace(la.solve(S0, S1, assume_a='pos'))))
        df = h*d*d
        return dict(statistic=float(LM), df=df, pvalue=float(st.chi2.sf(LM, df)))

    def misspecification(self, serial_lags=4, arch_lags=1):
        """Return tests separately; an infeasible test is reported explicitly."""
        out = {}
        for name, fun, args in [('BG', self.breusch_godfrey, (serial_lags,)),
                                ('ES', self.edgerton_shukur, (serial_lags,)),
                                ('Normality', self.normality_test, ()),
                                ('ARCH', self.arch_test, (arch_lags,))]:
            try:
                out[name] = fun(*args)
            except (ValueError, la.LinAlgError) as e:
                out[name] = {'error': str(e)}
        return out

    def companion_matrix(self):
        self._require_fit()
        K, p = self.K, self.p
        F = np.zeros((K*p, K*p))
        if p:
            F[:K] = np.hstack(self.A)
        if p > 1:
            F[K:, :-K] = np.eye(K*(p-1))
        return F

    def eigenvalues(self):
        return np.linalg.eigvals(self.companion_matrix())

    def is_stable(self):
        return bool(np.all(np.abs(self.eigenvalues()) < 1))

    def vma(self, horizon=40):
        """Phi[h, response, innovation], h=0,...,horizon. Finite-horizon recursion."""
        self._require_fit()
        horizon = self._integer(horizon, 0, 'horizon')
        phi = np.zeros((horizon+1, self.K, self.K))
        phi[0] = np.eye(self.K)
        for h in range(1, horizon+1):
            for j in range(1, min(h, self.p)+1):
                phi[h] += self.A[j-1] @ phi[h-j]
        return phi

    def _variable(self, x):
        if isinstance(x, str):
            if self.names is None or x not in self.names:
                raise ValueError(f'Unknown variable {x!r}')
            return self.names.index(x)
        i = self._integer(x, 0, 'variable index')
        if i >= self.K:
            raise ValueError('Variable index outside data')
        return i

    def granger_causality(self, caused, causing):
        """Single target, one or more predictors; classical conditional F test."""
        self._require_fit()
        target = self._variable(caused)
        sources = [causing] if isinstance(causing, (str, int, np.integer)) else list(causing)
        sources = sorted(set(self._variable(x) for x in sources))
        if not sources or target in sources or self.p == 0:
            raise ValueError('Require p >= 1 and distinct causing/caused variables')
        drop = [self.offset+j*self.K+i for j in range(self.p) for i in sources]
        Xr = np.delete(self.X, drop, axis=1)
        _, ur = self._ols(Xr, self.Y[:, target:target+1])
        rss_r = float(np.sum(ur**2))
        rss_u = float(np.sum(self.U[:, target]**2))
        df1, df2 = len(drop), self.nobs-self.nreg
        if rss_u <= 0:
            raise ValueError('Zero residual variance')
        F = max(0., (rss_r-rss_u)/df1)/(rss_u/df2)
        return dict(statistic=F, df1=df1, df2=df2, pvalue=float(st.f.sf(F, df1, df2)))

    def cointegration(self, rank=None, deterministic='co', critical_values=None):
        """Johansen reduced rank estimation. p is the VAR order in levels.
        deterministic: 'n' none, 'ci' restricted constant, 'co' unrestricted
        constant, 'coli' unrestricted constant + restricted trend.
        Supply trace critical values for the exact specification and significance.
        Exogenous variables, if supplied, enter outside the cointegrating space.
        """
        p, K, y = self.p, self.K, self.data
        if p < 1 or K < 2:
            raise ValueError('Johansen requires p >= 1 and at least two variables here')
        if deterministic not in ('n', 'ci', 'co', 'coli'):
            raise ValueError("Choose 'n', 'ci', 'co', or 'coli'")
        dy = np.diff(y, axis=0)
        if p >= self.T:
            raise ValueError('Not enough observations for Johansen estimation')
        Y0, Y1 = dy[p-1:], y[p-1:-1]
        n = len(Y0)
        parts = []
        if deterministic in ('co', 'coli'):
            parts.append(np.ones((n, 1)))
        if deterministic == 'ci':
            Y1 = np.column_stack((Y1, np.ones(n)))
        if deterministic == 'coli':
            Y1 = np.column_stack((Y1, np.arange(p, self.T, dtype=float)))
        if self.exog is not None:
            parts.append(self.exog[p:])
        parts.extend(dy[p-1-j:len(dy)-j] for j in range(1,p))
        Z = np.hstack(parts) if parts else np.empty((n,0))
        if n - Z.shape[1] < Y0.shape[1] + Y1.shape[1]:
            raise ValueError('Too few observations for Johansen estimation')
        _, R0 = self._ols(Z, Y0)
        _, R1 = self._ols(Z, Y1)
        S00, S11, S01 = R0.T @ R0/n, R1.T @ R1/n, R0.T @ R1/n
        M = S01.T @ la.solve(S00, S01, assume_a='pos')
        eig, V = la.eigh((M+M.T)/2, S11)
        order = np.argsort(eig)[::-1][:K]
        eig, V = eig[order], V[:, order]
        if np.any(eig >= 1) or np.any(eig < -1e-8):
            raise ValueError('Degenerate canonical correlations; check data and sample size')
        eig = np.maximum(eig, 0.)
        trace = -n*np.array([np.log1p(-eig[r:]).sum() for r in range(K)])
        out = dict(eigenvalues=eig, trace=trace, beta_all=V, nobs=n,
                   deterministic=deterministic, rank=None)
        if critical_values is not None:
            cv = np.asarray(critical_values, dtype=float)
            if cv.shape != (K,) or not np.isfinite(cv).all():
                raise ValueError('Supply K finite trace critical values, for ranks 0,...,K-1')
            selected = next((r for r in range(K) if trace[r] <= cv[r]), K)
            out.update(critical_values=cv, selected_rank=selected)
            if rank is None:
                rank = selected
        if rank is not None:
            rank = self._integer(rank, 0, 'rank')
            if rank > K:
                raise ValueError('rank > K')
            beta = V[:, :rank]
            alpha = S01 @ beta  # beta' S11 beta = I
            gamma, u = self._ols(Z, Y0 - (Y1 @ beta) @ alpha.T)
            out.update(rank=rank, beta=beta, alpha=alpha,
                       Pi=alpha @ beta[:K].T, ect=Y1 @ beta,
                       short_run_coefficients=gamma, residuals=u,
                       Sigma=u.T @ u/n)
        return out

    def descriptive_statistics(self):
        """One row per variable, using sample variance (T-1)."""
        return pd.DataFrame({
            'Mean': self.mean(),
            'Median': np.median(self.data, axis=0),
            'Min': np.min(self.data, axis=0),
            'Max': np.max(self.data, axis=0),
            'Variance': self.varians(),
            'Std. Dev.': self.std(),
            'N': self.T
        }, index=self.names)

    def plot_data(self):
        """Plot the actual input data (log prices if downloaded)."""
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(self.K, 1, sharex=True, squeeze=False,
                                 figsize=(10, max(3, 2.4*self.K)))
        x = self.index if self.index is not None else np.arange(self.T)
        for i, ax in enumerate(axes[:, 0]):
            ax.plot(x, self.data[:, i])
            ax.set_title(str(self.names[i]))
            ax.grid(alpha=0.25)
        fig.tight_layout()
        return fig, axes[:, 0]

    def summary(self, full=False, maxlags=12, serial_lags=4, arch_lags=1,
                horizon=5, rank=None, deterministic='co', critical_values=None):
        """Print a report and return its components in a dictionary.

        full=False: descriptive statistics only (no model is fitted).
        full=True: estimate current p, report lag selection, diagnostics,
        companion/eigenvalues, VMA, pairwise conditional GC and Johansen.
        The lag suggestion is reported but does not silently change self.p.
        Classical GC p-values require appropriate stationary VAR assumptions.
        Johansen trace critical values must match the deterministic specification.
        """
        def show(title, obj):
            print('\n' + '='*60)
            print(title)
            print('='*60)
            print(obj.round(6) if isinstance(obj, pd.DataFrame) else obj)

        def section(key, title, function, display=lambda x: x):
            try:
                obj = function()
                out[key] = obj
                show(title, display(obj))
                return obj
            except (ValueError, la.LinAlgError, RuntimeError) as e:
                out[key] = {'error': str(e)}
                show(title, f'Not available: {e}')
                return None

        print('='*60)
        print('This is a Zwisler statistic')
        print('='*60)
        print(f'Observations (T): {self.T}')
        print(f'Variables    (K): {self.K}')
        print(f'Lag length   (p): {self.p}')
        print(f'Constant        : {self.constant}')
        out = {'descriptive': self.descriptive_statistics(),
               'covariance': pd.DataFrame(self.covariance(), index=self.names,
                                          columns=self.names)}
        show('DESCRIPTIVE STATISTICS', out['descriptive'])
        show('COVARIANCE MATRIX', out['covariance'])
        if not full:
            return out
        lag = section('lag_selection', 'LAG SELECTION',
                      lambda: self.lag_selection(maxlags),
                      lambda x: pd.DataFrame(x['table']))
        if lag is not None:
            print('Selected lags:', lag['selected'])
        section('top_down', 'TOP-DOWN LR TEST', lambda: self.top_down(maxlags))
        fit = section('fit', f'VAR({self.p}) ESTIMATION', self.fit,
                      lambda x: pd.DataFrame(x.B, columns=self.names))
        if fit is None:
            return out
        show('RESIDUAL COVARIANCE (ML)', pd.DataFrame(self.Sigma,
             index=self.names, columns=self.names))
        section('diagnostics', 'MISSPECIFICATION TESTS',
                lambda: self.misspecification(serial_lags, arch_lags),
                lambda x: pd.DataFrame(x).T.drop(columns=['skewness','kurtosis'], errors='ignore'))
        section('companion', 'COMPANION MATRIX', self.companion_matrix)
        section('eigenvalues', 'EIGENVALUES', self.eigenvalues)
        stable = section('stable', 'STABILITY', self.is_stable)
        if stable is False:
            print('Unstable VAR: finite-horizon VMA coefficients can be calculated, '
                  'but the stationary infinite VMA and standard GC inference are not justified.')
        section('vma', 'VMA COEFFICIENTS (horizon, response, innovation)',
                lambda: self.vma(horizon))
        if self.K > 1 and self.p > 0:
            def gc_table():
                rows = []
                for target in range(self.K):
                    for source in range(self.K):
                        if source != target:
                            result = self.granger_causality(target, source)
                            rows.append(dict(causing=self.names[source], caused=self.names[target], **result))
                return pd.DataFrame(rows)
            if stable:
                section('granger', 'GRANGER NON-CAUSALITY (classical F tests)', gc_table)
            else:
                print('GRANGER: classical F tests omitted from summary for unstable VAR.')
            joh = section('cointegration', 'JOHANSEN TRACE TEST',
                          lambda: self.cointegration(rank, deterministic, critical_values),
                          lambda x: pd.DataFrame({'rank': np.arange(self.K),
                              'eigenvalue': x['eigenvalues'], 'trace': x['trace'],
                              **({'critical_value': x['critical_values']} if 'critical_values' in x else {})}))
            if joh is not None:
                if 'selected_rank' in joh:
                    print('Selected rank:', joh['selected_rank'])
                else:
                    print('No automatic rank selection without matching trace critical values.')
                if joh['rank'] is not None:
                    show('BETA (cointegration vectors)', joh['beta'])
                    show('ALPHA (adjustment coefficients)', joh['alpha'])
        else:
            print('GC and Johansen require at least two variables and p >= 1 in this class.')
        return out
