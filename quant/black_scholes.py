"""Black-Scholes price and Greeks of a European call, in closed form.

Black-Scholes is homogeneous of degree one in (spot, strike): C(S, K) = K * C(S / K, 1). So the strike is
fixed at K = 1 and the spot S is the moneyness S / K. With no dividends:

    d1 = (ln S + (r + sigma^2 / 2) T) / (sigma sqrt(T)),   d2 = d1 - sigma sqrt(T)
    C  = S N(d1) - exp(-r T) N(d2)

T is the time to maturity in years. Theta follows the usual convention theta = -dC/dT (the value lost as one
year passes).

N is computed with math.erfc, one Python call per element: exact to double precision without adding scipy,
but much slower than a vectorised implementation would be.
"""

import math

import numpy as np

_erfc = np.vectorize(math.erfc, otypes=[np.float64])


def norm_cdf(x: np.ndarray) -> np.ndarray:
    return 0.5 * _erfc(-np.asarray(x, dtype=np.float64) / math.sqrt(2.0))


def norm_pdf(x: np.ndarray) -> np.ndarray:
    return np.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi)


def _d1_d2(s, t, sigma, r):
    vol = sigma * np.sqrt(t)
    d1 = (np.log(s) + (r + 0.5 * sigma ** 2) * t) / vol
    return d1, d1 - vol


def call_price(s, t, sigma, r) -> np.ndarray:
    d1, d2 = _d1_d2(s, t, sigma, r)
    return s * norm_cdf(d1) - np.exp(-r * t) * norm_cdf(d2)


def put_price(s, t, sigma, r) -> np.ndarray:
    """By put-call parity: P = C - S + exp(-r T) K."""
    return call_price(s, t, sigma, r) - s + np.exp(-r * t)


def call_greeks(s, t, sigma, r) -> dict:
    """Price and the analytic sensitivities of the call."""
    d1, d2 = _d1_d2(s, t, sigma, r)
    nd1, nd2, pd1 = norm_cdf(d1), norm_cdf(d2), norm_pdf(d1)
    disc = np.exp(-r * t)
    sqrt_t = np.sqrt(t)
    return dict(
        price=s * nd1 - disc * nd2,
        delta=nd1,                                                 # dC/dS
        gamma=pd1 / (s * sigma * sqrt_t),                          # d2C/dS2
        vega=s * pd1 * sqrt_t,                                     # dC/dsigma
        theta=-(s * pd1 * sigma / (2.0 * sqrt_t) + r * disc * nd2),  # -dC/dT
        rho=t * disc * nd2,                                        # dC/dr
    )
