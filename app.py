import io
import math
import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

warnings.filterwarnings("ignore")

# Optional Yahoo Finance support
try:
    import yfinance as yf
    YFINANCE_AVAILABLE = True
except ImportError:
    YFINANCE_AVAILABLE = False


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Monte Carlo Investment Portfolio Simulator",
    page_icon="📈",
    layout="wide"
)


# ============================================================
# CONSTANTS
# ============================================================

TRADING_DAYS = 252
DEFAULT_SIMULATIONS = 10_000
DEFAULT_YEARS = 10

RISK_FREE_RATE = 0.02


# ============================================================
# DATA CLASSES
# ============================================================

@dataclass
class AssetStatistics:
    mean_daily_return: float
    volatility_daily: float
    mean_annual_return: float
    volatility_annual: float


@dataclass
class PortfolioResult:
    name: str
    weights: np.ndarray
    final_values: np.ndarray
    expected_final_value: float
    expected_return: float
    volatility: float
    probability_of_loss: float
    minimum_value: float
    maximum_value: float
    median_value: float
    percentile_5: float
    percentile_25: float
    percentile_75: float
    percentile_95: float
    var_95: float
    expected_shortfall_95: float
    sharpe_ratio: float
    maximum_drawdown: float


# ============================================================
# GENERAL UTILITY FUNCTIONS
# ============================================================

def format_currency(value):
    return f"£{value:,.2f}"


def format_percentage(value):
    return f"{value * 100:.2f}%"


def validate_weights(weights):
    weights = np.asarray(weights, dtype=float)

    if np.any(weights < 0):
        return False

    return np.isclose(weights.sum(), 1.0, atol=1e-6)


def normalise_weights(weights):
    weights = np.asarray(weights, dtype=float)

    total = weights.sum()

    if total <= 0:
        raise ValueError("Portfolio weights must contain at least one positive value.")

    return weights / total


# ============================================================
# HISTORICAL DATA LOADING
# ============================================================

def load_csv_data(uploaded_file):
    """
    Expected CSV format:

    Date,Asset,Close

    2020-01-01,AAPL,75.00
    2020-01-02,AAPL,76.20
    2020-01-01,MSFT,160.00
    ...
    """

    df = pd.read_csv(uploaded_file)

    df.columns = [str(c).strip() for c in df.columns]

    required_columns = {"Date", "Asset", "Close"}

    if not required_columns.issubset(df.columns):
        raise ValueError(
            "CSV must contain the following columns: "
            "Date, Asset, Close"
        )

    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    df["Close"] = pd.to_numeric(df["Close"], errors="coerce")

    df = df.dropna(subset=["Date", "Asset", "Close"])

    df["Asset"] = df["Asset"].astype(str)

    df = df.sort_values(["Asset", "Date"])

    return df


def download_yahoo_data(tickers, start_date, end_date):
    """
    Download historical adjusted closing prices from Yahoo Finance.
    """

    if not YFINANCE_AVAILABLE:
        raise ImportError(
            "yfinance is not installed. Run: pip install yfinance"
        )

    all_data = []

    for ticker in tickers:
        ticker = ticker.strip().upper()

        if not ticker:
            continue

        data = yf.download(
            ticker,
            start=start_date,
            end=end_date,
            auto_adjust=True,
            progress=False
        )

        if data.empty:
            continue

        # Handle different yfinance column structures
        if isinstance(data.columns, pd.MultiIndex):
            if ("Close", ticker) in data.columns:
                close_prices = data[("Close", ticker)]
            elif ("Adj Close", ticker) in data.columns:
                close_prices = data[("Adj Close", ticker)]
            else:
                close_prices = data.iloc[:, 0]
        else:
            if "Close" in data.columns:
                close_prices = data["Close"]
            elif "Adj Close" in data.columns:
                close_prices = data["Adj Close"]
            else:
                close_prices = data.iloc[:, 0]

        temp = pd.DataFrame({
            "Date": close_prices.index,
            "Asset": ticker,
            "Close": close_prices.values
        })

        all_data.append(temp)

    if not all_data:
        raise ValueError("No historical data was downloaded.")

    result = pd.concat(all_data, ignore_index=True)

    result["Date"] = pd.to_datetime(result["Date"])
    result["Close"] = pd.to_numeric(result["Close"], errors="coerce")

    result = result.dropna()

    return result.sort_values(["Asset", "Date"])


# ============================================================
# PRICE DATA -> RETURNS
# ============================================================

def create_price_matrix(data):
    """
    Converts long-format price data into:

                 AAPL    MSFT    BOND
    Date
    2020-01-01   ...
    """

    prices = data.pivot_table(
        index="Date",
        columns="Asset",
        values="Close"
    )

    prices = prices.sort_index()

    # Forward fill missing values.
    prices = prices.ffill()

    # Remove rows where everything is missing.
    prices = prices.dropna(how="all")

    return prices


def calculate_returns(prices):
    """
    Calculates percentage returns between consecutive prices.

    r_t = (P_t / P_(t-1)) - 1
    """

    returns = prices.pct_change()

    returns = returns.replace([np.inf, -np.inf], np.nan)

    returns = returns.dropna(how="all")

    return returns


# ============================================================
# STATISTICAL ANALYSIS
# ============================================================

def calculate_asset_statistics(returns):
    statistics = {}

    for asset in returns.columns:

        series = returns[asset].dropna()

        mean_daily = series.mean()
        volatility_daily = series.std()

        mean_annual = mean_daily * TRADING_DAYS

        volatility_annual = volatility_daily * np.sqrt(TRADING_DAYS)

        statistics[asset] = AssetStatistics(
            mean_daily_return=mean_daily,
            volatility_daily=volatility_daily,
            mean_annual_return=mean_annual,
            volatility_annual=volatility_annual
        )

    return statistics


def calculate_annualised_covariance(returns):
    return returns.cov() * TRADING_DAYS


def calculate_correlation_matrix(returns):
    return returns.corr()


# ============================================================
# PORTFOLIO STATISTICS
# ============================================================

def portfolio_expected_return(weights, returns):
    annual_returns = returns.mean() * TRADING_DAYS

    return float(np.dot(weights, annual_returns.values))


def portfolio_volatility(weights, returns):
    covariance = calculate_annualised_covariance(returns)

    return float(
        np.sqrt(
            np.dot(
                weights,
                np.dot(covariance.values, weights)
            )
        )
    )


def calculate_sharpe_ratio(
    expected_return,
    volatility,
    risk_free_rate=RISK_FREE_RATE
):
    if volatility <= 0:
        return 0.0

    return (expected_return - risk_free_rate) / volatility


# ============================================================
# CORRELATED RANDOM RETURNS
# ============================================================

def make_positive_semidefinite(matrix):
    """
    Corrects numerical problems in a covariance/correlation matrix.
    """

    matrix = np.asarray(matrix, dtype=float)

    eigenvalues, eigenvectors = np.linalg.eigh(matrix)

    eigenvalues[eigenvalues < 0] = 0

    corrected = (
        eigenvectors
        @ np.diag(eigenvalues)
        @ eigenvectors.T
    )

    return corrected


def generate_correlated_returns(
    mean_returns,
    covariance_matrix,
    simulations,
    periods,
    random_seed=None
):
    """
    Generates correlated normally distributed returns.

    Shape returned:

        simulations x periods x assets
    """

    rng = np.random.default_rng(random_seed)

    assets = len(mean_returns)

    covariance_matrix = make_positive_semidefinite(
        covariance_matrix
    )

    # Cholesky decomposition.
    try:
        L = np.linalg.cholesky(
            covariance_matrix + np.eye(assets) * 1e-10
        )
    except np.linalg.LinAlgError:
        eigenvalues, eigenvectors = np.linalg.eigh(
            covariance_matrix
        )

        eigenvalues = np.maximum(eigenvalues, 0)

        L = eigenvectors @ np.diag(
            np.sqrt(eigenvalues)
        )

    random_values = rng.normal(
        size=(simulations, periods, assets)
    )

    correlated = np.einsum(
        "spa,ab->spb",
        random_values,
        L.T
    )

    correlated += np.asarray(mean_returns)

    return correlated


# ============================================================
# MONTE CARLO SIMULATION
# ============================================================

def monte_carlo_simulation(
    initial_investment,
    weights,
    returns,
    years,
    simulations=10_000,
    random_seed=None,
    tax_rate=0.0
):
    """
    Main Monte Carlo simulation.

    Each simulation generates a different sequence of
    correlated asset returns.

    Portfolio value:

        V_t = V_(t-1) * (1 + portfolio_return_t)
    """

    periods = int(years * TRADING_DAYS)

    asset_names = list(returns.columns)

    mean_returns = returns.mean().values

    covariance = returns.cov().values

    simulated_returns = generate_correlated_returns(
        mean_returns=mean_returns,
        covariance_matrix=covariance,
        simulations=simulations,
        periods=periods,
        random_seed=random_seed
    )

    # Calculate portfolio daily returns.
    portfolio_returns = np.einsum(
        "spa,a->sp",
        simulated_returns,
        weights
    )

    # Prevent mathematically impossible negative values.
    portfolio_returns = np.maximum(
        portfolio_returns,
        -0.999
    )

    # Calculate cumulative growth.
    growth = np.cumprod(
        1 + portfolio_returns,
        axis=1
    )

    # Portfolio values through time.
    paths = initial_investment * growth

    final_values = paths[:, -1]

    # Tax is applied only to profits.
    if tax_rate > 0:

        profits = np.maximum(
            final_values - initial_investment,
            0
        )

        taxes = profits * tax_rate

        final_values = final_values - taxes

    return final_values, paths, simulated_returns


# ============================================================
# HISTORICAL BOOTSTRAP SIMULATION
# ============================================================

def bootstrap_simulation(
    initial_investment,
    weights,
    returns,
    years,
    simulations=10_000,
    random_seed=None,
    tax_rate=0.0
):
    """
    Alternative simulation method.

    Instead of assuming normally distributed returns,
    actual historical daily return observations are
    sampled randomly with replacement.

    This can preserve some characteristics of the
    historical distribution, including extreme observations.
    """

    rng = np.random.default_rng(random_seed)

    periods = int(years * TRADING_DAYS)

    clean_returns = returns.dropna()

    if len(clean_returns) < 10:
        raise ValueError(
            "Not enough historical observations for bootstrap simulation."
        )

    sampled_indices = rng.integers(
        0,
        len(clean_returns),
        size=(simulations, periods)
    )

    sampled = clean_returns.iloc[
        sampled_indices.ravel()
    ].values.reshape(
        simulations,
        periods,
        len(returns.columns)
    )

    portfolio_returns = np.einsum(
        "spa,a->sp",
        sampled,
        weights
    )

    portfolio_returns = np.maximum(
        portfolio_returns,
        -0.999
    )

    growth = np.cumprod(
        1 + portfolio_returns,
        axis=1
    )

    paths = initial_investment * growth

    final_values = paths[:, -1]

    if tax_rate > 0:

        profits = np.maximum(
            final_values - initial_investment,
            0
        )

        final_values -= profits * tax_rate

    return final_values, paths, sampled


# ============================================================
# RISK ANALYSIS
# ============================================================

def calculate_max_drawdown(paths):
    """
    Calculates average maximum drawdown across simulations.
    """

    running_max = np.maximum.accumulate(paths, axis=1)

    drawdowns = (
        paths - running_max
    ) / running_max

    maximum_drawdowns = drawdowns.min(axis=1)

    return float(
        np.mean(maximum_drawdowns)
    )


def calculate_risk_metrics(
    final_values,
    initial_investment,
    paths,
    years
):

    expected_final_value = float(
        np.mean(final_values)
    )

    median_value = float(
        np.median(final_values)
    )

    expected_return = (
        expected_final_value / initial_investment
    ) ** (1 / years) - 1

    volatility = float(
        np.std(final_values) / initial_investment
    )

    probability_loss = float(
        np.mean(final_values < initial_investment)
    )

    minimum_value = float(
        np.min(final_values)
    )

    maximum_value = float(
        np.max(final_values)
    )

    percentile_5 = float(
        np.percentile(final_values, 5)
    )

    percentile_25 = float(
        np.percentile(final_values, 25)
    )

    percentile_75 = float(
        np.percentile(final_values, 75)
    )

    percentile_95 = float(
        np.percentile(final_values, 95)
    )

    # Value at Risk measured as loss from starting capital.
    var_95 = (
        initial_investment
        - percentile_5
    )

    # Expected Shortfall:
    # average outcome of the worst 5% of simulations.
    worst_5_percent = final_values[
        final_values <= percentile_5
    ]

    if len(worst_5_percent) > 0:
        expected_shortfall = (
            initial_investment
            - np.mean(worst_5_percent)
        )
    else:
        expected_shortfall = 0

    sharpe = calculate_sharpe_ratio(
        expected_return,
        volatility
    )

    max_drawdown = calculate_max_drawdown(paths)

    return {
        "Expected Final Value": expected_final_value,
        "Expected Annual Return": expected_return,
        "Volatility": volatility,
        "Probability of Loss": probability_loss,
        "Minimum Value": minimum_value,
        "Maximum Value": maximum_value,
        "Median Value": median_value,
        "5th Percentile": percentile_5,
        "25th Percentile": percentile_25,
        "75th Percentile": percentile_75,
        "95th Percentile": percentile_95,
        "VaR 95%": var_95,
        "Expected Shortfall 95%": expected_shortfall,
        "Sharpe Ratio": sharpe,
        "Average Maximum Drawdown": max_drawdown
    }


# ============================================================
# PORTFOLIO OPTIMISATION
# ============================================================

def generate_random_weights(
    number_assets,
    number_portfolios,
    random_seed=None
):
    """
    Generates random portfolio allocations using
    a Dirichlet distribution.

    Every generated portfolio sums to 100%.
    """

    rng = np.random.default_rng(random_seed)

    weights = rng.dirichlet(
        np.ones(number_assets),
        size=number_portfolios
    )

    return weights


def optimise_portfolios(
    returns,
    number_portfolios,
    risk_tolerance,
    random_seed=None
):
    """
    Searches randomly generated portfolios.

    The risk tolerance is expressed as annual volatility.

    Returns the portfolio with the highest expected return
    amongst those whose volatility is below the user's
    selected risk tolerance.
    """

    assets = list(returns.columns)

    number_assets = len(assets)

    covariance = calculate_annualised_covariance(
        returns
    ).values

    annual_returns = (
        returns.mean() * TRADING_DAYS
    ).values

    candidate_weights = generate_random_weights(
        number_assets,
        number_portfolios,
        random_seed
    )

    expected_returns = candidate_weights @ annual_returns

    portfolio_variances = np.einsum(
        "ij,jk,ik->i",
        candidate_weights,
        covariance,
        candidate_weights
    )

    volatilities = np.sqrt(
        np.maximum(portfolio_variances, 0)
    )

    valid = volatilities <= risk_tolerance

    if not np.any(valid):
        # If no portfolio meets the restriction,
        # return the lowest-risk portfolio.
        best_index = np.argmin(volatilities)
    else:
        valid_indices = np.where(valid)[0]

        best_index = valid_indices[
            np.argmax(
                expected_returns[valid_indices]
            )
        ]

    return {
        "weights": candidate_weights[best_index],
        "expected_return": expected_returns[best_index],
        "volatility": volatilities[best_index]
    }


# ============================================================
# PORTFOLIO COMPARISON
# ============================================================

def simulate_portfolio(
    name,
    initial_investment,
    weights,
    returns,
    years,
    simulations,
    simulation_method,
    random_seed,
    tax_rate
):

    if simulation_method == "Monte Carlo - Normal":

        final_values, paths, _ = monte_carlo_simulation(
            initial_investment=initial_investment,
            weights=weights,
            returns=returns,
            years=years,
            simulations=simulations,
            random_seed=random_seed,
            tax_rate=tax_rate
        )

    else:

        final_values, paths, _ = bootstrap_simulation(
            initial_investment=initial_investment,
            weights=weights,
            returns=returns,
            years=years,
            simulations=simulations,
            random_seed=random_seed,
            tax_rate=tax_rate
        )

    metrics = calculate_risk_metrics(
        final_values=final_values,
        initial_investment=initial_investment,
        paths=paths,
        years=years
    )

    return PortfolioResult(
        name=name,
        weights=weights,
        final_values=final_values,
        expected_final_value=metrics["Expected Final Value"],
        expected_return=metrics["Expected Annual Return"],
        volatility=metrics["Volatility"],
        probability_of_loss=metrics["Probability of Loss"],
        minimum_value=metrics["Minimum Value"],
        maximum_value=metrics["Maximum Value"],
        median_value=metrics["Median Value"],
        percentile_5=metrics["5th Percentile"],
        percentile_25=metrics["25th Percentile"],
        percentile_75=metrics["75th Percentile"],
        percentile_95=metrics["95th Percentile"],
        var_95=metrics["VaR 95%"],
        expected_shortfall_95=metrics["Expected Shortfall 95%"],
        sharpe_ratio=metrics["Sharpe Ratio"],
        maximum_drawdown=metrics["Average Maximum Drawdown"]
    )


# ============================================================
# STREAMLIT SIDEBAR
# ============================================================

st.title("📈 Monte Carlo Investment Portfolio Simulator")

st.markdown(
    """
This application uses historical financial data and Monte Carlo
simulation to investigate how different portfolio allocations may
perform under a range of simulated market conditions.

**Important:** simulated results are not predictions or guarantees
of future investment performance.
"""
)

st.sidebar.header("Simulation Settings")

initial_investment = st.sidebar.number_input(
    "Initial Investment (£)",
    min_value=100.0,
    value=10_000.0,
    step=500.0
)

years = st.sidebar.slider(
    "Investment Period (Years)",
    min_value=1,
    max_value=50,
    value=10
)

simulations = st.sidebar.number_input(
    "Number of Simulations",
    min_value=1_000,
    max_value=100_000,
    value=10_000,
    step=1_000
)

random_seed = st.sidebar.number_input(
    "Random Seed",
    min_value=0,
    max_value=1_000_000,
    value=42
)

simulation_method = st.sidebar.selectbox(
    "Simulation Method",
    [
        "Monte Carlo - Normal",
        "Historical Bootstrap"
    ]
)

tax_enabled = st.sidebar.checkbox(
    "Apply Estimated Tax to Profits"
)

if tax_enabled:

    tax_rate = st.sidebar.slider(
        "Estimated Tax Rate",
        min_value=0.0,
        max_value=1.0,
        value=0.20,
        step=0.01
    )

else:

    tax_rate = 0.0


# ============================================================
# DATA SOURCE
# ============================================================

st.header("1. Historical Financial Data")

data_source = st.radio(
    "Choose data source",
    [
        "Upload CSV",
        "Download from Yahoo Finance"
    ],
    horizontal=True
)

data = None

if data_source == "Upload CSV":

    uploaded_file = st.file_uploader(
        "Upload historical data CSV",
        type=["csv"]
    )

    st.caption(
        "Required columns: Date, Asset, Close"
    )

    if uploaded_file is not None:

        try:
            data = load_csv_data(uploaded_file)

            st.success(
                f"Loaded {len(data):,} historical observations."
            )

        except Exception as e:

            st.error(
                f"Could not load CSV: {e}"
            )


else:

    tickers_text = st.text_input(
        "Yahoo Finance tickers",
        value="AAPL,MSFT,SPY,TLT"
    )

    col1, col2 = st.columns(2)

    with col1:

        start_date = st.date_input(
            "Start Date",
            value=pd.Timestamp("2010-01-01")
        )

    with col2:

        end_date = st.date_input(
            "End Date",
            value=pd.Timestamp.today()
        )

    if st.button("Download Historical Data"):

        try:

            tickers = [
                x.strip().upper()
                for x in tickers_text.split(",")
                if x.strip()
            ]

            data = download_yahoo_data(
                tickers,
                start_date,
                end_date
            )

            st.session_state["market_data"] = data

            st.success(
                f"Downloaded {len(data):,} observations."
            )

        except Exception as e:

            st.error(
                f"Download failed: {e}"
            )

    if data is None and "market_data" in st.session_state:

        data = st.session_state["market_data"]


# ============================================================
# STOP IF NO DATA
# ============================================================

if data is None:

    st.info(
        "Upload historical data or download market data to continue."
    )

    st.stop()


# ============================================================
# PREPARE DATA
# ============================================================

prices = create_price_matrix(data)

returns = calculate_returns(prices)

assets = list(returns.columns)


if len(assets) < 2:

    st.error(
        "At least two assets are required for portfolio comparison."
    )

    st.stop()


# Remove assets with insufficient observations.

valid_assets = []

for asset in assets:

    if returns[asset].dropna().shape[0] >= 30:

        valid_assets.append(asset)

returns = returns[valid_assets]

prices = prices[valid_assets]

assets = valid_assets


# ============================================================
# DATA SUMMARY
# ============================================================

st.subheader("Historical Data Summary")

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric(
        "Assets",
        len(assets)
    )

with col2:
    st.metric(
        "Historical Days",
        len(returns)
    )

with col3:
    st.metric(
        "Start Date",
        prices.index.min().strftime("%Y-%m-%d")
    )

with col4:
    st.metric(
        "End Date",
        prices.index.max().strftime("%Y-%m-%d")
    )


# ============================================================
# ASSET STATISTICS
# ============================================================

st.subheader("Asset Statistics")

statistics = calculate_asset_statistics(
    returns
)

statistics_rows = []

for asset in assets:

    stat = statistics[asset]

    statistics_rows.append({
        "Asset": asset,
        "Mean Annual Return":
            stat.mean_annual_return,
        "Annual Volatility":
            stat.volatility_annual,
        "Daily Mean Return":
            stat.mean_daily_return,
        "Daily Volatility":
            stat.volatility_daily
    })

statistics_df = pd.DataFrame(
    statistics_rows
)

display_statistics = statistics_df.copy()

for column in [
    "Mean Annual Return",
    "Annual Volatility",
    "Daily Mean Return",
    "Daily Volatility"
]:

    display_statistics[column] = (
        display_statistics[column] * 100
    ).round(2).astype(str) + "%"


st.dataframe(
    display_statistics,
    use_container_width=True,
    hide_index=True
)


# ============================================================
# HISTORICAL PRICE CHART
# ============================================================

st.subheader("Historical Prices")

selected_assets_chart = st.multiselect(
    "Select assets",
    assets,
    default=assets[:min(4, len(assets))]
)

if selected_assets_chart:

    fig, ax = plt.subplots(figsize=(12, 5))

    for asset in selected_assets_chart:

        series = prices[asset].dropna()

        # Normalise to 100 so assets with different
        # starting prices can be compared.
        normalised = (
            series / series.iloc[0]
        ) * 100

        ax.plot(
            normalised.index,
            normalised.values,
            label=asset
        )

    ax.set_title(
        "Normalised Historical Asset Performance"
    )

    ax.set_ylabel("Value (Starting Value = 100)")
    ax.set_xlabel("Date")

    ax.legend()

    ax.grid(alpha=0.2)

    st.pyplot(fig)

    plt.close(fig)


# ============================================================
# CORRELATION MATRIX
# ============================================================

st.subheader("Asset Correlation Matrix")

correlation = calculate_correlation_matrix(
    returns
)

fig, ax = plt.subplots(
    figsize=(max(7, len(assets) * 1.1), 6)
)

image = ax.imshow(
    correlation.values,
    cmap="coolwarm",
    vmin=-1,
    vmax=1
)

ax.set_xticks(
    range(len(assets))
)

ax.set_yticks(
    range(len(assets))
)

ax.set_xticklabels(
    assets,
    rotation=45,
    ha="right"
)

ax.set_yticklabels(
    assets
)

for i in range(len(assets)):

    for j in range(len(assets)):

        ax.text(
            j,
            i,
            f"{correlation.iloc[i, j]:.2f}",
            ha="center",
            va="center",
            color="black"
        )

fig.colorbar(
    image,
    ax=ax,
    label="Correlation"
)

ax.set_title(
    "Historical Return Correlation"
)

st.pyplot(fig)

plt.close(fig)


# ============================================================
# PORTFOLIO CREATION
# ============================================================

st.header("2. Portfolio Configuration")

st.markdown(
    """
Enter the percentage allocation for each asset. The total allocation
must equal 100%.
"""
)

portfolio_count = st.number_input(
    "Number of portfolios",
    min_value=1,
    max_value=10,
    value=3,
    step=1
)

portfolio_definitions = []

for portfolio_number in range(
    1,
    portfolio_count + 1
):

    st.subheader(
        f"Portfolio {portfolio_number}"
    )

    portfolio_name = st.text_input(
        "Portfolio Name",
        value=f"Portfolio {portfolio_number}",
        key=f"name_{portfolio_number}"
    )

    cols = st.columns(
        min(len(assets), 4)
    )

    weights = []

    for index, asset in enumerate(assets):

        with cols[index % len(cols)]:

            weight = st.number_input(
                f"{asset} (%)",
                min_value=0.0,
                max_value=100.0,
                value=(
                    100.0 / len(assets)
                ),
                step=1.0,
                key=f"weight_{portfolio_number}_{asset}"
            )

            weights.append(weight / 100)

    weights = np.asarray(weights)

    total_weight = weights.sum()

    if not np.isclose(
        total_weight,
        1.0,
        atol=0.0001
    ):

        st.warning(
            f"Allocation currently totals "
            f"{total_weight * 100:.2f}%. "
            f"It must equal 100%."
        )

    else:

        portfolio_definitions.append(
            (
                portfolio_name,
                weights
            )
        )


# ============================================================
# DEFAULT PORTFOLIOS
# ============================================================

st.header("3. Example Strategies")

if st.button(
    "Generate Example Portfolio Strategies"
):

    st.session_state["example_portfolios"] = True


if st.session_state.get(
    "example_portfolios",
    False
):

    n = len(assets)

    equal_weights = np.ones(n) / n

    stock_heavy = np.zeros(n)

    stock_heavy[0] = 0.70

    if n > 1:
        stock_heavy[1:] = 0.30 / (n - 1)

    conservative = np.zeros(n)

    conservative[0] = 0.30

    if n > 1:
        conservative[1:] = 0.70 / (n - 1)

    example_portfolios = [
        (
            "Equal Weight",
            equal_weights
        ),
        (
            "Growth",
            stock_heavy
        ),
        (
            "Conservative",
            conservative
        )
    ]

    st.write(
        "Example allocations:"
    )

    example_table = []

    for name, weights in example_portfolios:

        row = {
            "Portfolio": name
        }

        for asset, weight in zip(
            assets,
            weights
        ):

            row[asset] = (
                f"{weight * 100:.1f}%"
            )

        example_table.append(row)

    st.dataframe(
        pd.DataFrame(example_table),
        use_container_width=True,
        hide_index=True
    )

    if st.button(
        "Run Example Portfolios"
    ):

        portfolio_definitions = (
            example_portfolios
        )


# ============================================================
# OPTIMISATION
# ============================================================

st.header("4. Portfolio Optimisation")

st.markdown(
    """
The optimiser generates many possible asset allocations and searches
for portfolios that satisfy the selected maximum volatility while
providing comparatively high expected return.
"""
)

risk_tolerance = st.slider(
    "Maximum acceptable annual volatility",
    min_value=0.01,
    max_value=1.00,
    value=0.20,
    step=0.01,
    format="%.0%%"
)

optimisation_iterations = st.number_input(
    "Number of random portfolios to test",
    min_value=1_000,
    max_value=250_000,
    value=25_000,
    step=5_000
)

if st.button(
    "Optimise Portfolio"
):

    with st.spinner(
        "Searching possible portfolio allocations..."
    ):

        optimal = optimise_portfolios(
            returns=returns,
            number_portfolios=optimisation_iterations,
            risk_tolerance=risk_tolerance,
            random_seed=random_seed
        )

    optimal_weights = optimal["weights"]

    st.session_state["optimal_portfolio"] = (
        "Optimised Portfolio",
        optimal_weights
    )

    st.success(
        "Optimised portfolio generated."
    )

    optimisation_table = pd.DataFrame({
        "Asset": assets,
        "Allocation": [
            f"{x * 100:.2f}%"
            for x in optimal_weights
        ]
    })

    st.dataframe(
        optimisation_table,
        use_container_width=True,
        hide_index=True
    )

    st.write(
        f"Estimated annual return: "
        f"{optimal['expected_return'] * 100:.2f}%"
    )

    st.write(
        f"Estimated annual volatility: "
        f"{optimal['volatility'] * 100:.2f}%"
    )


# ============================================================
# RUN SIMULATIONS
# ============================================================

st.header("5. Monte Carlo Simulation")

run_simulation = st.button(
    "🚀 Run Portfolio Simulation",
    type="primary"
)

if run_simulation:

    if not portfolio_definitions:

        st.error(
            "Please create at least one valid portfolio."
        )

        st.stop()

    results = []

    progress = st.progress(0)

    total_portfolios = len(
        portfolio_definitions
    )

    for index, (
        portfolio_name,
        weights
    ) in enumerate(
        portfolio_definitions
    ):

        result = simulate_portfolio(
            name=portfolio_name,
            initial_investment=initial_investment,
            weights=weights,
            returns=returns,
            years=years,
            simulations=simulations,
            simulation_method=simulation_method,
            random_seed=random_seed + index,
            tax_rate=tax_rate
        )

        results.append(result)

        progress.progress(
            (index + 1) / total_portfolios
        )

    st.session_state["results"] = results

    st.success(
        f"Completed {len(results)} portfolio simulations "
        f"using {simulations:,} scenarios each."
    )


# ============================================================
# RESULTS
# ============================================================

if "results" in st.session_state:

    results = st.session_state["results"]

    st.header("6. Simulation Results")

    # --------------------------------------------------------
    # SUMMARY TABLE
    # --------------------------------------------------------

    summary_rows = []

    for result in results:

        summary_rows.append({

            "Portfolio":
                result.name,

            "Expected Final Value":
                result.expected_final_value,

            "Expected Annual Return":
                result.expected_return,

            "Volatility":
                result.volatility,

            "Probability of Loss":
                result.probability_of_loss,

            "Median":
                result.median_value,

            "5th Percentile":
                result.percentile_5,

            "95th Percentile":
                result.percentile_95,

            "Sharpe Ratio":
                result.sharpe_ratio,

            "Maximum Drawdown":
                result.maximum_drawdown

        })

    summary_df = pd.DataFrame(
        summary_rows
    )

    display_df = summary_df.copy()

    for column in [
        "Expected Final Value",
        "Median",
        "5th Percentile",
        "95th Percentile"
    ]:

        display_df[column] = (
            display_df[column]
            .map(format_currency)
        )

    for column in [
        "Expected Annual Return",
        "Volatility",
        "Probability of Loss",
        "Maximum Drawdown"
    ]:

        display_df[column] = (
            display_df[column] * 100
        ).round(2).astype(str) + "%"

    display_df["Sharpe Ratio"] = (
        display_df["Sharpe Ratio"]
        .round(2)
    )

    st.dataframe(
        display_df,
        use_container_width=True,
        hide_index=True
    )


    # --------------------------------------------------------
    # PORTFOLIO ALLOCATION
    # --------------------------------------------------------

    st.subheader("Portfolio Allocations")

    allocation_rows = []

    for result in results:

        row = {
            "Portfolio": result.name
        }

        for asset, weight in zip(
            assets,
            result.weights
        ):

            row[asset] = weight

        allocation_rows.append(row)

    allocation_df = pd.DataFrame(
        allocation_rows
    )

    display_allocation = allocation_df.copy()

    for asset in assets:

        display_allocation[asset] = (
            display_allocation[asset] * 100
        ).round(2).astype(str) + "%"

    st.dataframe(
        display_allocation,
        use_container_width=True,
        hide_index=True
    )


    # --------------------------------------------------------
    # DISTRIBUTION HISTOGRAM
    # --------------------------------------------------------

    st.subheader(
        "Distribution of Final Portfolio Values"
    )

    fig, ax = plt.subplots(
        figsize=(12, 6)
    )

    for result in results:

        ax.hist(
            result.final_values,
            bins=60,
            alpha=0.45,
            label=result.name
        )

        ax.axvline(
            result.expected_final_value,
            linestyle="--"
        )

    ax.axvline(
        initial_investment,
        color="black",
        linewidth=2,
        label="Initial Investment"
    )

    ax.set_title(
        "Monte Carlo Distribution of Final Values"
    )

    ax.set_xlabel(
        "Final Portfolio Value (£)"
    )

    ax.set_ylabel(
        "Number of Simulations"
    )

    ax.legend()

    ax.grid(alpha=0.2)

    st.pyplot(fig)

    plt.close(fig)


    # --------------------------------------------------------
    # CUMULATIVE DISTRIBUTION
    # --------------------------------------------------------

    st.subheader(
        "Probability Distribution"
    )

    fig, ax = plt.subplots(
        figsize=(12, 6)
    )

    for result in results:

        sorted_values = np.sort(
            result.final_values
        )

        probabilities = (
            np.arange(
                1,
                len(sorted_values) + 1
            )
            / len(sorted_values)
        )

        ax.plot(
            sorted_values,
            probabilities,
            label=result.name
        )

    ax.axvline(
        initial_investment,
        color="black",
        linestyle="--",
        label="Initial Investment"
    )

    ax.set_xlabel(
        "Final Portfolio Value (£)"
    )

    ax.set_ylabel(
        "Cumulative Probability"
    )

    ax.set_title(
        "Cumulative Distribution of Outcomes"
    )

    ax.legend()

    ax.grid(alpha=0.2)

    st.pyplot(fig)

    plt.close(fig)


    # --------------------------------------------------------
    # SIMULATED PATHS
    # --------------------------------------------------------

    st.subheader(
        "Example Simulated Portfolio Paths"
    )

    selected_result_name = st.selectbox(
        "Select portfolio",
        [
            result.name
            for result in results
        ]
    )

    selected_result = next(
        result
        for result in results
        if result.name == selected_result_name
    )

    # Recreate a smaller sample of paths for display.
    display_simulations = min(
        100,
        simulations
    )

    if simulation_method == "Monte Carlo - Normal":

        _, paths, _ = monte_carlo_simulation(
            initial_investment=initial_investment,
            weights=selected_result.weights,
            returns=returns,
            years=years,
            simulations=display_simulations,
            random_seed=random_seed,
            tax_rate=tax_rate
        )

    else:

        _, paths, _ = bootstrap_simulation(
            initial_investment=initial_investment,
            weights=selected_result.weights,
            returns=returns,
            years=years,
            simulations=display_simulations,
            random_seed=random_seed,
            tax_rate=tax_rate
        )

    fig, ax = plt.subplots(
        figsize=(12, 6)
    )

    x = np.arange(
        paths.shape[1]
    ) / TRADING_DAYS

    for i in range(
        min(50, paths.shape[0])
    ):

        ax.plot(
            x,
            paths[i],
            alpha=0.15,
            color="blue"
        )

    median_path = np.median(
        paths,
        axis=0
    )

    ax.plot(
        x,
        median_path,
        color="red",
        linewidth=2,
        label="Median Simulation"
    )

    ax.axhline(
        initial_investment,
        color="black",
        linestyle="--",
        label="Initial Investment"
    )

    ax.set_xlabel(
        "Years"
    )

    ax.set_ylabel(
        "Portfolio Value (£)"
    )

    ax.set_title(
        f"Simulated Portfolio Paths - "
        f"{selected_result_name}"
    )

    ax.legend()

    ax.grid(alpha=0.2)

    st.pyplot(fig)

    plt.close(fig)


    # --------------------------------------------------------
    # BOX PLOT
    # --------------------------------------------------------

    st.subheader(
        "Portfolio Outcome Comparison"
    )

    fig, ax = plt.subplots(
        figsize=(12, 6)
    )

    values = [
        result.final_values
        for result in results
    ]

    labels = [
        result.name
        for result in results
    ]

    ax.boxplot(
        values,
        labels=labels,
        showfliers=False
    )

    ax.axhline(
        initial_investment,
        color="red",
        linestyle="--",
        label="Initial Investment"
    )

    ax.set_ylabel(
        "Final Portfolio Value (£)"
    )

    ax.set_title(
        "Distribution of Simulated Final Values"
    )

    ax.legend()

    ax.grid(alpha=0.2)

    st.pyplot(fig)

    plt.close(fig)


    # --------------------------------------------------------
    # RISK / RETURN GRAPH
    # --------------------------------------------------------

    st.subheader(
        "Risk vs Expected Return"
    )

    fig, ax = plt.subplots(
        figsize=(10, 7)
    )

    for result in results:

        ax.scatter(
            result.volatility,
            result.expected_return,
            s=150
        )

        ax.annotate(
            result.name,
            (
                result.volatility,
                result.expected_return
            ),
            xytext=(5, 5),
            textcoords="offset points"
        )

    ax.set_xlabel(
        "Volatility"
    )

    ax.set_ylabel(
        "Expected Annual Return"
    )

    ax.set_title(
        "Portfolio Risk vs Expected Return"
    )

    ax.xaxis.set_major_formatter(
        plt.FuncFormatter(
            lambda x, _: f"{x:.0%}"
        )
    )

    ax.yaxis.set_major_formatter(
        plt.FuncFormatter(
            lambda x, _: f"{x:.0%}"
        )
    )

    ax.grid(alpha=0.2)

    st.pyplot(fig)

    plt.close(fig)


    # --------------------------------------------------------
    # DETAILED METRICS
    # --------------------------------------------------------

    st.subheader(
        "Detailed Risk Analysis"
    )

    selected_detail = st.selectbox(
        "Portfolio for detailed analysis",
        [
            result.name
            for result in results
        ],
        key="detail_portfolio"
    )

    detail = next(
        result
        for result in results
        if result.name == selected_detail
    )

    detail_columns = st.columns(4)

    with detail_columns[0]:

        st.metric(
            "Expected Final Value",
            format_currency(
                detail.expected_final_value
            )
        )

        st.metric(
            "Median",
            format_currency(
                detail.median_value
            )
        )

        st.metric(
            "Probability of Loss",
            format_percentage(
                detail.probability_of_loss
            )
        )

    with detail_columns[1]:

        st.metric(
            "Expected Annual Return",
            format_percentage(
                detail.expected_return
            )
        )

        st.metric(
            "Volatility",
            format_percentage(
                detail.volatility
            )
        )

        st.metric(
            "Sharpe Ratio",
            f"{detail.sharpe_ratio:.2f}"
        )

    with detail_columns[2]:

        st.metric(
            "5th Percentile",
            format_currency(
                detail.percentile_5
            )
        )

        st.metric(
            "25th Percentile",
            format_currency(
                detail.percentile_25
            )
        )

        st.metric(
            "75th Percentile",
            format_currency(
                detail.percentile_75
            )
        )

    with detail_columns[3]:

        st.metric(
            "95th Percentile",
            format_currency(
                detail.percentile_95
            )
        )

        st.metric(
            "VaR 95%",
            format_currency(
                detail.var_95
            )
        )

        st.metric(
            "Expected Shortfall",
            format_currency(
                detail.expected_shortfall_95
            )
        )

    st.metric(
        "Average Maximum Drawdown",
        format_percentage(
            detail.maximum_drawdown
        )
    )


    # --------------------------------------------------------
    # CONVERGENCE ANALYSIS
    # --------------------------------------------------------

    st.header("7. Monte Carlo Convergence Analysis")

    st.write(
        """
        This section investigates whether increasing the number of
        simulations causes the estimated expected value to become more
        stable. This can be used to justify the chosen number of
        simulations in the project.
        """
    )

    convergence_steps = [
        1_000,
        2_500,
        5_000,
        10_000,
        25_000
    ]

    convergence_steps = [
        x for x in convergence_steps
        if x <= simulations
    ]

    if len(convergence_steps) == 0:

        convergence_steps = [simulations]

    convergence_name = st.selectbox(
        "Portfolio for convergence analysis",
        [
            result.name
            for result in results
        ],
        key="convergence_portfolio"
    )

    convergence_result = next(
        result
        for result in results
        if result.name == convergence_name
    )

    convergence_rows = []

    for number in convergence_steps:

        if simulation_method == "Monte Carlo - Normal":

            final_values, paths, _ = (
                monte_carlo_simulation(
                    initial_investment,
                    convergence_result.weights,
                    returns,
                    years,
                    number,
                    random_seed,
                    tax_rate
                )
            )

        else:

            final_values, paths, _ = (
                bootstrap_simulation(
                    initial_investment,
                    convergence_result.weights,
                    returns,
                    years,
                    number,
                    random_seed,
                    tax_rate
                )
            )

        convergence_rows.append({
            "Simulations": number,
            "Mean Final Value":
                np.mean(final_values),
            "Median Final Value":
                np.median(final_values),
            "Probability of Loss":
                np.mean(
                    final_values
                    < initial_investment
                )
        })

    convergence_df = pd.DataFrame(
        convergence_rows
    )

    convergence_display = convergence_df.copy()

    convergence_display[
        "Mean Final Value"
    ] = convergence_display[
        "Mean Final Value"
    ].map(format_currency)

    convergence_display[
        "Median Final Value"
    ] = convergence_display[
        "Median Final Value"
    ].map(format_currency)

    convergence_display[
        "Probability of Loss"
    ] = (
        convergence_display[
            "Probability of Loss"
        ] * 100
    ).round(2).astype(str) + "%"

    st.dataframe(
        convergence_display,
        use_container_width=True,
        hide_index=True
    )

    fig, ax = plt.subplots(
        figsize=(10, 5)
    )

    ax.plot(
        convergence_df["Simulations"],
        convergence_df["Mean Final Value"],
        marker="o"
    )

    ax.set_xlabel(
        "Number of Simulations"
    )

    ax.set_ylabel(
        "Mean Final Value (£)"
    )

    ax.set_title(
        "Monte Carlo Convergence"
    )

    ax.grid(alpha=0.2)

    st.pyplot(fig)

    plt.close(fig)


    # --------------------------------------------------------
    # EXPORT
    # --------------------------------------------------------

    st.header("8. Export Results")

    export_df = summary_df.copy()

    csv_data = export_df.to_csv(
        index=False
    ).encode("utf-8")

    st.download_button(
        label="Download Simulation Results CSV",
        data=csv_data,
        file_name="portfolio_simulation_results.csv",
        mime="text/csv"
    )


# ============================================================
# EDUCATIONAL INFORMATION
# ============================================================

st.header("9. How the Model Works")

with st.expander(
    "Monte Carlo simulation"
):

    st.write(
        """
        Monte Carlo simulation repeatedly generates possible investment
        outcomes using statistical characteristics of historical returns.

        Instead of calculating one future value, the system produces
        thousands of possible final portfolio values.
        """
    )


with st.expander(
    "Historical return calculation"
):

    st.write(
        """
        For consecutive prices P(t) and P(t-1), the percentage return is:

            r(t) = P(t) / P(t-1) - 1

        These historical returns are used to estimate average return,
        volatility and correlations between assets.
        """
    )


with st.expander(
    "Portfolio return"
):

    st.write(
        """
        A portfolio return is calculated from the weighted returns of
        its assets:

            R_p = w1 R1 + w2 R2 + ... + wn Rn

        where each w represents the proportion invested in an asset.
        """
    )


with st.expander(
    "Why correlation matters"
):

    st.write(
        """
        Two assets do not necessarily move in the same direction.

        Correlation allows the simulation to model relationships between
        assets. This is important because diversification can change
        portfolio volatility even when the individual assets remain
        unchanged.
        """
    )


with st.expander(
    "Limitations"
):

    st.warning(
        """
        Historical financial data cannot guarantee future performance.

        The normal-distribution Monte Carlo model also assumes that the
        statistical characteristics of historical returns provide a
        reasonable approximation of future behaviour.

        Real financial markets can experience crashes, structural
        changes, liquidity problems, unusual correlations and extreme
        events that may not be represented accurately by the model.

        The results are therefore simulated scenarios rather than
        predictions or investment guarantees.
        """
    )


# ============================================================
# FOOTER
# ============================================================

st.markdown("---")

st.caption(
    "Educational portfolio simulation system. "
    "Not financial advice."
)
app.py
