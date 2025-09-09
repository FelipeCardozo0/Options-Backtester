"""
Main strategy visualization class for creating comprehensive charts and plots.
"""

import pandas as pd
import numpy as np
from datetime import datetime
from typing import Dict, List, Optional, Tuple, Any, TYPE_CHECKING

if TYPE_CHECKING:
    import matplotlib.pyplot as plt
    import plotly.graph_objects as go
import logging

# Optional imports - will be imported when needed
plt = None
sns = None
go = None
px = None
make_subplots = None

logger = logging.getLogger(__name__)


class StrategyVisualizer:
    """
    Main visualization class for options trading strategies.
    """

    def __init__(self, style: str = 'seaborn', figsize: Tuple[int, int] = (12, 8)):
        """
        Initialize the strategy visualizer.

        Args:
            style: Matplotlib style to use
            figsize: Default figure size
        """
        self.style = style
        self.figsize = figsize
        self._import_visualization_libraries()

    def _import_visualization_libraries(self):
        """Import visualization libraries when needed."""
        global plt, sns, go, px, make_subplots

        try:
            import matplotlib.pyplot as plt
            import seaborn as sns
            self.color_palette = sns.color_palette("Set2", 10)

            # Set style
            if self.style in plt.style.available:
                plt.style.use(self.style)

            # Configure seaborn
            sns.set_palette(self.color_palette)

        except ImportError as e:
            logger.warning(f"Matplotlib/Seaborn not available: {e}")
            self.color_palette = ['blue', 'red', 'green', 'orange', 'purple']

        try:
            import plotly.graph_objects as go
            import plotly.express as px
            from plotly.subplots import make_subplots
        except ImportError as e:
            logger.warning(f"Plotly not available: {e}")

    def plot_strategy_performance(
        self,
        results: Dict[str, Any],
        benchmark_data: pd.DataFrame = None,
        save_path: str = None
    ) -> Any:
        """
        Create comprehensive performance plot for a strategy.

        Args:
            results: Backtest results dictionary
            benchmark_data: Benchmark data for comparison
            save_path: Path to save the plot

        Returns:
            Matplotlib figure
        """
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        fig.suptitle(f"Strategy Performance: {results['strategy_name']} on {results['symbol']}",
                     fontsize=16, fontweight='bold')

        try:
            # 1. Portfolio Value Over Time
            portfolio_values = results['portfolio_values']
            if not portfolio_values.empty:
                axes[0, 0].plot(portfolio_values['date'], portfolio_values['value'],
                                linewidth=2, label='Portfolio Value')

                if benchmark_data is not None and not benchmark_data.empty:
                    # Normalize benchmark to same starting value
                    initial_value = portfolio_values['value'].iloc[0]
                    benchmark_normalized = benchmark_data['Close'] / \
                        benchmark_data['Close'].iloc[0] * initial_value
                    axes[0, 0].plot(benchmark_data.index, benchmark_normalized,
                                    linewidth=2, alpha=0.7, label='Benchmark', linestyle='--')

                axes[0, 0].set_title('Portfolio Value Over Time')
                axes[0, 0].set_xlabel('Date')
                axes[0, 0].set_ylabel('Portfolio Value ($)')
                axes[0, 0].legend()
                axes[0, 0].grid(True, alpha=0.3)

            # 2. Drawdown Chart
            daily_metrics = results.get('daily_metrics', pd.DataFrame())
            if not daily_metrics.empty:
                portfolio_values_series = daily_metrics.set_index('date')[
                    'portfolio_value']
                returns = portfolio_values_series.pct_change().dropna()

                if not returns.empty:
                    cumulative = (1 + returns).cumprod()
                    running_max = cumulative.expanding().max()
                    drawdown = (cumulative - running_max) / running_max

                    axes[0, 1].fill_between(returns.index, 0, drawdown * 100,
                                            alpha=0.7, color='red', label='Drawdown')
                    axes[0, 1].set_title('Drawdown Over Time')
                    axes[0, 1].set_xlabel('Date')
                    axes[0, 1].set_ylabel('Drawdown (%)')
                    axes[0, 1].legend()
                    axes[0, 1].grid(True, alpha=0.3)

            # 3. Monthly Returns Heatmap
            if not daily_metrics.empty:
                monthly_returns = self._calculate_monthly_returns(
                    daily_metrics)
                if not monthly_returns.empty:
                    pivot_returns = monthly_returns.pivot_table(
                        index='year', columns='month', values='return', aggfunc='sum'
                    )

                    sns.heatmap(pivot_returns * 100, annot=True, fmt='.1f',
                                cmap='RdYlGn', center=0, ax=axes[1, 0],
                                cbar_kws={'label': 'Monthly Return (%)'})
                    axes[1, 0].set_title('Monthly Returns Heatmap')

            # 4. Performance Metrics Bar Chart
            metrics = results.get('performance_metrics', {})
            if metrics:
                metric_names = ['win_rate', 'profit_factor',
                                'sharpe_ratio', 'max_drawdown']
                metric_values = [metrics.get(name, 0) for name in metric_names]
                metric_labels = [
                    'Win Rate (%)', 'Profit Factor', 'Sharpe Ratio', 'Max Drawdown (%)']

                # Normalize values for better visualization
                normalized_values = []
                for i, (name, value) in enumerate(zip(metric_names, metric_values)):
                    if name == 'win_rate':
                        # Already in percentage
                        normalized_values.append(value)
                    elif name == 'max_drawdown':
                        # Convert to percentage
                        normalized_values.append(value * 100)
                    else:
                        normalized_values.append(value)

                bars = axes[1, 1].bar(metric_labels, normalized_values,
                                      color=self.color_palette[:len(metric_names)])
                axes[1, 1].set_title('Key Performance Metrics')
                axes[1, 1].set_ylabel('Value')

                # Add value labels on bars
                for bar, value in zip(bars, normalized_values):
                    height = bar.get_height()
                    axes[1, 1].text(bar.get_x() + bar.get_width()/2., height,
                                    f'{value:.2f}', ha='center', va='bottom')

            plt.tight_layout()

            if save_path:
                plt.savefig(save_path, dpi=300, bbox_inches='tight')
                logger.info(f"Performance plot saved to {save_path}")

            return fig

        except Exception as e:
            logger.error(f"Error creating performance plot: {e}")
            return fig

    def plot_trade_analysis(
        self,
        trades_df: pd.DataFrame,
        save_path: str = None
    ) -> Any:
        """
        Create trade analysis plots.

        Args:
            trades_df: DataFrame with trade data
            save_path: Path to save the plot

        Returns:
            Matplotlib figure
        """
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        fig.suptitle('Trade Analysis', fontsize=16, fontweight='bold')

        try:
            if trades_df.empty or 'pnl' not in trades_df.columns:
                fig.text(0.5, 0.5, 'No trade data available',
                         ha='center', va='center', fontsize=20)
                return fig

            # 1. P&L Distribution
            pnl_data = trades_df['pnl'].dropna()
            if not pnl_data.empty:
                axes[0, 0].hist(pnl_data, bins=30,
                                alpha=0.7, edgecolor='black')
                axes[0, 0].axvline(0, color='red', linestyle='--',
                                   alpha=0.7, label='Break-even')
                axes[0, 0].axvline(pnl_data.mean(), color='green', linestyle='-',
                                   alpha=0.7, label=f'Mean: ${pnl_data.mean():.2f}')
                axes[0, 0].set_title('P&L Distribution')
                axes[0, 0].set_xlabel('P&L ($)')
                axes[0, 0].set_ylabel('Frequency')
                axes[0, 0].legend()
                axes[0, 0].grid(True, alpha=0.3)

            # 2. Cumulative P&L
            if not pnl_data.empty:
                cumulative_pnl = pnl_data.cumsum()
                axes[0, 1].plot(range(len(cumulative_pnl)), cumulative_pnl,
                                linewidth=2, marker='o', markersize=3)
                axes[0, 1].axhline(0, color='red', linestyle='--', alpha=0.7)
                axes[0, 1].set_title('Cumulative P&L')
                axes[0, 1].set_xlabel('Trade Number')
                axes[0, 1].set_ylabel('Cumulative P&L ($)')
                axes[0, 1].grid(True, alpha=0.3)

            # 3. Win/Loss Analysis
            if not pnl_data.empty:
                wins = pnl_data[pnl_data > 0]
                losses = pnl_data[pnl_data < 0]

                win_loss_data = [len(wins), len(losses)]
                win_loss_labels = ['Wins', 'Losses']

                wedges, texts, autotexts = axes[1, 0].pie(win_loss_data, labels=win_loss_labels,
                                                          autopct='%1.1f%%', startangle=90,
                                                          colors=['green', 'red'])
                axes[1, 0].set_title('Win/Loss Distribution')

            # 4. Trade Duration Analysis (if available)
            if 'entry_date' in trades_df.columns and 'exit_date' in trades_df.columns:
                duration_data = (pd.to_datetime(trades_df['exit_date']) -
                                 pd.to_datetime(trades_df['entry_date'])).dt.days
                duration_data = duration_data.dropna()

                if not duration_data.empty:
                    axes[1, 1].hist(duration_data, bins=20,
                                    alpha=0.7, edgecolor='black')
                    axes[1, 1].axvline(duration_data.mean(), color='red', linestyle='--',
                                       alpha=0.7, label=f'Mean: {duration_data.mean():.1f} days')
                    axes[1, 1].set_title('Trade Duration Distribution')
                    axes[1, 1].set_xlabel('Duration (Days)')
                    axes[1, 1].set_ylabel('Frequency')
                    axes[1, 1].legend()
                    axes[1, 1].grid(True, alpha=0.3)
            else:
                axes[1, 1].text(0.5, 0.5, 'Duration data not available',
                                ha='center', va='center', transform=axes[1, 1].transAxes)

            plt.tight_layout()

            if save_path:
                plt.savefig(save_path, dpi=300, bbox_inches='tight')
                logger.info(f"Trade analysis plot saved to {save_path}")

            return fig

        except Exception as e:
            logger.error(f"Error creating trade analysis plot: {e}")
            return fig

    def plot_strategy_comparison(
        self,
        results_dict: Dict[str, Dict[str, Any]],
        metrics: List[str] = None,
        save_path: str = None
    ) -> Any:
        """
        Compare multiple strategies across key metrics.

        Args:
            results_dict: Dictionary of strategy results
            metrics: List of metrics to compare
            save_path: Path to save the plot

        Returns:
            Matplotlib figure
        """
        if metrics is None:
            metrics = ['total_return', 'sharpe_ratio',
                       'max_drawdown', 'win_rate']

        # Prepare data for comparison
        comparison_data = []
        for strategy_name, results in results_dict.items():
            if 'error' in results:
                continue

            perf_metrics = results.get('performance_metrics', {})
            row = {'strategy': strategy_name}

            for metric in metrics:
                if metric == 'total_return':
                    # Convert to percentage
                    row[metric] = results.get('total_return', 0) * 100
                else:
                    row[metric] = perf_metrics.get(metric, 0)
                    if metric == 'max_drawdown':
                        row[metric] *= 100  # Convert to percentage

            comparison_data.append(row)

        if not comparison_data:
            fig, ax = plt.subplots(figsize=self.figsize)
            ax.text(0.5, 0.5, 'No valid strategy results for comparison',
                    ha='center', va='center', fontsize=20)
            return fig

        comparison_df = pd.DataFrame(comparison_data)

        # Create subplots
        n_metrics = len(metrics)
        n_cols = 2
        n_rows = (n_metrics + n_cols - 1) // n_cols

        fig, axes = plt.subplots(n_rows, n_cols, figsize=(16, 6 * n_rows))
        fig.suptitle('Strategy Comparison', fontsize=16, fontweight='bold')

        if n_rows == 1:
            axes = [axes] if n_cols == 1 else axes
        else:
            axes = axes.flatten()

        try:
            for i, metric in enumerate(metrics):
                ax = axes[i]

                # Create bar plot
                bars = ax.bar(comparison_df['strategy'], comparison_df[metric],
                              color=self.color_palette[i % len(self.color_palette)])

                # Customize plot
                ax.set_title(f'{metric.replace("_", " ").title()}')
                ax.set_ylabel('Value')
                ax.tick_params(axis='x', rotation=45)

                # Add value labels on bars
                for bar, value in zip(bars, comparison_df[metric]):
                    height = bar.get_height()
                    ax.text(bar.get_x() + bar.get_width()/2., height,
                            f'{value:.2f}', ha='center', va='bottom')

                ax.grid(True, alpha=0.3)

            # Hide unused subplots
            for i in range(len(metrics), len(axes)):
                axes[i].set_visible(False)

            plt.tight_layout()

            if save_path:
                plt.savefig(save_path, dpi=300, bbox_inches='tight')
                logger.info(f"Strategy comparison plot saved to {save_path}")

            return fig

        except Exception as e:
            logger.error(f"Error creating strategy comparison plot: {e}")
            return fig

    def create_interactive_dashboard(
        self,
        results: Dict[str, Any],
        save_path: str = None
    ) -> Any:
        """
        Create interactive Plotly dashboard.

        Args:
            results: Backtest results
            save_path: Path to save HTML file

        Returns:
            Plotly figure
        """
        try:
            # Create subplots
            fig = make_subplots(
                rows=2, cols=2,
                subplot_titles=('Portfolio Value', 'Drawdown',
                                'Monthly Returns', 'Trade P&L'),
                specs=[[{"secondary_y": False}, {"secondary_y": False}],
                       [{"type": "heatmap"}, {"secondary_y": False}]]
            )

            # Portfolio value chart
            portfolio_values = results.get('portfolio_values', pd.DataFrame())
            if not portfolio_values.empty:
                fig.add_trace(
                    go.Scatter(
                        x=portfolio_values['date'],
                        y=portfolio_values['value'],
                        mode='lines',
                        name='Portfolio Value',
                        line=dict(width=2)
                    ),
                    row=1, col=1
                )

            # Drawdown chart
            daily_metrics = results.get('daily_metrics', pd.DataFrame())
            if not daily_metrics.empty:
                portfolio_values_series = daily_metrics.set_index('date')[
                    'portfolio_value']
                returns = portfolio_values_series.pct_change().dropna()

                if not returns.empty:
                    cumulative = (1 + returns).cumprod()
                    running_max = cumulative.expanding().max()
                    drawdown = (cumulative - running_max) / running_max * 100

                    fig.add_trace(
                        go.Scatter(
                            x=returns.index,
                            y=drawdown,
                            mode='lines',
                            name='Drawdown',
                            fill='tonexty',
                            line=dict(color='red')
                        ),
                        row=1, col=2
                    )

            # Monthly returns heatmap
            if not daily_metrics.empty:
                monthly_returns = self._calculate_monthly_returns(
                    daily_metrics)
                if not monthly_returns.empty:
                    pivot_returns = monthly_returns.pivot_table(
                        index='year', columns='month', values='return', aggfunc='sum'
                    ) * 100

                    fig.add_trace(
                        go.Heatmap(
                            z=pivot_returns.values,
                            x=pivot_returns.columns,
                            y=pivot_returns.index,
                            colorscale='RdYlGn',
                            zmid=0,
                            name='Monthly Returns'
                        ),
                        row=2, col=1
                    )

            # Trade P&L
            all_trades = results.get('all_trades', pd.DataFrame())
            if not all_trades.empty and 'pnl' in all_trades.columns:
                pnl_data = all_trades['pnl'].dropna()
                cumulative_pnl = pnl_data.cumsum()

                fig.add_trace(
                    go.Scatter(
                        x=list(range(len(cumulative_pnl))),
                        y=cumulative_pnl,
                        mode='lines+markers',
                        name='Cumulative P&L',
                        line=dict(width=2),
                        marker=dict(size=4)
                    ),
                    row=2, col=2
                )

            # Update layout
            fig.update_layout(
                title=f"Interactive Dashboard: {results.get('strategy_name', 'Strategy')}",
                showlegend=True,
                height=800
            )

            if save_path:
                fig.write_html(save_path)
                logger.info(f"Interactive dashboard saved to {save_path}")

            return fig

        except Exception as e:
            logger.error(f"Error creating interactive dashboard: {e}")
            return go.Figure()

    def _calculate_monthly_returns(self, daily_metrics: pd.DataFrame) -> pd.DataFrame:
        """Calculate monthly returns from daily metrics."""
        try:
            daily_metrics = daily_metrics.copy()
            daily_metrics['date'] = pd.to_datetime(daily_metrics['date'])
            daily_metrics = daily_metrics.set_index('date')

            # Calculate daily returns
            daily_returns = daily_metrics['portfolio_value'].pct_change(
            ).dropna()

            # Group by month and calculate monthly returns
            monthly_data = []
            for date, return_val in daily_returns.items():
                monthly_data.append({
                    'year': date.year,
                    'month': date.month,
                    'return': return_val,
                    'date': date
                })

            return pd.DataFrame(monthly_data)

        except Exception as e:
            logger.warning(f"Error calculating monthly returns: {e}")
            return pd.DataFrame()

    def save_all_plots(
        self,
        results: Dict[str, Any],
        output_dir: str = "plots",
        formats: List[str] = None
    ):
        """
        Save all plots for a strategy result.

        Args:
            results: Backtest results
            output_dir: Output directory
            formats: List of formats to save ('png', 'pdf', 'html')
        """
        import os

        if formats is None:
            formats = ['png']

        # Create output directory
        os.makedirs(output_dir, exist_ok=True)

        strategy_name = results.get('strategy_name', 'strategy')
        symbol = results.get('symbol', 'symbol')
        base_filename = f"{strategy_name}_{symbol}"

        try:
            # Performance plot
            for fmt in formats:
                if fmt in ['png', 'pdf']:
                    perf_fig = self.plot_strategy_performance(results)
                    perf_path = os.path.join(
                        output_dir, f"{base_filename}_performance.{fmt}")
                    perf_fig.savefig(perf_path, dpi=300, bbox_inches='tight')
                    plt.close(perf_fig)

            # Trade analysis plot
            all_trades = results.get('all_trades', pd.DataFrame())
            if not all_trades.empty:
                for fmt in formats:
                    if fmt in ['png', 'pdf']:
                        trade_fig = self.plot_trade_analysis(all_trades)
                        trade_path = os.path.join(
                            output_dir, f"{base_filename}_trades.{fmt}")
                        trade_fig.savefig(trade_path, dpi=300,
                                          bbox_inches='tight')
                        plt.close(trade_fig)

            # Interactive dashboard
            if 'html' in formats:
                dashboard_path = os.path.join(
                    output_dir, f"{base_filename}_dashboard.html")
                self.create_interactive_dashboard(results, dashboard_path)

            logger.info(f"All plots saved to {output_dir}")

        except Exception as e:
            logger.error(f"Error saving plots: {e}")
