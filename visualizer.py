"""
異常検知結果の可視化モジュール

2種類の図を生成する：
  1. センサー別時系列グラフ  : 正常/異常を色で分け、3σしきい値を破線で表示
  2. 手法比較グラフ          : Isolation Forest と 3σ法の検知結果を並べて比較
"""

import logging
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import pandas as pd
from pathlib import Path
from logger_config import get_logger

logger = get_logger(__name__)

# センサーごとの表示設定
SENSOR_LABELS: dict[str, dict] = {
    'temperature': {'label': '温度 (℃)',   'color': '#e74c3c'},
    'pressure':    {'label': '圧力 (MPa)', 'color': '#3498db'},
    'vibration':   {'label': '振動 (mm/s)', 'color': '#2ecc71'},
}

# Windows: Meiryo / Mac: Hiragino Sans / Linux: IPAGothic の優先順で日本語フォントを設定
plt.rcParams['font.family'] = ['Meiryo', 'Hiragino Sans', 'IPAGothic', 'sans-serif']


def plot_sensor_timeseries(
    df: pd.DataFrame,
    thresholds: dict[str, dict],
    output_path: str = 'output/sensor_timeseries.png'
) -> None:
    """センサー別の時系列グラフを生成する。

    正常点は薄いグレー、異常点は赤でプロットする。
    3σのしきい値を水平破線で表示する。

    Args:
        df: 検知結果付きの DataFrame（if_pred / sigma_pred カラムが必要）
        thresholds: 3σしきい値の辞書
        output_path: 保存先パス
    """
    sensors = list(SENSOR_LABELS.keys())
    fig, axes = plt.subplots(len(sensors), 1, figsize=(14, 9), sharex=True)
    fig.suptitle('工程センサーデータ 異常検知結果', fontsize=14, fontweight='bold', y=0.98)

    for ax, sensor in zip(axes, sensors):
        cfg   = SENSOR_LABELS[sensor]
        x     = df['timestamp']
        y     = df[sensor]
        # 両手法が一致した点を「確実な異常」として赤でプロット
        mask_both  = df['both_pred'] == 1
        mask_if    = (df['if_pred'] == 1) & (df['sigma_pred'] == 0)
        mask_sigma = (df['sigma_pred'] == 1) & (df['if_pred'] == 0)
        mask_normal = df['both_pred'] == 0

        ax.plot(x[mask_normal], y[mask_normal], '.', color='#cccccc', markersize=2, label='正常')
        ax.plot(x[mask_if],     y[mask_if],     '.', color='#f39c12', markersize=4, label='IF のみ検知')
        ax.plot(x[mask_sigma],  y[mask_sigma],  '.', color='#9b59b6', markersize=4, label='3σのみ検知')
        ax.plot(x[mask_both],   y[mask_both],   'o', color='#e74c3c', markersize=5, label='両手法で検知', zorder=5)

        # 3σしきい値の破線
        t = thresholds[sensor]
        ax.axhline(t['upper'], color=cfg['color'], linestyle='--', linewidth=0.8, alpha=0.7, label='+3σ')
        ax.axhline(t['lower'], color=cfg['color'], linestyle='--', linewidth=0.8, alpha=0.7, label='-3σ')

        ax.set_ylabel(cfg['label'], fontsize=9)
        ax.legend(loc='upper right', fontsize=7, ncol=3)
        ax.grid(axis='y', alpha=0.3)

    # X軸は時刻フォーマット
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter('%H:%M'))
    axes[-1].set_xlabel('時刻', fontsize=9)
    fig.autofmt_xdate(rotation=30)

    _save_figure(fig, output_path)


def plot_comparison(
    df: pd.DataFrame,
    output_path: str = 'output/comparison.png'
) -> None:
    """Isolation Forest と 3σ法の検知結果を横並びで比較する図を生成する。

    異常スコア（IF）と予測ラベル（両手法）を時系列で見せることで
    「どこで差があるか」を直感的に確認できる。

    Args:
        df: 検知結果付きの DataFrame
        output_path: 保存先パス
    """
    fig, axes = plt.subplots(3, 1, figsize=(14, 8), sharex=True)
    fig.suptitle('手法別 異常検知結果の比較', fontsize=13, fontweight='bold', y=0.98)
    x = df['timestamp']

    # ── ① 異常スコア（Isolation Forest）──
    axes[0].fill_between(x, df['if_score'], alpha=0.6, color='#e74c3c', label='異常スコア (IF)')
    axes[0].set_ylabel('異常スコア', fontsize=9)
    axes[0].legend(loc='upper right', fontsize=8)
    axes[0].grid(axis='y', alpha=0.3)

    # ── ② Isolation Forest の予測ラベル ──
    _plot_label_bar(axes[1], x, df['if_pred'], color='#e74c3c', title='Isolation Forest 検知結果')

    # ── ③ 3σ法の予測ラベル ──
    _plot_label_bar(axes[2], x, df['sigma_pred'], color='#3498db', title='3σ法 検知結果')

    # 正解ラベルがあればオーバーレイ表示
    if 'is_anomaly' in df.columns:
        for ax in axes[1:]:
            true_x = x[df['is_anomaly'] == 1]
            ax.vlines(true_x, 0, 1, color='#f39c12', alpha=0.4, linewidth=1, label='正解（実際の異常）')
            ax.legend(loc='upper right', fontsize=8)

    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter('%H:%M'))
    axes[-1].set_xlabel('時刻', fontsize=9)
    fig.autofmt_xdate(rotation=30)

    _save_figure(fig, output_path)


def _plot_label_bar(
    ax: plt.Axes,
    x: pd.Series,
    labels: pd.Series,
    color: str,
    title: str
) -> None:
    """0/1 のラベル系列を棒グラフ的に可視化するヘルパー。

    Args:
        ax: 描画対象の Axes
        x: X軸（timestamp）
        labels: 0/1 のラベル系列
        color: バーの色
        title: Y軸ラベル
    """
    ax.fill_between(x, labels, step='mid', alpha=0.7, color=color, label='異常検知')
    ax.set_ylim(-0.1, 1.3)
    ax.set_yticks([0, 1])
    ax.set_yticklabels(['正常', '異常'], fontsize=8)
    ax.set_ylabel(title, fontsize=8)
    ax.grid(axis='y', alpha=0.3)


def _save_figure(fig: plt.Figure, output_path: str) -> None:
    """図を保存してメモリを解放するヘルパー。

    Args:
        fig: 保存する Figure
        output_path: 保存先パス
    """
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    logger.info(f'図を保存: {output_path}')
