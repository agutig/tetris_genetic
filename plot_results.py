import pandas as pd
import matplotlib.pyplot as plt
import os
import numpy as np

def abbreviate_param(name):
    """
    Create an abbreviation from a parameter name by taking the first letter of each
    underscore-separated segment. E.g., 'pop_size' -> 'ps', 'inertia_weight' -> 'iw'.
    """
    parts = name.split('_')
    return ''.join(part[0] for part in parts)

def format_value(val):
    """
    If val > 1, convert to integer string; otherwise, keep as float string.
    E.g. 100.0 -> '100', 0.2 -> '0.2'.
    """
    try:
        num = float(val)
        if num > 1:
            return str(int(round(num)))
        else:
            return str(num)
    except:
        return str(val)

def generate_plots(file_path, output_dir, max_examples=10):
    """
    Load a CSV file where the following metric columns are guaranteed:
      - turns_played
      - final_score
      - elapsed_time

    Any other columns are treated as parameter columns (e.g., pop_size, swarm_size, inertia_weight, etc.).

    Generates and saves in output_dir the following plots:
      1. Grouped bar chart by configuration (all parameter columns), showing three metrics:
         - Final Score
         - Turns Played
         - Time (s)
      Each bar’s height is normalized by the maximum of its metric among the shown examples,
      but the true (original) value is displayed on top of each bar. If there are more than
      `max_examples` configurations, only the top `max_examples` by final_score are shown.
      2. Bar chart of average final score for each value of every parameter.
      Parameter names are abbreviated by their initials, and values >1 are shown as integers.
      Configuration labels use newline separators and are drawn horizontally.
    """
    df = pd.read_csv(file_path)
    metrics = ['final_score', 'turns_played', 'elapsed_time']
    for m in metrics:
        if m not in df.columns:
            raise ValueError(f"Expected metric column '{m}' not found in the CSV.")
    param_cols = [col for col in df.columns if col not in metrics]
    if not param_cols:
        raise ValueError("No parameter columns detected. The CSV should contain columns besides the metrics.")

    param_abbrev = {col: abbreviate_param(col) for col in param_cols}

    # Build 'config' with newline separators between param=value pairs
    df['config'] = df.apply(
        lambda row: "\n".join(
            f"{param_abbrev[col]}={format_value(row[col])}"
            for col in param_cols
        ),
        axis=1
    )

    # Select top max_examples by final_score if needed
    if len(df) > max_examples:
        df_plot = df.sort_values(by='final_score', ascending=False).head(max_examples).copy()
    else:
        df_plot = df.copy()

    # Compute normalization factors on the selected rows
    max_score = df_plot['final_score'].max()
    max_turns = df_plot['turns_played'].max()
    max_time  = df_plot['elapsed_time'].max()

    df_plot['final_score_norm'] = df_plot['final_score'] / max_score if max_score != 0 else 0
    df_plot['turns_played_norm'] = df_plot['turns_played'] / max_turns if max_turns != 0 else 0
    df_plot['elapsed_time_norm']  = df_plot['elapsed_time'] / max_time  if max_time  != 0 else 0

    n_plot = len(df_plot)
    x = np.arange(n_plot)
    width = 0.25

    os.makedirs(output_dir, exist_ok=True)

    # 1. Grouped bar chart with normalized heights but true values on top
    fig, ax = plt.subplots(figsize=(max(12, n_plot * 0.5), 7))
    bars_score = ax.bar(x - width, df_plot['final_score_norm'], width, label='Final Score')
    bars_turns = ax.bar(x,         df_plot['turns_played_norm'], width, label='Turns Played')
    bars_time  = ax.bar(x + width, df_plot['elapsed_time_norm'], width, label='Time (s)')

    # Labels and title
    abbrev_list = [param_abbrev[col] for col in param_cols]
    ax.set_xlabel('Configuration (' + ", ".join(abbrev_list) + ')')
    ax.set_ylabel('Normalized Value (0–1)')
    ax.set_title(f'Metrics by Configuration (top {n_plot} shown)')
    ax.set_xticks(x)
    # Use horizontal orientation and allow newline in labels
    ax.set_xticklabels(df_plot['config'], rotation=0, fontsize=8)
    ax.legend()

    def autolabel(bars, true_values, force_int=False):
        for bar, true_val in zip(bars, true_values):
            if force_int or (isinstance(true_val, (int, float)) and float(true_val) > 1):
                label = str(int(round(true_val)))
            else:
                label = f"{true_val:.2f}"
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height(),
                label,
                ha='center',
                va='bottom',
                fontsize=7
            )

    autolabel(bars_score, df_plot['final_score'].values, force_int=True)
    autolabel(bars_turns, df_plot['turns_played'].values, force_int=True)
    autolabel(bars_time,  df_plot['elapsed_time'].values, force_int=True)

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'grouped_bars_metrics.png'))
    plt.close()

    # 2. Bar chart of average final score by parameter value
    agg_list = []
    for param in param_cols:
        grouped = df.groupby(param)['final_score'].mean().reset_index()
        grouped['param'] = param
        grouped.rename(columns={param: 'value', 'final_score': 'mean_score'}, inplace=True)
        agg_list.append(grouped)
    agg_df = pd.concat(agg_list, ignore_index=True)

    agg_df['param_value'] = agg_df.apply(
        lambda row: f"{param_abbrev[row['param']]}={format_value(row['value'])}",
        axis=1
    )

    plt.figure(figsize=(max(10, len(agg_df) * 0.3), 6))
    plt.bar(agg_df['param_value'], agg_df['mean_score'])
    plt.xlabel('Parameter (abbrev)=Value')
    plt.ylabel('Average Final Score')
    plt.title('Average Final Score by Parameter Value')
    plt.xticks(rotation=0, fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'avg_score_by_param.png'))
    plt.close()

def main():
    # Edit this line to the name of your CSV file
    file_path = 'results_abc.csv'  # Change to your file name
    if not os.path.isfile(file_path):
        print(f"The file '{file_path}' does not exist.")
        return

    base_name = os.path.splitext(os.path.basename(file_path))[0]
    output_dir = f"{base_name}_plots"
    generate_plots(file_path, output_dir)
    print(f"Plots generated in '{output_dir}'")

if __name__ == '__main__':
    main()
