import pandas as pd
import matplotlib.pyplot as plt
import os
import numpy as np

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
            return f"{num:.2f}"
    except:
        return str(val)

def build_config_label(row, param_cols, algo_name):
    """
    Builds a label like:
      "<algo_name>\nparam1=val1\nparam2=val2\n..."
    If a parameter name starts with "num", the "num" prefix is removed
    (e.g. "num_particles" -> "particles").
    """
    parts = [algo_name]
    for col in param_cols:
        display_name = col
        if col.lower().startswith("num"):
            display_name = col[3:]
        parts.append(f"{display_name}={format_value(row[col])}")
    return "\n".join(parts)

def merge_csvs_to_excel(csv_files, output_excel, max_plot=10):
    """
    - csv_files: list of paths to CSV files
    - output_excel: path for the resulting Excel (.xlsx)
    - max_plot: number of top configurations (by final_score) to show in the bar plot

    Each CSV is assumed to have at least these columns:
      - final_score
      - turns_played
      - elapsed_time

    Other columns are treated as "parameter" columns.
    The algorithm name is taken from the CSV filename (without extension).

    This function:
      1) Merges all CSVs into a single DataFrame, adding a "config" column that
         concatenates algorithm name + parameter=value lines (removing "num" prefix).
      2) Creates a grouped bar chart (final_score, turns_played, elapsed_time) 
         for the top `max_plot` configurations by final_score, normalizing each
         metric to [0,1] separately but annotating with the true value on top.
      3) Writes an Excel file with two sheets:
         - "Plot": contains the bar chart image of the top configurations
         - "Data": contains the full merged table with columns [config, final_score, turns_played, elapsed_time]
    """
    df_list = []
    for csv_path in csv_files:
        if not os.path.isfile(csv_path):
            print(f"Warning: '{csv_path}' does not exist. Skipping.")
            continue

        algo_name = os.path.splitext(os.path.basename(csv_path))[0]
        df = pd.read_csv(csv_path)
        for m in ['final_score', 'turns_played', 'elapsed_time']:
            if m not in df.columns:
                raise ValueError(f"Expected column '{m}' not found in '{csv_path}'")

        param_cols = [c for c in df.columns if c not in ['final_score', 'turns_played', 'elapsed_time']]
        if not param_cols:
            raise ValueError(f"No parameter columns found in '{csv_path}'")

        df['config'] = df.apply(lambda row: build_config_label(row, param_cols, algo_name), axis=1)
        df = df[['config', 'final_score', 'turns_played', 'elapsed_time']].copy()
        df_list.append(df)

    if not df_list:
        raise RuntimeError("No valid CSV files were provided.")

    merged = pd.concat(df_list, ignore_index=True)

    # Prepare top configurations for plotting
    df_plot = merged.sort_values(by='final_score', ascending=False).head(max_plot).copy()

    # Compute normalization factors on the selected rows
    max_score = df_plot['final_score'].max()
    max_turns = df_plot['turns_played'].max()
    max_time  = df_plot['elapsed_time'].max()

    # Avoid division by zero
    df_plot['score_norm'] = df_plot['final_score'] / max_score if max_score != 0 else 0
    df_plot['turns_norm'] = df_plot['turns_played'] / max_turns if max_turns != 0 else 0
    df_plot['time_norm']  = df_plot['elapsed_time'] / max_time  if max_time  != 0 else 0

    # Prepare data for grouped bar chart
    n_plot = len(df_plot)
    x = np.arange(n_plot)
    width = 0.25

    plt.figure(figsize=(max(12, n_plot * 0.5), 6))
    bars_score = plt.bar(x - width, df_plot['score_norm'], width, label='Final Score')
    bars_turns = plt.bar(x,         df_plot['turns_norm'], width, label='Turns Played')
    bars_time  = plt.bar(x + width, df_plot['time_norm'],  width, label='Elapsed Time (s)')

    plt.xlabel('Configuration')
    plt.ylabel('Normalized Value (0–1)')
    plt.title(f'Top {n_plot} Configurations (normalized)')
    plt.xticks(x, df_plot['config'], rotation=0, fontsize=8)
    plt.legend()

    # Annotate bars with their true values on top
    def autolabel(bars, true_values, force_int=False):
        """
        Attach a text label above each bar displaying its true height.
        If force_int=True or value > 1, round to nearest integer; else two decimals.
        """
        for bar, true_val in zip(bars, true_values):
            if force_int or (isinstance(true_val, (int, float)) and float(true_val) > 1):
                label = str(int(round(true_val)))
            else:
                label = f"{true_val:.2f}"
            plt.text(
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
    img_path = 'temp_top_plot.png'
    plt.savefig(img_path)
    plt.close()

    # Write to Excel
    with pd.ExcelWriter(output_excel, engine='xlsxwriter') as writer:
        workbook = writer.book

        # Plot sheet
        worksheet_plot = workbook.add_worksheet('Plot')
        worksheet_plot.insert_image('A1', img_path, {'x_scale': 1, 'y_scale': 1})

        # Data sheet
        merged.to_excel(writer, sheet_name='Data', index=False)

        writer.save()

    # Remove temporary image
    if os.path.isfile(img_path):
        os.remove(img_path)

if __name__ == '__main__':
    # --- Edit these filenames as needed ---
    csv_files = [
        'results_ga.csv',
        'results_pso.csv',
        'results_aco.csv',
        'results_abc.csv'
    ]
    # --- End of editable section ---

    output_excel = 'mega_resultados.xlsx'
    merge_csvs_to_excel(csv_files, output_excel, max_plot=10)
    print(f"Merged Excel file created: {output_excel}")
