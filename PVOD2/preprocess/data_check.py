import os
import json
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import warnings


warnings.filterwarnings('ignore')


plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial']
plt.rcParams['axes.unicode_minus'] = False

class DataQualityChecker:
    def __init__(self, config_path):
        self.config_path = Path(config_path)
        self.config = self._load_config()



        self.input_root = Path(self.config['paths']['output_root'])


        self.output_root = Path("/root/PVOD/results/datacheck_results")
        self._ensure_dir(self.output_root)

        self.global_summary = {}

    def _ensure_dir(self, path):
        if not os.path.exists(path):
            os.makedirs(path)

    def _load_config(self):
        if not self.config_path.exists():
            raise FileNotFoundError(f"Config file not found: {self.config_path}")
        with open(self.config_path, 'r', encoding='utf-8') as f:
            return json.load(f)

    def _load_dataset(self, dataset_name):

        data = {}
        dataset_dir = self.input_root / dataset_name

        if not dataset_dir.exists():
            print(f"[ERROR] Dataset folder not found: {dataset_dir}")
            return None

        for split in ['train', 'val', 'test']:
            file_path = dataset_dir / f"{split}.csv"
            if file_path.exists():
                try:
                    df = pd.read_csv(file_path)
                    if 'timestamp' in df.columns:
                        df['timestamp'] = pd.to_datetime(df['timestamp'])
                    data[split] = df
                except Exception as e:
                    print(f"[ERROR] Failed to read {file_path}: {e}")
                    data[split] = None
            else:

                data[split] = None
        return data



    def check_1_2_time_continuity(self, df, output_dir):

        if df is None: return None
        res = {}


        df = df.sort_values('timestamp')


        dupes = df['timestamp'].duplicated().sum()
        res['duplicates_count'] = int(dupes)


        df['diff_min'] = df['timestamp'].diff().dt.total_seconds().div(60)


        interval_counts = df['diff_min'].value_counts().head(5).to_dict()
        res['top_intervals_min'] = {str(k): int(v) for k, v in interval_counts.items()}


        if not df['diff_min'].mode().empty:
            mode_interval = df['diff_min'].mode()[0]
            res['mode_interval'] = float(mode_interval)


            gaps = df[df['diff_min'] > mode_interval * 1.1]
            res['num_gaps_detected'] = int(len(gaps))


            if len(gaps) > 0:
                top_gaps = gaps.nlargest(5, 'diff_min')
                res['major_gaps'] = [
                    {'time': str(r['timestamp']), 'gap_min': float(r['diff_min'])}
                    for _, r in top_gaps.iterrows()
                ]

        return res

    def check_3_normalization(self, data, output_dir):

        res = {}
        stats = {}
        target = 'power'

        for s, df in data.items():
            if df is not None and target in df.columns:
                stats[s] = {
                    'mean': float(df[target].mean()),
                    'std': float(df[target].std()),
                    'max': float(df[target].max()),
                    'min': float(df[target].min())
                }

        res['stats'] = stats


        if 'train' in stats:
            is_normalized = abs(stats['train']['mean']) < 0.1 and abs(stats['train']['std'] - 1.0) < 0.1
            res['train_looks_standardized'] = is_normalized


            if 'val' in stats:
                diff_mean = abs(stats['train']['mean'] - stats['val']['mean'])
                res['train_val_mean_diff'] = diff_mean
                if diff_mean > 0.5:
                    res['WARNING'] = "Val mean significantly different from Train"

        return res

    def check_8_split_leakage(self, data, output_dir):

        res = {}
        timeline = {}

        for s, df in data.items():
            if df is not None:
                timeline[s] = {'min': df['timestamp'].min(), 'max': df['timestamp'].max()}

        res['ranges'] = {k: {sk: str(sv) for sk, sv in v.items()} for k, v in timeline.items()}


        overlaps = []
        if 'train' in timeline and 'val' in timeline:
            if timeline['train']['max'] >= timeline['val']['min']:
                overlaps.append("Train overlaps with Val")
        if 'val' in timeline and 'test' in timeline:
            if timeline['val']['max'] >= timeline['test']['min']:
                overlaps.append("Val overlaps with Test")

        res['overlaps'] = overlaps
        res['status'] = "PASS" if not overlaps else "FAIL"


        plt.figure(figsize=(10, 3))
        y_pos = 0
        colors = {'train': 'blue', 'val': 'orange', 'test': 'green'}

        for s in ['train', 'val', 'test']:
            if s in timeline:
                start = timeline[s]['min']
                end = timeline[s]['max']
                plt.plot([start, end], [y_pos, y_pos], linewidth=15, color=colors.get(s, 'gray'), label=s)
                y_pos += 1

        plt.yticks(range(3), ['Train', 'Val', 'Test'])
        plt.title("Dataset Split Timeline (Check for Overlap)")
        plt.tight_layout()
        plt.savefig(output_dir / "check_8_split_timeline.png")
        plt.close()

        return res

    def check_5_6_quality(self, data, output_dir):

        res = {}
        df = data.get('train')
        if df is None: return None




        res['zeros_ratio'] = float((df['power'] <= 1e-6).mean())



        window = 96
        roll_med = df['power'].rolling(window, center=True).median()
        roll_std = df['power'].rolling(window, center=True).std()


        outliers = (df['power'] - roll_med).abs() > (3 * roll_std)
        res['outliers_z3_count'] = int(outliers.sum())
        res['outliers_ratio'] = float(outliers.mean())


        plt.figure(figsize=(12, 5))

        subset = df.iloc[:1000]
        if len(subset) > 0:
            s_med = subset['power'].rolling(12, center=True).median()
            s_std = subset['power'].rolling(12, center=True).std()
            s_out = (subset['power'] - s_med).abs() > (3 * s_std)

            plt.plot(subset['timestamp'], subset['power'], label='Power', color='skyblue', alpha=0.8)
            plt.plot(subset['timestamp'], s_med, label='Rolling Median', color='orange', linestyle='--')

            if s_out.sum() > 0:
                plt.scatter(subset[s_out]['timestamp'], subset[s_out]['power'], color='red', s=20, label='Outlier', zorder=5)

            plt.title("Outlier Detection (First 1000 pts)")
            plt.legend()
            plt.tight_layout()
            plt.savefig(output_dir / "check_6_outliers.png")
        plt.close()

        return res

    def check_10_feature_alignment(self, data, output_dir):


        res = {}
        df = data.get('train')
        if df is None: return None

        cols = df.columns
        if 'ghi' in cols and 'power' in cols:
            corr = df[['power', 'ghi']].corr().iloc[0, 1]
            res['corr_power_ghi'] = float(corr)

            if corr < 0.8:
                res['WARNING'] = "Low correlation between Power and GHI. Possible alignment issue!"


            plt.figure(figsize=(6, 6))

            sample = df.sample(min(5000, len(df)))
            plt.scatter(sample['ghi'], sample['power'], alpha=0.1, s=5)
            plt.xlabel("GHI (Irradiance)")
            plt.ylabel("Power")
            plt.title(f"Check 10: Alignment (Corr={corr:.2f})")
            plt.tight_layout()
            plt.savefig(output_dir / "check_10_alignment.png")
            plt.close()

        return res

    def run(self):

        datasets_pvod = self.config['datasets'].get('pvod', [])
        datasets_dka = self.config['datasets'].get('dka', [])
        all_datasets = datasets_pvod + datasets_dka

        print(f"==================================================")
        print(f"开始数据质量检验，共 {len(all_datasets)} 个数据集")
        print(f"结果输出路径: {self.output_root}")
        print(f"==================================================\n")

        for i, ds in enumerate(all_datasets):
            name = ds['name']
            print(f"[{i+1}/{len(all_datasets)}] 正在检验: {name} ...")


            ds_out_dir = self.output_root / name
            self._ensure_dir(ds_out_dir)


            data = self._load_dataset(name)
            if not any(v is not None for v in data.values()):
                print(f"   [SKIP] 无法加载数据: {name}")
                continue

            report = {}


            try:

                if data['train'] is not None:
                    report['1_time_check'] = self.check_1_2_time_continuity(data['train'], ds_out_dir)


                report['3_stats_check'] = self.check_3_normalization(data, ds_out_dir)


                report['8_split_check'] = self.check_8_split_leakage(data, ds_out_dir)


                report['5_quality_check'] = self.check_5_6_quality(data, ds_out_dir)


                report['10_alignment_check'] = self.check_10_feature_alignment(data, ds_out_dir)


                with open(ds_out_dir / "check_result.json", "w", encoding='utf-8') as f:
                    json.dump(report, f, indent=4, ensure_ascii=False)


                self.global_summary[name] = {
                    "Split_Status": report.get('8_split_check', {}).get('status', 'N/A'),
                    "Train_Gaps": report.get('1_time_check', {}).get('num_gaps_detected', 'N/A'),
                    "Power_GHI_Corr": report.get('10_alignment_check', {}).get('corr_power_ghi', 'N/A'),
                    "Outlier_Ratio": report.get('5_quality_check', {}).get('outliers_ratio', 'N/A')
                }

                print(f"   [OK] 完成。")

            except Exception as e:
                print(f"   [FAIL] 检验过程中出错: {e}")
                import traceback
                traceback.print_exc()


        with open(self.output_root / "FINAL_SUMMARY.json", "w", encoding='utf-8') as f:
            json.dump(self.global_summary, f, indent=4, ensure_ascii=False)

        print(f"\n全部完成。请查看 {self.output_root} 下的结果。")

if __name__ == "__main__":

    config_file = str(Path(__file__).resolve().parent / "config.json")
    if os.path.exists(config_file):
        checker = DataQualityChecker(config_file)
        checker.run()
    else:
        print("未找到 config.json，请确保脚本在项目根目录下运行。")
