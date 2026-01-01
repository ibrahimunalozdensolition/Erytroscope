import csv
import os
from datetime import datetime
import numpy as np

class ResultsManager:
    def __init__(self):
        self.results = None
        
    def save_to_csv(self, results, output_path=None, video_name=""):
        if output_path is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            output_path = f"analiz_sonuclari_{timestamp}.csv"
        
        try:
            with open(output_path, 'w', newline='', encoding='utf-8') as f:
                writer = csv.writer(f)
                
                writer.writerow(['# Eritrosit Hızı Analiz Sonuçları (UZD + Hough Transform)'])
                writer.writerow(['# Tarih:', datetime.now().strftime("%Y-%m-%d %H:%M:%S")])
                writer.writerow(['# Video:', video_name])
                writer.writerow([])
                
                writer.writerow(['ISTATISTIK', 'DEGER (um/s)'])
                writer.writerow(['Ortalama', f"{results.get('mean', 0):.2f}"])
                writer.writerow(['Medyan', f"{results.get('median', 0):.2f}"])
                writer.writerow(['Standart Sapma', f"{results.get('std', 0):.2f}"])
                writer.writerow(['Minimum', f"{results.get('min', 0):.2f}"])
                writer.writerow(['Maksimum', f"{results.get('max', 0):.2f}"])
                writer.writerow([])
                
                writer.writerow(['PERSANTILLER', 'DEGER (um/s)'])
                writer.writerow(['25. Persantil', f"{results.get('p25', 0):.2f}"])
                writer.writerow(['50. Persantil (Medyan)', f"{results.get('p50', 0):.2f}"])
                writer.writerow(['75. Persantil', f"{results.get('p75', 0):.2f}"])
                writer.writerow(['90. Persantil', f"{results.get('p90', 0):.2f}"])
                writer.writerow(['95. Persantil', f"{results.get('p95', 0):.2f}"])
                writer.writerow([])
                
                writer.writerow(['OLCUM SAYILARI', 'DEGER'])
                writer.writerow(['Gecerli Olcum (n_valid)', results.get('n_valid', 0)])
                writer.writerow(['Aliasing Supheli (n_alias)', results.get('n_alias', 0)])
                writer.writerow(['Toplam Olcum', results.get('n_total', 0)])
                writer.writerow([])
                
                writer.writerow(['POZITIF YON (+) OLCUM SAYILARI', 'DEGER'])
                writer.writerow(['Gecerli Olcum (n_valid_positive)', results.get('n_valid_positive', 0)])
                writer.writerow(['Aliasing Supheli (n_alias_positive)', results.get('n_alias_positive', 0)])
                writer.writerow([])
                
                writer.writerow(['NEGATIF YON (-) OLCUM SAYILARI', 'DEGER'])
                writer.writerow(['Gecerli Olcum (n_valid_negative)', results.get('n_valid_negative', 0)])
                writer.writerow(['Aliasing Supheli (n_alias_negative)', results.get('n_alias_negative', 0)])
                writer.writerow([])
                
                analysis_info = results.get('analysis_info', {})
                writer.writerow(['ANALIZ BILGILERI', 'DEGER'])
                writer.writerow(['Arka Plan Modu', analysis_info.get('background_mode', 'bilinmiyor')])
                writer.writerow(['OD Donusumu', analysis_info.get('od_used', False)])
                writer.writerow([])
                
                positive_stats = results.get('positive_stats', {})
                writer.writerow(['POZITIF YON (+) ISTATISTIKLER', 'DEGER'])
                writer.writerow(['Ortalama (um/s)', f"{positive_stats.get('mean', 0):.2f}"])
                writer.writerow(['Medyan (um/s)', f"{positive_stats.get('median', 0):.2f}"])
                writer.writerow(['Standart Sapma (um/s)', f"{positive_stats.get('std', 0):.2f}"])
                writer.writerow(['Minimum (um/s)', f"{positive_stats.get('min', 0):.2f}"])
                writer.writerow(['Maksimum (um/s)', f"{positive_stats.get('max', 0):.2f}"])
                writer.writerow(['P25 (um/s)', f"{positive_stats.get('p25', 0):.2f}"])
                writer.writerow(['P50 (um/s)', f"{positive_stats.get('p50', 0):.2f}"])
                writer.writerow(['P75 (um/s)', f"{positive_stats.get('p75', 0):.2f}"])
                writer.writerow(['P90 (um/s)', f"{positive_stats.get('p90', 0):.2f}"])
                writer.writerow(['P95 (um/s)', f"{positive_stats.get('p95', 0):.2f}"])
                writer.writerow([])
                
                negative_stats = results.get('negative_stats', {})
                writer.writerow(['NEGATIF YON (-) ISTATISTIKLER', 'DEGER'])
                writer.writerow(['Ortalama (um/s)', f"{negative_stats.get('mean', 0):.2f}"])
                writer.writerow(['Medyan (um/s)', f"{negative_stats.get('median', 0):.2f}"])
                writer.writerow(['Standart Sapma (um/s)', f"{negative_stats.get('std', 0):.2f}"])
                writer.writerow(['Minimum (um/s)', f"{negative_stats.get('min', 0):.2f}"])
                writer.writerow(['Maksimum (um/s)', f"{negative_stats.get('max', 0):.2f}"])
                writer.writerow(['P25 (um/s)', f"{negative_stats.get('p25', 0):.2f}"])
                writer.writerow(['P50 (um/s)', f"{negative_stats.get('p50', 0):.2f}"])
                writer.writerow(['P75 (um/s)', f"{negative_stats.get('p75', 0):.2f}"])
                writer.writerow(['P90 (um/s)', f"{negative_stats.get('p90', 0):.2f}"])
                writer.writerow(['P95 (um/s)', f"{negative_stats.get('p95', 0):.2f}"])
                writer.writerow([])
                
                speeds = results.get('all_speeds', [])
                if speeds:
                    writer.writerow(['TUM HIZ DEGERLERI (um/s)'])
                    for i, speed in enumerate(speeds, 1):
                        writer.writerow([f'Olcum {i}', f'{speed:.2f}'])
                
                positive_speeds = results.get('all_positive_speeds', [])
                if positive_speeds:
                    writer.writerow([])
                    writer.writerow(['POZITIF YON (+) HIZ DEGERLERI (um/s)'])
                    for i, speed in enumerate(positive_speeds, 1):
                        writer.writerow([f'Olcum {i}', f'{speed:.2f}'])
                
                negative_speeds = results.get('all_negative_speeds', [])
                if negative_speeds:
                    writer.writerow([])
                    writer.writerow(['NEGATIF YON (-) HIZ DEGERLERI (um/s)'])
                    for i, speed in enumerate(negative_speeds, 1):
                        writer.writerow([f'Olcum {i}', f'{speed:.2f}'])
            
            return output_path
        except Exception as e:
            print(f"CSV kaydetme hatası: {e}")
            return None
    
    def format_results_for_display(self, results):
        if results is None:
            return "Sonuç yok"
        
        lines = []
        lines.append(f"Ortalama: {results.get('mean', 0):.1f} um/s")
        lines.append(f"Medyan: {results.get('median', 0):.1f} um/s")
        lines.append(f"SD: {results.get('std', 0):.1f} um/s")
        lines.append(f"Min-Max: {results.get('min', 0):.1f} - {results.get('max', 0):.1f} um/s")
        lines.append(f"Gecerli: {results.get('n_valid', 0)} | Aliasing: {results.get('n_alias', 0)}")
        
        return " | ".join(lines)
    
    def save_vectors_to_csv(self, results, output_path=None, video_name=""):
        if output_path is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            output_path = f"vektor_yonleri_{timestamp}.csv"
        
        vector_data = results.get('vector_data', [])
        
        if not vector_data:
            return None
        
        try:
            with open(output_path, 'w', newline='', encoding='utf-8') as f:
                writer = csv.writer(f)
                
                writer.writerow(['# Vektor Yon Bilgileri'])
                writer.writerow(['# Tarih:', datetime.now().strftime("%Y-%m-%d %H:%M:%S")])
                writer.writerow(['# Video:', video_name])
                writer.writerow(['# Toplam Vektor Sayisi:', len(vector_data)])
                
                analysis_info = results.get('analysis_info', {})
                dominant_dir = analysis_info.get('dominant_direction', 0)
                positive_count = analysis_info.get('positive_count', 0)
                negative_count = analysis_info.get('negative_count', 0)
                
                writer.writerow(['# Dominant Yon:', '+' if dominant_dir > 0 else '-'])
                writer.writerow(['# Pozitif Yon Sayisi:', positive_count])
                writer.writerow(['# Negatif Yon Sayisi:', negative_count])
                writer.writerow([])
                
                writer.writerow(['Vektor_No', 'X1_px', 'Y1_px', 'X2_px', 'Y2_px', 
                                'Hiz_um_s', 'Yon', 'Eğim_STD', 'Açı_Derece', 'Uzunluk_px',
                                'Delta_Time_frame', 'Delta_Space_px'])
                
                for i, vec in enumerate(vector_data, 1):
                    writer.writerow([
                        i,
                        vec.get('x1', 0),
                        vec.get('y1', 0),
                        vec.get('x2', 0),
                        vec.get('y2', 0),
                        f"{vec.get('speed', 0):.2f}",
                        '+' if vec.get('direction', 0) > 0 else '-',
                        f"{vec.get('slope', 0):.4f}",
                        f"{vec.get('angle_degrees', 0):.2f}",
                        f"{vec.get('length_pixels', 0):.2f}",
                        vec.get('delta_time_frames', 0),
                        vec.get('delta_space_pixels', 0)
                    ])
            
            return output_path
        except Exception as e:
            print(f"Vektor CSV kaydetme hatasi: {e}")
            return None
    
    def load_vectors_from_csv(self, csv_path):
        """CSV dosyasından vektör bilgilerini yükle"""
        vectors = []
        try:
            with open(csv_path, 'r', encoding='utf-8') as f:
                reader = csv.reader(f)
                header_found = False
                
                for row in reader:
                    if not row or row[0].startswith('#'):
                        continue
                    
                    if not header_found and 'Vektor_No' in row[0]:
                        header_found = True
                        continue
                    
                    if header_found and len(row) >= 11:
                        try:
                            vector = {
                                'no': int(row[0]),
                                'x1': int(row[1]),
                                'y1': int(row[2]),
                                'x2': int(row[3]),
                                'y2': int(row[4]),
                                'speed': float(row[5]),
                                'direction': row[6],
                                'slope': float(row[7]),
                                'angle_degrees': float(row[8]) if len(row) > 11 else 0.0,
                                'length': float(row[9]) if len(row) > 11 else float(row[8]),
                                'delta_time': int(row[10]) if len(row) > 11 else int(row[9]),
                                'delta_space': int(row[11]) if len(row) > 11 else int(row[10])
                            }
                            vectors.append(vector)
                        except (ValueError, IndexError):
                            continue
            
            return vectors
        except Exception as e:
            print(f"CSV okuma hatasi: {e}")
            return None


class HistogramGenerator:
    def __init__(self):
        pass
    
    def create_histogram(self, speeds, output_path=None, show=True):
        try:
            import matplotlib
            matplotlib.use('Agg')
            import matplotlib.pyplot as plt
        except ImportError:
            print("Matplotlib yuklu degil")
            return None
        
        if len(speeds) == 0:
            return None
        
        speeds_arr = np.array(speeds)
        
        fig, ax = plt.subplots(figsize=(10, 6))
        
        n, bins, patches = ax.hist(speeds_arr, bins=30, color='#2196F3', 
                                    edgecolor='white', alpha=0.7)
        
        mean_val = np.mean(speeds_arr)
        median_val = np.median(speeds_arr)
        p25 = np.percentile(speeds_arr, 25)
        p75 = np.percentile(speeds_arr, 75)
        
        ax.axvline(mean_val, color='red', linestyle='--', linewidth=2, label=f'Ortalama: {mean_val:.1f}')
        ax.axvline(median_val, color='green', linestyle='-', linewidth=2, label=f'Medyan: {median_val:.1f}')
        ax.axvline(p25, color='orange', linestyle=':', linewidth=1.5, label=f'P25: {p25:.1f}')
        ax.axvline(p75, color='orange', linestyle=':', linewidth=1.5, label=f'P75: {p75:.1f}')
        
        ax.set_xlabel('Hiz (um/s)', fontsize=12)
        ax.set_ylabel('Frekans', fontsize=12)
        ax.set_title('Eritrosit Hizi Dagilimi', fontsize=14, fontweight='bold')
        ax.legend(loc='upper right')
        ax.grid(True, alpha=0.3)
        
        textstr = f'n = {len(speeds_arr)}\nSD = {np.std(speeds_arr):.1f}'
        props = dict(boxstyle='round', facecolor='wheat', alpha=0.5)
        ax.text(0.95, 0.85, textstr, transform=ax.transAxes, fontsize=10,
                verticalalignment='top', horizontalalignment='right', bbox=props)
        
        plt.tight_layout()
        
        if output_path is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            output_path = f"histogram_{timestamp}.png"
        
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        return output_path
    
    def create_histogram_bytes(self, speeds):
        try:
            import matplotlib
            matplotlib.use('Agg')
            import matplotlib.pyplot as plt
            from io import BytesIO
        except ImportError:
            return None
        
        if len(speeds) == 0:
            return None
        
        speeds_arr = np.array(speeds)
        
        fig, ax = plt.subplots(figsize=(8, 5))
        
        ax.hist(speeds_arr, bins=25, color='#2196F3', edgecolor='white', alpha=0.7)
        
        mean_val = np.mean(speeds_arr)
        median_val = np.median(speeds_arr)
        
        ax.axvline(mean_val, color='red', linestyle='--', linewidth=2, label=f'Ort: {mean_val:.1f}')
        ax.axvline(median_val, color='green', linestyle='-', linewidth=2, label=f'Med: {median_val:.1f}')
        
        ax.set_xlabel('Hiz (um/s)')
        ax.set_ylabel('Frekans')
        ax.set_title('Eritrosit Hizi Dagilimi')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        buf = BytesIO()
        plt.savefig(buf, format='png', dpi=100)
        plt.close()
        buf.seek(0)
        
        return buf.getvalue()


class QualityChecker:
    def __init__(self, fps, pixel_to_um=1.832):
        self.fps = fps
        self.pixel_to_um = pixel_to_um
        
    def calculate_nyquist_limit(self, roi_height):
        max_displacement_per_frame = roi_height / 2
        max_speed = max_displacement_per_frame * self.pixel_to_um * self.fps
        return max_speed
    
    def check_aliasing(self, speed, roi_height):
        nyquist_limit = self.calculate_nyquist_limit(roi_height)
        
        if speed > nyquist_limit:
            return {
                'is_aliasing': True,
                'nyquist_limit': nyquist_limit,
                'speed': speed,
                'ratio': speed / nyquist_limit
            }
        
        return {
            'is_aliasing': False,
            'nyquist_limit': nyquist_limit,
            'speed': speed,
            'ratio': speed / nyquist_limit
        }
    
    def filter_aliased_speeds(self, speeds, roi_height):
        valid = []
        aliased = []
        
        for speed in speeds:
            result = self.check_aliasing(speed, roi_height)
            if result['is_aliasing']:
                aliased.append(speed)
            else:
                valid.append(speed)
        
        return valid, aliased

