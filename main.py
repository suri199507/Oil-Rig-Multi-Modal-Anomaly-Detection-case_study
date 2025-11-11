"""
Oil Rig Multi-Modal Anomaly Detection System
==============================================
A prototype system for detecting anomalies in oil rig operations using
time series sensor data and operator text logs.
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import json
from typing import Dict, List, Tuple, Optional
import warnings
warnings.filterwarnings('ignore')

# For anomaly detection
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from sklearn.metrics.pairwise import cosine_similarity

# For text processing
import re
from collections import Counter



class DataSimulator:
    """Generate synthetic oil rig sensor data and operator logs"""
    
    def __init__(self, start_date: str = "2024-05-01", months: int = 6):
        self.start_date = pd.to_datetime(start_date)
        self.months = months
        self.equipment_types = [
            "Drilling Pump 1",
            "Drilling Pump 2", 
            "Mud Pump",
            "Rotary Table",
            "Draw Works"
        ]
        
    def generate_time_series(self) -> pd.DataFrame:
        """Generate synthetic sensor data with normal behavior and anomalies"""
        
        # Generate timestamps (hourly readings)
        days = self.months * 30
        timestamps = [self.start_date + timedelta(hours=i) for i in range(days * 24)]
        
        data = []
        
        for equipment in self.equipment_types:
            # Base parameters for each equipment type
            if "Pump" in equipment:
                base_pressure = 150 + np.random.uniform(-5, 5)
                base_temp = 80 + np.random.uniform(-3, 3)
                base_vibration = 0.5 + np.random.uniform(-0.1, 0.1)
            elif "Rotary" in equipment:
                base_pressure = 100 + np.random.uniform(-5, 5)
                base_temp = 70 + np.random.uniform(-3, 3)
                base_vibration = 0.3 + np.random.uniform(-0.1, 0.1)
            else:  # Draw Works
                base_pressure = 120 + np.random.uniform(-5, 5)
                base_temp = 75 + np.random.uniform(-3, 3)
                base_vibration = 0.4 + np.random.uniform(-0.1, 0.1)
            
            for i, ts in enumerate(timestamps):
                # Normal behavior with noise
                pressure = base_pressure + np.random.normal(0, 2)
                temperature = base_temp + np.random.normal(0, 1.5)
                vibration = base_vibration + np.random.normal(0, 0.05)
                
                # Inject gradual anomaly (degradation)
                if 1000 <= i < 1500 and equipment == "Drilling Pump 1":
                    pressure += (i - 1000) * 0.05  # Gradual pressure increase
                    temperature += (i - 1000) * 0.02
                
                # Inject sudden anomaly (spike)
                if 2500 <= i < 2520 and equipment == "Mud Pump":
                    pressure += 40  # Sudden spike
                    vibration += 0.5
                
                # Inject another anomaly (temperature drop)
                if 3200 <= i < 3300 and equipment == "Rotary Table":
                    temperature -= 15
                
                # Random missing values (2% of data)
                if np.random.random() < 0.02:
                    pressure = np.nan
                    temperature = np.nan
                    vibration = np.nan
                
                data.append({
                    'timestamp': ts,
                    'equipment': equipment,
                    'pressure_psi': pressure,
                    'temperature_f': temperature,
                    'vibration_g': vibration
                })
        
        df = pd.DataFrame(data)
        return df
    
    def generate_operator_logs(self, time_series_df: pd.DataFrame) -> pd.DataFrame:
        """Generate synthetic operator logs correlated with anomalies"""
        
        logs = []
        
        # Templates for normal operations
        normal_templates = [
            "Routine inspection completed. All systems normal.",
            "Shift change completed. No issues reported.",
            "Performed standard maintenance check.",
            "Equipment running within normal parameters.",
            "Daily safety check completed successfully.",
        ]
        
        # Get unique dates
        dates = pd.to_datetime(time_series_df['timestamp'].dt.date.unique())
        
        for date in dates:
            # 60% chance of a normal log entry per day
            if np.random.random() < 0.6:
                log_time = date + timedelta(hours=np.random.randint(0, 24))
                logs.append({
                    'timestamp': log_time,
                    'operator': f"Operator_{np.random.randint(1, 8)}",
                    'log_text': np.random.choice(normal_templates)
                })
        
        # Add logs correlated with injected anomalies
        
        # Gradual anomaly in Drilling Pump 1 (around day 42-62)
        anomaly_date_1 = self.start_date + timedelta(days=50)
        logs.append({
            'timestamp': anomaly_date_1,
            'operator': "Operator_3",
            'log_text': "Noticed gradual increase in pressure on Drilling Pump 1. Monitoring situation."
        })
        logs.append({
            'timestamp': anomaly_date_1 + timedelta(days=5),
            'operator': "Operator_3",
            'log_text': "Drilling Pump 1 pressure continues to rise. Temperature also elevated. Scheduled maintenance check."
        })
        
        # Sudden anomaly in Mud Pump (around day 104)
        anomaly_date_2 = self.start_date + timedelta(days=104)
        logs.append({
            'timestamp': anomaly_date_2,
            'operator': "Operator_5",
            'log_text': "ALERT: Sudden pressure spike detected on Mud Pump! Vibration levels abnormally high. Investigating immediately."
        })
        logs.append({
            'timestamp': anomaly_date_2 + timedelta(hours=2),
            'operator': "Operator_5",
            'log_text': "Mud Pump issue resolved. Pressure relief valve was stuck. Cleaned and tested. System stable."
        })
        
        # Temperature drop in Rotary Table (around day 133)
        anomaly_date_3 = self.start_date + timedelta(days=133)
        logs.append({
            'timestamp': anomaly_date_3,
            'operator': "Operator_2",
            'log_text': "Rotary Table temperature dropped unexpectedly. Checking cooling system."
        })
        logs.append({
            'timestamp': anomaly_date_3 + timedelta(days=1),
            'operator': "Operator_2",
            'log_text': "Found issue with Rotary Table temperature sensor. Replacement ordered."
        })
        
        df = pd.DataFrame(logs)
        df = df.sort_values('timestamp').reset_index(drop=True)
        return df


class AnomalyDetector:
    """Detect anomalies in time series sensor data"""
    
    def __init__(self, contamination: float = 0.05):
        self.contamination = contamination
        self.models = {}
        self.scalers = {}
        
    def detect_anomalies(self, df: pd.DataFrame) -> pd.DataFrame:
        """Detect anomalies using Isolation Forest for each equipment"""
        
        df_with_anomalies = df.copy()
        df_with_anomalies['is_anomaly'] = 0
        df_with_anomalies['anomaly_score'] = 0.0
        
        for equipment in df['equipment'].unique():
            # Filter data for this equipment
            mask = df['equipment'] == equipment
            equipment_data = df[mask].copy()
            
            # Handle missing values
            equipment_data = equipment_data.fillna(method='ffill').fillna(method='bfill')
            
            # Prepare features
            features = equipment_data[['pressure_psi', 'temperature_f', 'vibration_g']].values
            
            # Scale features
            scaler = StandardScaler()
            features_scaled = scaler.fit_transform(features)
            
            # Train Isolation Forest
            iso_forest = IsolationForest(
                contamination=self.contamination,
                random_state=42,
                n_estimators=100
            )
            predictions = iso_forest.fit_predict(features_scaled)
            scores = iso_forest.score_samples(features_scaled)
            
            # Store results
            self.models[equipment] = iso_forest
            self.scalers[equipment] = scaler
            
            # Update dataframe
            df_with_anomalies.loc[mask, 'is_anomaly'] = (predictions == -1).astype(int)
            df_with_anomalies.loc[mask, 'anomaly_score'] = -scores  # Invert so higher = more anomalous
        
        return df_with_anomalies


class TextEmbedder:
    """Simple text embedder using TF-IDF-like approach"""
    
    def __init__(self):
        self.vocabulary = None
        
    def simple_tokenize(self, text: str) -> List[str]:
        """Basic tokenization"""
        text = text.lower()
        text = re.sub(r'[^a-z0-9\s]', '', text)
        return text.split()
    
    def fit(self, texts: List[str]):
        """Build vocabulary from texts"""
        all_tokens = []
        for text in texts:
            all_tokens.extend(self.simple_tokenize(text))
        
        # Get top 200 most common words
        counter = Counter(all_tokens)
        self.vocabulary = {word: idx for idx, (word, _) in enumerate(counter.most_common(200))}
    
    def embed(self, text: str) -> np.ndarray:
        """Create simple bag-of-words embedding"""
        if self.vocabulary is None:
            raise ValueError("Must call fit() before embed()")
        
        vector = np.zeros(len(self.vocabulary))
        tokens = self.simple_tokenize(text)
        
        for token in tokens:
            if token in self.vocabulary:
                vector[self.vocabulary[token]] += 1
        
        # Normalize
        norm = np.linalg.norm(vector)
        if norm > 0:
            vector = vector / norm
        
        return vector


class LogCorrelator:
    """Correlate anomalies with operator logs"""
    
    def __init__(self):
        self.embedder = TextEmbedder()
        
    def correlate(self, 
                  anomalies_df: pd.DataFrame, 
                  logs_df: pd.DataFrame,
                  time_window_hours: int = 24) -> List[Dict]:
        """Find logs correlated with detected anomalies"""
        
        # Train embedder on all logs
        self.embedder.fit(logs_df['log_text'].tolist())
        
        # Filter to only anomalous readings
        anomaly_readings = anomalies_df[anomalies_df['is_anomaly'] == 1].copy()
        
        correlations = []
        
        for idx, anomaly in anomaly_readings.iterrows():
            # Find logs within time window
            time_start = anomaly['timestamp'] - timedelta(hours=time_window_hours)
            time_end = anomaly['timestamp'] + timedelta(hours=time_window_hours)
            
            nearby_logs = logs_df[
                (logs_df['timestamp'] >= time_start) & 
                (logs_df['timestamp'] <= time_end)
            ]
            
            if len(nearby_logs) == 0:
                continue
            
            # Create query from anomaly
            query_text = f"{anomaly['equipment']} pressure temperature vibration anomaly"
            query_embedding = self.embedder.embed(query_text)
            
            # Calculate similarity with each log
            for log_idx, log in nearby_logs.iterrows():
                log_embedding = self.embedder.embed(log['log_text'])
                similarity = cosine_similarity(
                    query_embedding.reshape(1, -1),
                    log_embedding.reshape(1, -1)
                )[0][0]
                
                if similarity > 0.1:  # Threshold for relevance
                    correlations.append({
                        'anomaly_timestamp': anomaly['timestamp'],
                        'anomaly_equipment': anomaly['equipment'],
                        'anomaly_score': anomaly['anomaly_score'],
                        'log_timestamp': log['timestamp'],
                        'log_operator': log['operator'],
                        'log_text': log['log_text'],
                        'similarity_score': similarity,
                        'time_diff_hours': abs((anomaly['timestamp'] - log['timestamp']).total_seconds() / 3600)
                    })
        
        # Sort by similarity score
        correlations = sorted(correlations, key=lambda x: x['similarity_score'], reverse=True)
        
        return correlations


class InsightGenerator:
    """Generate insights using simple rule-based system (simulates GenAI)"""
    
    def generate_summary(self, correlations: List[Dict], anomalies_df: pd.DataFrame) -> str:
        """Generate a summary of anomalies and correlations"""
        
        total_anomalies = len(anomalies_df[anomalies_df['is_anomaly'] == 1])
        equipment_counts = anomalies_df[anomalies_df['is_anomaly'] == 1]['equipment'].value_counts()
        
        summary = f"""
╔══════════════════════════════════════════════════════════════════╗
║          OIL RIG ANOMALY DETECTION SUMMARY REPORT                ║
╚══════════════════════════════════════════════════════════════════╝

OVERVIEW
--------
Total Anomalies Detected: {total_anomalies}
Time Period: {anomalies_df['timestamp'].min().strftime('%Y-%m-%d')} to {anomalies_df['timestamp'].max().strftime('%Y-%m-%d')}

EQUIPMENT BREAKDOWN
-------------------
"""
        
        for equipment, count in equipment_counts.items():
            summary += f"  • {equipment}: {count} anomalies\n"
        
        summary += f"\nCORRELATED LOGS\n---------------\n"
        summary += f"Found {len(correlations)} log entries correlated with anomalies\n\n"
        
        if correlations:
            summary += "TOP CORRELATED INCIDENTS:\n"
            for i, corr in enumerate(correlations[:5], 1):
                summary += f"\n{i}. {corr['anomaly_equipment']} - {corr['anomaly_timestamp'].strftime('%Y-%m-%d %H:%M')}\n"
                summary += f"   Operator Note: \"{corr['log_text']}\"\n"
                summary += f"   Relevance: {corr['similarity_score']:.2f} | Time Offset: {corr['time_diff_hours']:.1f}h\n"
        
        summary += "\n" + "="*70 + "\n"
        
        return summary
    
    def generate_root_cause_hypothesis(self, correlation: Dict) -> str:
        """Generate root cause hypothesis for a specific anomaly"""
        
        equipment = correlation['anomaly_equipment']
        log_text = correlation['log_text'].lower()
        
        # Simple rule-based system (in production, use GPT/Claude API)
        hypothesis = f"ROOT CAUSE ANALYSIS - {equipment}\n"
        hypothesis += f"{'='*50}\n\n"
        
        if 'pressure' in log_text and 'spike' in log_text:
            hypothesis += "LIKELY CAUSE: Sudden pressure spike event\n"
            hypothesis += "HYPOTHESIS: Possible pressure relief valve malfunction or blockage in system\n"
            hypothesis += "RECOMMENDATION: Inspect pressure relief valves and check for blockages\n"
        elif 'temperature' in log_text and 'drop' in log_text:
            hypothesis += "LIKELY CAUSE: Unexpected temperature drop\n"
            hypothesis += "HYPOTHESIS: Cooling system malfunction or sensor failure\n"
            hypothesis += "RECOMMENDATION: Verify sensor calibration and inspect cooling system\n"
        elif 'gradual' in log_text or 'increase' in log_text:
            hypothesis += "LIKELY CAUSE: Gradual degradation pattern\n"
            hypothesis += "HYPOTHESIS: Normal wear and tear or developing mechanical issue\n"
            hypothesis += "RECOMMENDATION: Schedule preventive maintenance and monitor closely\n"
        else:
            hypothesis += "LIKELY CAUSE: General operational anomaly\n"
            hypothesis += "HYPOTHESIS: Multiple factors may be contributing to abnormal readings\n"
            hypothesis += "RECOMMENDATION: Comprehensive system check recommended\n"
        
        hypothesis += f"\nOPERATOR NOTE: \"{correlation['log_text']}\"\n"
        hypothesis += f"DETECTION TIME: {correlation['anomaly_timestamp'].strftime('%Y-%m-%d %H:%M:%S')}\n"
        
        return hypothesis


class OilRigAnomalySystem:
    """Main system orchestrator"""
    
    def __init__(self):
        self.data_simulator = DataSimulator()
        self.anomaly_detector = AnomalyDetector()
        self.log_correlator = LogCorrelator()
        self.insight_generator = InsightGenerator()
        
        self.time_series_df = None
        self.logs_df = None
        self.anomalies_df = None
        self.correlations = None
    
    def run_pipeline(self):
        """Execute the complete pipeline"""
        
        print("="*70)
        print("OIL RIG MULTI-MODAL ANOMALY DETECTION SYSTEM")
        print("="*70)
        
        # Step 1: Generate data
        print("\n[1/5] Generating synthetic data...")
        self.time_series_df = self.data_simulator.generate_time_series()
        self.logs_df = self.data_simulator.generate_operator_logs(self.time_series_df)
        print(f"   ✓ Generated {len(self.time_series_df)} sensor readings")
        print(f"   ✓ Generated {len(self.logs_df)} operator logs")
        
        # Step 2: Detect anomalies
        print("\n[2/5] Detecting anomalies in sensor data...")
        self.anomalies_df = self.anomaly_detector.detect_anomalies(self.time_series_df)
        n_anomalies = len(self.anomalies_df[self.anomalies_df['is_anomaly'] == 1])
        print(f"   ✓ Detected {n_anomalies} anomalies")
        
        # Step 3: Correlate with logs
        print("\n[3/5] Correlating anomalies with operator logs...")
        self.correlations = self.log_correlator.correlate(self.anomalies_df, self.logs_df)
        print(f"   ✓ Found {len(self.correlations)} correlations")
        
        # Step 4: Generate insights
        print("\n[4/5] Generating insights...")
        summary = self.insight_generator.generate_summary(self.correlations, self.anomalies_df)
        
        # Step 5: Display results
        print("\n[5/5] Results ready!")
        print("\n" + summary)
        
        if self.correlations:
            print("\nDETAILED ROOT CAUSE ANALYSIS (Top Incident):")
            print("-" * 70)
            print(self.insight_generator.generate_root_cause_hypothesis(self.correlations[0]))
    
    def export_results(self, output_dir: str = "output"):
        """Export results to files"""
        import os
        os.makedirs(output_dir, exist_ok=True)
        
        # Export data
        self.time_series_df.to_csv(f"{output_dir}/sensor_data.csv", index=False)
        self.logs_df.to_csv(f"{output_dir}/operator_logs.csv", index=False)
        self.anomalies_df.to_csv(f"{output_dir}/detected_anomalies.csv", index=False)
        
        # Export correlations
        if self.correlations:
            pd.DataFrame(self.correlations).to_csv(f"{output_dir}/correlations.csv", index=False)
        
        print(f"\n✓ Results exported to '{output_dir}/' directory")


# Main execution
if __name__ == "__main__":
    system = OilRigAnomalySystem()
    system.run_pipeline()
    system.export_results()
    
    print("\n" + "="*70)
    print("SYSTEM LIMITATIONS & FUTURE IMPROVEMENTS")
    print("="*70)
    print("""
1. FALSE POSITIVES: Isolation Forest may flag normal variations as anomalies
   → Solution: Use ensemble methods or LSTM Autoencoder for better accuracy

2. TEXT UNDERSTANDING: Simple bag-of-words doesn't capture semantic meaning
   → Solution: Use sentence-transformers (BERT) for better embeddings

3. TEMPORAL CORRELATION: Current system uses fixed time windows
   → Solution: Implement dynamic time warping or attention mechanisms

4. REAL-TIME PROCESSING: Current batch processing not suitable for streaming
   → Solution: Implement streaming pipeline with Apache Kafka/Flink

5. VALIDATION: No ground truth for evaluating detection quality
   → Solution: Requires domain expert labeling and validation

6. SCALABILITY: In-memory processing limits data volume
   → Solution: Use distributed computing (Spark) for large-scale deployment
""")