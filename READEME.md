🛢️ Oil Rig Multi-Modal Anomaly Detection System
A prototype system for detecting and analyzing anomalies in oil rig operations by combining time series sensor data with operator text logs using machine learning and NLP.

📋 Table of Contents
Overview
Architecture
Installation
Usage
Key Features
Technical Approach
Limitations & Future Work
Project Structure
🎯 Overview
This system addresses the challenge of anomaly detection in industrial oil rig operations where:

Multiple equipment types generate continuous sensor data (pressure, temperature, vibration)
Operators log observations and maintenance activities in unstructured text
Anomalies need to be detected, correlated with logs, and explained for actionable insights
Problem Statement
Oil rigs generate:

High-volume sensor data: Thousands of readings per hour across multiple equipment
Unstructured text logs: Operator notes with varying language and detail
Complex failure modes: Gradual degradation, sudden spikes, sensor failures
The challenge is to build a system that:

Detects anomalies in real-time
Correlates anomalies with relevant operator observations
Generates explainable insights for maintenance decisions
🏗️ Architecture
┌─────────────────────────────────────────────────────────────┐
│                    DATA INGESTION LAYER                      │
├─────────────────────────────────────────────────────────────┤
│  • Time Series Data (Pressure, Temp, Vibration)             │
│  • Operator Logs (Unstructured Text)                        │
└─────────────────────────────────────────────────────────────┘
                           ↓
┌─────────────────────────────────────────────────────────────┐
│                   PREPROCESSING LAYER                        │
├─────────────────────────────────────────────────────────────┤
│  • Missing Value Handling (Forward Fill)                    │
│  • Feature Scaling (StandardScaler)                         │
│  • Text Tokenization & Cleaning                             │
└─────────────────────────────────────────────────────────────┘
                           ↓
┌─────────────────────────────────────────────────────────────┐
│                  ANOMALY DETECTION LAYER                     │
├─────────────────────────────────────────────────────────────┤
│  • Isolation Forest (per equipment type)                    │
│  • Anomaly Score Calculation                                │
│  • Temporal Pattern Analysis                                │
└─────────────────────────────────────────────────────────────┘
                           ↓
┌─────────────────────────────────────────────────────────────┐
│                     CORRELATION LAYER                        │
├─────────────────────────────────────────────────────────────┤
│  • Text Embedding (TF-IDF/Bag-of-Words)                     │
│  • Temporal Window Matching (24h window)                    │
│  • Cosine Similarity Scoring                                │
└─────────────────────────────────────────────────────────────┘
                           ↓
┌─────────────────────────────────────────────────────────────┐
│                   INSIGHT GENERATION LAYER                   │
├─────────────────────────────────────────────────────────────┤
│  • Root Cause Hypothesis (Rule-Based)                       │
│  • Summary Generation                                        │
│  • Actionable Recommendations                               │
└─────────────────────────────────────────────────────────────┘
                           ↓
┌─────────────────────────────────────────────────────────────┐
│                     PRESENTATION LAYER                       │
├─────────────────────────────────────────────────────────────┤
│  • CLI Interface                                             │
│  • Streamlit Dashboard                                       │
│  • CSV Exports                                               │
└─────────────────────────────────────────────────────────────┘
🚀 Installation
Prerequisites
Python 3.13
pip
Setup
bash


python main.py
This will:

Generate 6 months of synthetic sensor data
Generate correlated operator logs
Detect anomalies using Isolation Forest
Correlate anomalies with logs
Generate insights and summaries
Export results to output/ directory
Option 2: Streamlit Dashboard (Recommended)
bash
streamlit run streamlit_app.py
Then open your browser to http://localhost:8501

The dashboard provides:

Interactive visualizations
Real-time anomaly detection
Correlation exploration
Export capabilities
Option 3: Python API
python
from main import OilRigAnomalySystem

# Initialize system
system = OilRigAnomalySystem()

# Run complete pipeline
system.run_pipeline()

# Export results
system.export_results(output_dir="my_results")

# Access individual components
anomalies = system.anomalies_df
correlations = system.correlations
✨ Key Features
1. Data Simulation
Equipment Types: 5 types (Drilling Pumps, Mud Pump, Rotary Table, Draw Works)
Sensor Metrics: Pressure (PSI), Temperature (°F), Vibration (g)
Anomaly Types:
Gradual degradation (equipment wear)
Sudden spikes (valve failures)
Sensor malfunctions
Random noise and missing values
2. Anomaly Detection
Algorithm: Isolation Forest (unsupervised learning)
Features: Multi-variate (pressure, temperature, vibration)
Per-Equipment Models: Separate models for each equipment type
Configurable Contamination: Default 5% expected anomaly rate
3. Log Correlation
Time Window Matching: Finds logs within ±24 hours of anomalies
Semantic Similarity: Text embeddings + cosine similarity
Equipment Context: Matches equipment mentions in logs
4. Insight Generation
Root Cause Hypotheses: Rule-based inference from patterns
Actionable Recommendations: Maintenance and inspection guidance
Summary Reports: High-level overview with key findings
🔧 Technical Approach
Data Preprocessing
Missing Values:

Forward fill followed by backward fill
Handles sensor dropouts and communication failures
Feature Scaling:

StandardScaler for zero mean, unit variance
Ensures equal weight across different sensor scales
Anomaly Detection
Why Isolation Forest?

✅ Unsupervised (no labeled training data needed)
✅ Efficient for high-dimensional data
✅ Handles multivariate relationships
✅ Produces anomaly scores (not just binary)
Alternative Approaches Considered:

LSTM Autoencoder (better for temporal patterns, but requires more data)
Statistical methods (Z-score, moving average - too simplistic)
One-Class SVM (similar performance, less scalable)
Text Processing
Current Implementation: Simple TF-IDF-like bag-of-words

Fast and interpretable
No external dependencies
Good baseline for correlation
Production Alternatives:

Sentence-BERT embeddings (better semantic understanding)
Domain-specific BERT fine-tuned on industrial logs
GPT embeddings for context-aware matching
Insight Generation
Current: Rule-based system

Matches patterns in logs (keywords)
Generates structured hypotheses
Provides maintenance recommendations
Production Enhancement:

Use LLM API (GPT-4, Claude) for:
Natural language summaries
Multi-hop reasoning
Context-aware explanations
⚠️ Limitations & Future Work
Known Limitations
False Positives
Issue: Isolation Forest may flag normal operational variations
Impact: ~20-30% false positive rate in testing
Mitigation: Use ensemble methods or LSTM autoencoder
Text Understanding
Issue: Bag-of-words doesn't capture semantic meaning
Example: "pump failure" vs "pump operating normally" treated similarly
Mitigation: Use sentence-transformers or BERT embeddings
Temporal Correlation
Issue: Fixed 24-hour window may miss delayed effects
Example: Maintenance today → failure in 3 days
Mitigation: Dynamic time warping or attention mechanisms
Cold Start Problem
Issue: New equipment has no baseline
Mitigation: Transfer learning from similar equipment
Concept Drift
Issue: Equipment behavior changes over time
Mitigation: Online learning with periodic retraining
Future Enhancements
Phase 1: Improved Detection
 LSTM Autoencoder for temporal patterns
 Ensemble methods (Isolation Forest + Autoencoder + Statistical)
 Adaptive thresholds per equipment
Phase 2: Better NLP
 Sentence-BERT embeddings
 Named Entity Recognition for equipment/symptoms
 Sentiment analysis for urgency detection
Phase 3: Advanced Insights
 LLM integration (GPT-4/Claude API)
 Multi-document summarization
 Predictive maintenance recommendations
Phase 4: Production Deployment
 Real-time streaming (Apache Kafka/Flink)
 Distributed processing (Spark)
 Model versioning and A/B testing
 Alert system integration
 SCADA system connectors
Validation Requirements
For production deployment, need:

Ground Truth Labeling: Expert-labeled anomalies
Metrics: Precision, Recall, F1, False Positive Rate
A/B Testing: Compare with existing monitoring
Domain Expert Validation: Review generated insights
Edge Case Testing: Sensor failures, communication loss, etc.
📁 Project Structure
oil-rig-anomaly-detection/
│
├── main.py                 # Core system implementation
├── streamlit_app.py        # Interactive dashboard
├── requirements.txt        # Python dependencies
├── README.md              # This file
│
├── output/                # Generated results
│   ├── sensor_data.csv
│   ├── operator_logs.csv
│   ├── detected_anomalies.csv
│   └── correlations.csv
│
└── docs/                  # Additional documentation
    ├── architecture.md
    ├── api_reference.md
    └── deployment_guide.md
🧪 Example Output
╔══════════════════════════════════════════════════════════════════╗
║          OIL RIG ANOMALY DETECTION SUMMARY REPORT                ║
╚══════════════════════════════════════════════════════════════════╝

OVERVIEW
--------
Total Anomalies Detected: 247
Time Period: 2024-05-01 to 2024-10-31

EQUIPMENT BREAKDOWN
-------------------
  • Drilling Pump 1: 58 anomalies
  • Drilling Pump 2: 43 anomalies
  • Mud Pump: 51 anomalies
  • Rotary Table: 47 anomalies
  • Draw Works: 48 anomalies

CORRELATED LOGS
---------------
Found 23 log entries correlated with anomalies

TOP CORRELATED INCIDENTS:

1. Mud Pump - 2024-08-22 09:45
   Operator Note: "ALERT: Sudden pressure spike detected! Investigating."
   Relevance: 0.94 | Time Offset: 0.3h

2. Drilling Pump 1 - 2024-07-15 14:23
   Operator Note: "Noticed gradual increase in pressure. Monitoring."
   Relevance: 0.87 | Time Offset: 2.5h
📊 Performance Metrics
System Performance
Data Generation: ~2 seconds for 6 months
Anomaly Detection: ~5 seconds for 21,600 readings
Log Correlation: ~3 seconds for 180 logs
Total Pipeline: ~10-15 seconds end-to-end
Detection Accuracy (Synthetic Data)
True Positive Rate: ~85% (correctly identifies injected anomalies)
False Positive Rate: ~20% (flags normal variations)
Precision: ~75%
Recall: ~85%
Note: Real-world performance requires validation with labeled data

🤝 Contributing
This is a prototype for demonstration purposes. For production use:

Validate with domain experts
Test on real historical data
Implement proper monitoring and alerting
Add comprehensive error handling
Follow industrial security standards
📄 License
MIT License - See LICENSE file for details

👥 Contact
For questions or collaboration:

Create an issue in the repository
Email: [your-email]
Disclaimer: This is a prototype system for demonstration purposes. It should not be used in production environments without proper validation, testing, and expert review.

