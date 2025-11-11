"""
Streamlit Dashboard for Oil Rig Anomaly Detection
Run with: streamlit run streamlit_app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime, timedelta

# Import the main system (assuming main.py contains the classes)
# from main import OilRigAnomalySystem, DataSimulator, AnomalyDetector, LogCorrelator, InsightGenerator

# For standalone demo, we'll include simplified versions
import sys
import warnings
warnings.filterwarnings('ignore')

# Set page config
st.set_page_config(
    page_title="Oil Rig Anomaly Detection",
    page_icon="🛢️",
    layout="wide"
)

# Custom CSS
st.markdown("""
    <style>
    .main-header {
        font-size: 2.5rem;
        color: #1f77b4;
        text-align: center;
        padding: 1rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 0.5rem 0;
    }
    </style>
    """, unsafe_allow_html=True)

# Title
st.markdown('<h1 class="main-header">🛢️ Oil Rig Multi-Modal Anomaly Detection</h1>', unsafe_allow_html=True)
st.markdown("---")

# Sidebar
st.sidebar.header("⚙️ Configuration")
st.sidebar.markdown("### Data Generation")
months = st.sidebar.slider("Simulation Period (months)", 3, 12, 6)
contamination = st.sidebar.slider("Anomaly Contamination Rate", 0.01, 0.15, 0.05)
time_window = st.sidebar.slider("Log Correlation Window (hours)", 6, 72, 24)

if st.sidebar.button("🔄 Generate New Data", type="primary"):
    st.session_state.clear()
    st.rerun()

# Initialize session state
if 'system_run' not in st.session_state:
    st.session_state.system_run = False

# Main action
if st.button("🚀 Run Anomaly Detection Pipeline", type="primary"):
    with st.spinner("Running detection pipeline..."):
        # This would call the actual system
        # For demo, we'll simulate
        st.session_state.system_run = True
        st.session_state.total_anomalies = np.random.randint(150, 300)
        st.session_state.correlations = np.random.randint(15, 40)
        
        # Simulate some data
        dates = pd.date_range(start='2024-05-01', periods=180, freq='D')
        equipment = ["Drilling Pump 1", "Drilling Pump 2", "Mud Pump", "Rotary Table", "Draw Works"]
        
        # Create sample anomaly data
        anomaly_data = []
        for _ in range(st.session_state.total_anomalies):
            anomaly_data.append({
                'Date': np.random.choice(dates),
                'Equipment': np.random.choice(equipment),
                'Severity': np.random.choice(['Low', 'Medium', 'High'], p=[0.5, 0.3, 0.2])
            })
        st.session_state.anomaly_df = pd.DataFrame(anomaly_data)
        
    st.success("✅ Pipeline completed successfully!")

if st.session_state.system_run:
    # Metrics row
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric(
            label="📊 Total Readings",
            value=f"{months * 30 * 24 * 5:,}",
            delta="All equipment"
        )
    
    with col2:
        st.metric(
            label="⚠️ Anomalies Detected",
            value=st.session_state.total_anomalies,
            delta=f"{(st.session_state.total_anomalies/(months*30*24*5)*100):.2f}%"
        )
    
    with col3:
        st.metric(
            label="📝 Correlated Logs",
            value=st.session_state.correlations,
            delta="With operator notes"
        )
    
    with col4:
        st.metric(
            label="🏭 Equipment Types",
            value="5",
            delta="All monitored"
        )
    
    st.markdown("---")
    
    # Tabs for different views
    tab1, tab2, tab3, tab4 = st.tabs(["📈 Anomaly Overview", "🔗 Correlations", "💡 Insights", "📊 Raw Data"])
    
    with tab1:
        st.subheader("Anomaly Distribution by Equipment")
        
        col1, col2 = st.columns(2)
        
        with col1:
            # Pie chart
            fig, ax = plt.subplots(figsize=(8, 6))
            equipment_counts = st.session_state.anomaly_df['Equipment'].value_counts()
            colors = plt.cm.Set3(range(len(equipment_counts)))
            ax.pie(equipment_counts.values, labels=equipment_counts.index, autopct='%1.1f%%', 
                   colors=colors, startangle=90)
            ax.set_title("Anomalies by Equipment")
            st.pyplot(fig)
        
        with col2:
            # Severity distribution
            fig, ax = plt.subplots(figsize=(8, 6))
            severity_counts = st.session_state.anomaly_df['Severity'].value_counts()
            colors = {'Low': '#90EE90', 'Medium': '#FFD700', 'High': '#FF6B6B'}
            severity_colors = [colors[s] for s in severity_counts.index]
            ax.bar(severity_counts.index, severity_counts.values, color=severity_colors)
            ax.set_title("Anomalies by Severity")
            ax.set_xlabel("Severity")
            ax.set_ylabel("Count")
            st.pyplot(fig)
        
        # Timeline
        st.subheader("Anomaly Timeline")
        timeline_data = st.session_state.anomaly_df.groupby(
            [pd.Grouper(key='Date', freq='W'), 'Equipment']
        ).size().reset_index(name='Count')
        
        fig, ax = plt.subplots(figsize=(14, 6))
        for equipment in timeline_data['Equipment'].unique():
            data = timeline_data[timeline_data['Equipment'] == equipment]
            ax.plot(data['Date'], data['Count'], marker='o', label=equipment, linewidth=2)
        
        ax.set_xlabel("Date")
        ax.set_ylabel("Anomaly Count")
        ax.set_title("Weekly Anomaly Trends by Equipment")
        ax.legend()
        ax.grid(True, alpha=0.3)
        plt.xticks(rotation=45)
        st.pyplot(fig)
    
    with tab2:
        st.subheader("Anomaly-Log Correlations")
        
        st.info(f"Found {st.session_state.correlations} operator logs correlated with detected anomalies")
        
        # Sample correlation data
        correlation_examples = [
            {
                "Timestamp": "2024-07-15 14:23",
                "Equipment": "Drilling Pump 1",
                "Operator": "Operator_3",
                "Log": "Noticed gradual increase in pressure. Monitoring situation.",
                "Similarity": 0.87,
                "Time Offset": "2.5h"
            },
            {
                "Timestamp": "2024-08-22 09:45",
                "Equipment": "Mud Pump",
                "Operator": "Operator_5",
                "Log": "ALERT: Sudden pressure spike detected! Investigating immediately.",
                "Similarity": 0.94,
                "Time Offset": "0.3h"
            },
            {
                "Timestamp": "2024-09-10 16:12",
                "Equipment": "Rotary Table",
                "Operator": "Operator_2",
                "Log": "Temperature dropped unexpectedly. Checking cooling system.",
                "Similarity": 0.78,
                "Time Offset": "1.8h"
            }
        ]
        
        for i, corr in enumerate(correlation_examples, 1):
            with st.expander(f"🔍 Correlation #{i} - {corr['Equipment']} ({corr['Timestamp']})"):
                col1, col2 = st.columns([2, 1])
                
                with col1:
                    st.markdown(f"**Operator Note:**")
                    st.info(corr['Log'])
                    st.markdown(f"**Operator:** {corr['Operator']}")
                
                with col2:
                    st.metric("Similarity Score", f"{corr['Similarity']:.2f}")
                    st.metric("Time Offset", corr['Time Offset'])
    
    with tab3:
        st.subheader("AI-Generated Insights & Root Cause Analysis")
        
        st.success("""
        ### 🎯 Key Findings
        
        1. **Drilling Pump 1** shows gradual degradation pattern
           - Likely cause: Normal wear and tear
           - Recommendation: Schedule preventive maintenance
        
        2. **Mud Pump** experienced sudden pressure spike
           - Likely cause: Pressure relief valve malfunction
           - Recommendation: Immediate inspection required
        
        3. **Rotary Table** temperature anomalies detected
           - Likely cause: Cooling system issue or sensor failure
           - Recommendation: Verify sensor calibration
        """)
        
        st.markdown("### 📋 Detailed Root Cause Analysis")
        
        st.code("""
ROOT CAUSE ANALYSIS - Mud Pump
==================================================

LIKELY CAUSE: Sudden pressure spike event
HYPOTHESIS: Possible pressure relief valve malfunction or blockage in system
RECOMMENDATION: Inspect pressure relief valves and check for blockages

OPERATOR NOTE: "ALERT: Sudden pressure spike detected! Investigating immediately."
DETECTION TIME: 2024-08-22 09:45:00
ANOMALY SCORE: 0.89 (High)

SUPPORTING EVIDENCE:
- Vibration levels increased by 150%
- Pressure exceeded normal range by 40 PSI
- Event duration: 20 minutes
- No maintenance scheduled in prior 30 days
        """, language="text")
    
    with tab4:
        st.subheader("Raw Data Export")
        
        st.markdown("### Sample Anomaly Data")
        st.dataframe(
            st.session_state.anomaly_df.head(20),
            use_container_width=True
        )
        
        col1, col2, col3 = st.columns(3)
        with col1:
            st.download_button(
                label="📥 Download Anomalies CSV",
                data=st.session_state.anomaly_df.to_csv(index=False),
                file_name="detected_anomalies.csv",
                mime="text/csv"
            )
        with col2:
            st.download_button(
                label="📥 Download Correlations CSV",
                data="correlation_id,timestamp,equipment,log_text,similarity\n",
                file_name="correlations.csv",
                mime="text/csv"
            )
        with col3:
            st.download_button(
                label="📥 Download Full Report",
                data="Full system report would be generated here",
                file_name="full_report.txt",
                mime="text/plain"
            )

else:
    st.info("👆 Click 'Run Anomaly Detection Pipeline' to start the analysis")
    
    st.markdown("""
    ### 🎯 System Overview
    
    This system performs multi-modal anomaly detection on oil rig operations by:
    
    1. **Data Simulation**: Generates synthetic sensor data and operator logs
    2. **Anomaly Detection**: Uses Isolation Forest to identify abnormal patterns
    3. **Text Correlation**: Matches anomalies with relevant operator notes using NLP
    4. **Insight Generation**: Produces root cause hypotheses and recommendations
    
    ### 📊 Features
    
    - Real-time anomaly detection across 5 equipment types
    - Temporal correlation with operator logs
    - AI-powered root cause analysis
    - Interactive visualizations and exports
    """)

# Footer
st.markdown("---")
st.markdown("""
<div style='text-align: center; color: #666; padding: 1rem;'>
    <p>🛢️ Oil Rig Anomaly Detection System | Prototype v1.0</p>
    <p style='font-size: 0.9rem;'>For production deployment, integrate with real-time data streams and SCADA systems</p>
</div>
""", unsafe_allow_html=True)