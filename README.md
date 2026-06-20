@'
# 🌾 Crop Recommendation System

An AI-powered crop recommendation system that helps farmers choose the best crop based on soil and climate parameters. Supports SDG 2: Zero Hunger.

## 🌟 Features

- **AI-Powered Predictions**: Uses Random Forest algorithm for accurate crop recommendations
- **Real Agricultural Data**: Trained on scientifically accurate crop requirements
- **Interactive Dashboard**: Left sidebar with crop categories, seasonal alerts, and weather forecast
- **User-Friendly Interface**: Clean, responsive design with real-time feedback
- **Print Results**: Download recommendations as printable format
- **REST API**: Programmatic access to predictions

## 🎯 Supported Crops

| Category | Crops |
|----------|-------|
| Cereals | Rice, Wheat, Maize |
| Cash Crops | Sugarcane, Cotton |
| Oilseeds | Groundnut |
| Spices | Turmeric, Pepper |
| Millets | Jowar, Bajra |

## 📊 Input Parameters

| Parameter | Range | Unit |
|-----------|-------|------|
| Nitrogen (N) | 0-300 | kg/ha |
| Phosphorus (P) | 0-150 | kg/ha |
| Potassium (K) | 0-300 | kg/ha |
| Soil pH | 4.5-8.5 | - |
| Rainfall | 0-2500 | mm/year |
| Temperature | 5-45 | °C |

## 🚀 Quick Start

### Prerequisites

- Python 3.8+
- pip (Python package manager)

### Installation

```bash
# Clone the repository
git clone https://github.com/YOUR_USERNAME/crop-recommendation-system.git
cd crop-recommendation-system

# Create virtual environment
python -m venv venv

# Activate virtual environment
# On Windows:
venv\Scripts\activate
# On Mac/Linux:
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Generate dataset and train model
python data/generate_dataset.py

# Run the application
python app.py