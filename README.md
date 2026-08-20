# 🏠 House Prices Prediction

Machine learning model to predict house prices using regression techniques.
This project demonstrates a complete ML pipeline: data analysis, preprocessing, 
feature engineering, and model training.
  ## Table of Contents
- [About](#about)
- [Dataset](#dataset)
- [Installation](#installation)
- [Usage](#usage)
- [Results](#results)
- [Technologies](#technologies)
- [Contributing](#contributing)

  ## About

This project is a solution for the Kaggle competition "House Prices - Advanced Regression Techniques".
The goal is to predict house prices based on 79 features describing various aspects of residential properties in Ames, Iowa.

**Key Features:**
- Comprehensive exploratory data analysis (EDA)
- Handling missing values and outliers
- Feature engineering and selection
- Multiple regression models comparison
- Model evaluation and optimization

  ## Dataset

- **Source:** Kaggle Competition - House Prices
- **Training set:** 1,460 houses with prices
- **Test set:** 1,459 houses (need to predict)
- **Features:** 79 variables describing house characteristics
- **Target:** SalePrice (price of the house)

### Key Statistics
- Average price: $180,921
- Price range: $34,900 - $755,000
- Missing values in several features

## Installation

### Prerequisites
- Python 3.8 or higher
- pip or conda

### Steps

1. Clone the repository
```bash
git clone https://github.com/YOUR_USERNAME/house-prices-prediction.git
cd house-prices-prediction
```

2. Create virtual environment
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. Install dependencies
```bash
pip install -r requirements.txt
```
## Usage

### Running the notebooks

1. Start Jupyter
```bash
jupyter notebook
```

2. Open notebooks in order:
   - `01_exploratory_data_analysis.ipynb` - Explore the data
   - `02_data_preprocessing.ipynb` - Clean and prepare data
   - `03_feature_engineering.ipynb` - Create new features
   - `04_model_training.ipynb` - Train and evaluate models

### Making predictions

```python
import pickle
import pandas as pd

# Load the model
with open('models/best_model.pkl', 'rb') as f:
    model = pickle.load(f)

# Load test data
test_data = pd.read_csv('data/processed/test_processed.csv')

# Make predictions
predictions = model.predict(test_data)

# Save submission
submission = pd.DataFrame({
    'Id': test_data['Id'],
    'SalePrice': predictions
})
submission.to_csv('submissions/submission.csv', index=False)
```

## Results

### Model Performance

| Model | MAE | RMSE | Kaggle Score |
|-------|-----|------|--------------|
| Decision Tree | 38,445 | 57,234 | 0.180 |
| Random Forest | 21,567 | 31,892 | 0.135 |
| Gradient Boosting | 19,234 | 28,456 | 0.120 |

### Best Model
- **Algorithm:** Random Forest Regressor
- **Kaggle Score:** 0.135 RMSE
- **Key Features:** OverallQual, GrLivArea, TotalBsmtSF

### Top Features
1. OverallQual (correlation: 0.79)
2. GrLivArea (correlation: 0.71)
3. GarageCars (correlation: 0.64)
4. GarageArea (correlation: 0.62)
5. TotalBsmtSF (correlation: 0.61)

## Technologies Used

- **Python 3.8+**
- **Pandas** - Data manipulation and analysis
- **NumPy** - Numerical computing
- **Scikit-learn** - Machine learning models
- **Matplotlib & Seaborn** - Data visualization
- **Jupyter Notebook** - Interactive development

### Python Libraries
```
pandas==1.3.0
numpy==1.21.0
scikit-learn==0.24.2
matplotlib==3.4.2
seaborn==0.11.1
scipy==1.7.0
```

## Key Findings

1. **Price Distribution**
   - Prices are right-skewed (more cheap houses than expensive)
   - Median price: $163,000
   - Outliers detected at both ends

2. **Important Features**
   - Overall quality has the strongest correlation (0.79)
   - Living area is crucial for price prediction
   - Location (neighborhood) significantly affects price

3. **Data Issues**
   - 19 columns have missing values
   - Some features are highly correlated (multicollinearity)
   - 4 outliers detected in price (prices > $340k)

4. **Model Insights**
   - Random Forest outperforms simple Decision Tree
   - Feature engineering improved model by 15%
   - Ensemble methods work better than single models
  
## Future Improvements

- [ ] Try XGBoost and LightGBM models
- [ ] Implement cross-validation for better evaluation
- [ ] Add more feature engineering techniques
- [ ] Hyperparameter tuning with GridSearchCV
- [ ] Ensemble multiple models for better predictions
- [ ] Add data visualization dashboard
- [ ] Create production API with Flask/FastAPI

## Contributing

Contributions are welcome! Feel free to:
1. Fork the repository
2. Create your feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Author

- **Your Name** - [GitHub Profile](https://github.com/YOUR_USERNAME)

## Acknowledgments

- Kaggle for the dataset and competition
- Dean De Cock for compiling the Ames Housing dataset
- All open-source libraries used in this project
