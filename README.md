# Machine Learning Prediction Models

Four end-to-end machine learning projects covering classification, regression and clustering on finance, real estate, biology and healthcare data. Each one runs from cleaning and EDA through model comparison and evaluation.

**Tech stack:** Python, pandas, scikit-learn, XGBoost, TensorFlow, Matplotlib, Seaborn, Plotly

## Projects
| Notebook | Task | Models | Result |
|---|---|---|---|
| `company_bankruptcy_prediction.ipynb` | Classify whether a US company goes bankrupt (group project) | Decision Tree, Random Forest, SVM, with validation and cross-validation | Random Forest with validation was the most robust model |
| `condominium_market_value_prediction.ipynb` | Predict NYC condominium market value (group project) | Linear, SGD, SVR, Random Forest, Gradient Boosting, XGBoost, neural network | Random Forest: R² 0.993, RMSE 0.087 |
| `crab_age_prediction_regression.ipynb` | Predict crab age from physical measurements | Linear, Polynomial, Ridge regression | Polynomial (degree 2) performed best: R² 0.577 |
| `heart_disease_gmm_pca_clustering.ipynb` | Cluster heart-disease patients | Gaussian Mixture Model, PCA (2D/3D visualisation) | Patient clusters visualised with principal components |

## Datasets
Not included. Download them and place them next to the notebooks:
- [American Companies Bankruptcy Prediction](https://www.kaggle.com/datasets/utkarshx27/american-companies-bankruptcy-prediction-dataset) → `american_bankruptcy.csv`
- [NYC DOF Condominium Comparable Rental Income](https://catalog.data.gov/dataset/dof-condominium-comparable-rental-income-in-nyc) → `DOF_Condominium_Comparable_Rental_Income_in_NYC.csv`
- Crab age dataset (modified) → `ModifiedCrabAgePrediction.csv`
- UCI Heart Disease dataset → `Data_info.csv`

## Run
Open a notebook in Google Colab with its badge, upload the dataset, and run the cells in order.
