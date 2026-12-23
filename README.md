# Movie Recommendation System Using Collaborative Filtering and SVD

## Overview

This project implements a personalized movie recommender using collaborative filtering and Singular Value Decomposition (SVD). It uses explicit ratings in `data/Movie_Ratings.xlsx` to learn latent user and movie preferences, predict unseen ratings and recommend the highest-scoring movies.

The primary model is matrix factorization:

\[
R \approx U\Sigma V^T
\]

The project is designed as a B.Tech-level data science notebook and includes data inspection, exploratory analysis, preprocessing, model training, evaluation and both existing-user and cold-start recommendation workflows.

## Problem Statement

Given observed user-movie ratings, predict a user's rating for movies they have not watched and generate a personalized Top-N list. The system supports:

- Users already present in the rating data.
- Newly onboarded users who provide initial ratings.

## Objectives

- Analyze the MovieLens-derived workbook and its relationships.
- Build a sparse user-item rating matrix.
- Treat missing ratings as unobserved, not as ratings of zero.
- Use user-mean centering and sparse SVD to learn latent factors.
- Evaluate held-out ratings with RMSE and MAE.
- Generate recommendations for existing users.
- Project a new user's preferences into the learned item factor space.

## Dataset Description

The workbook contains four sheets:

| Sheet | Dimensions | Purpose |
|---|---:|---|
| `movies` | 1,682 x 20 | Movie ID, title and binary genre indicators |
| `users` | 943 x 4 | User ID, age, gender and occupation |
| `ratings` | 100,000 x 3 | `User_ID`, `Movie_ID` and explicit `Rating` |
| `citation` | 3 x 1 | Source attribution |

Observed ratings range from 1 to 5. The data has no missing values, duplicate `Movie_ID` or `User_ID` values, duplicate user-movie rating pairs, unknown rating IDs or out-of-range ratings.

The user-item matrix has 943 rows and 1,682 columns. It contains 100,000 observed ratings and 1,486,126 missing entries, giving a sparsity of 93.6953%.

## Technologies Used

- Python
- pandas
- NumPy
- Matplotlib
- Seaborn
- SciPy `svds`
- scikit-learn
- Jupyter Notebook
- openpyxl

## Algorithm

The workbook's observed ratings are split into 80% training and 20% held-out testing before matrix construction. The training ratings are user-mean centered:

\[
C_{ui}=R_{ui}-\mu_u
\]

Unobserved centered entries remain zero in the sparse matrix. SciPy sparse SVD with 20 latent factors returns the user factors, singular values and movie factors. The reconstruction is converted back to the rating scale by restoring user means and clipping predictions to 1-5.

For a new user, the system validates at least three distinct initial movie preferences and rejects duplicate movie IDs rather than silently combining conflicting ratings. Initial ratings are centred using the new user's own mean, consistent with the user-mean-centering approach used by the trained SVD model. The system then solves a least-squares projection into the learned item latent-factor space.

## Project Structure

```text
Movie-Recommender-Collaborative-Filtering/
├── data/
│   └── Movie_Ratings.xlsx
├── notebooks/
│   └── Movie_Recommender.ipynb
├── README.md
├── requirements.txt
└── .gitignore
```

## Installation

Run the following from the project root:

```powershell
python -m pip install -r requirements.txt
```

## Running the Notebook

Start Jupyter:

```powershell
jupyter notebook
```

Open `notebooks/Movie_Recommender.ipynb` and select **Restart & Run All**, or execute it from the project root:

```powershell
jupyter nbconvert --to notebook --execute notebooks\Movie_Recommender.ipynb --output Movie_Recommender.ipynb --ExecutePreprocessor.timeout=600
```

The notebook resolves `data/Movie_Ratings.xlsx` relative to the project root whether it is started from the project directory or the `notebooks` directory.

## Key Findings and Actual Evaluation Results

The 20 latent-factor SVD model was evaluated only on the 20,000 held-out ratings:

| Model | RMSE | MAE |
|---|---:|---:|
| User-mean baseline | 1.0417 | 0.8346 |
| SVD matrix factorization | 0.9875 | 0.7816 |

The SVD model produced lower RMSE and MAE than the user-mean baseline on the held-out test set. This is an improvement, but the absolute errors should be interpreted in the original 1-5 rating scale.

The exploratory analysis shows that:

- Ratings are concentrated above the midpoint, with 4 being a common score.
- A small set of movies receives the largest number of ratings.
- User activity is uneven, and several users have substantially more training evidence than others.
- Drama and comedy are among the most frequently represented genre indicators.
- The user-item matrix is highly sparse, which makes mean-centering and latent factorization necessary for prediction.

## Limitations

- Explicit-rating data is sparse and does not capture unselected movies as negative preferences.
- User-mean centering assumes that missing entries should contribute no centered information.
- Cold-start quality depends on the number and representativeness of initial ratings.
- A rating-wise split may place separate interactions from the same user or movie in both training and testing.
- Popular movies and active users receive stronger evidence in the model than sparse ones.

## Future Scope

- Perform cross-validation over latent ranks and regularization choices.
- Compare against regularized matrix factorization or established recommender baselines.
- Include per-user and per-movie coverage information.
- Add an interactive input workflow for initial new-user ratings.
- Explore implicit-feedback and time-aware collaborative filtering.
