# Which Factors Are Associated with Garment Teams Meeting Their Productivity Targets?

A Random Forest and SHAP analysis. Final individual project, *Research Through Data Visualisation*, Faculty of Data Science and Artificial Intelligence, National Economics University.

## 1. Research questions

| | Question |
|---|---|
| RQ1 (Explore) | How does actual productivity compare with targeted productivity, and how does target achievement vary across departments, teams and days of the week? |
| RQ2 (Model) | How accurately can a Random Forest classifier predict whether a team meets its daily target, compared with a Logistic Regression baseline? |
| RQ3 (Explain) | Which factors contribute most to the model's predictions, in which direction, and are they consistent with the patterns found in RQ1? |

## 2. Data

- Productivity Prediction of Garment Employees, UCI Machine Learning Repository, <https://doi.org/10.24432/C51S6D>, licence CC BY 4.0.
- 1,197 rows and 15 columns, 1 January to 11 March 2015. One row is one team in one department on one date.
- Raw file: `data/garments_worker_productivity.csv`. Running the notebook creates the cleaned file `data/garments_clean.csv` (1,196 rows).

## 3. Folder structure

```text
garment-productivity/
├── README.md
├── requirements.txt
├── garment_analysis.ipynb    full analysis
├── data/                     raw CSV file
├── parts/                    sections 1 to 4 split into notebooks, plus overview and conclusion
├── report/                   IEEE paper, figures and make_figures.py
└── slides/                   presentation (slides.tex, slides.pdf), logos, figures
```

`slides/figures/` holds the figures the slides use, so that the slides folder compiles on its own.

## 4. Setup

Python 3.11.9 on Windows 11. In PowerShell, from the project folder:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

## 5. How to run

1. **Full analysis.** Open `garment_analysis.ipynb` in VS Code, select the `.venv` kernel, then **Restart** and **Run All**.
2. **Paper figures.** From the project folder:

   ```powershell
   python report\make_figures.py
   ```

   The script runs sections 1 to 4 of the notebook, writes the figures to `report/figures/` and prints the numbers used in the paper. It does not rewrite the data files.
3. **Part by part (optional).** Run `parts/01` to `parts/04` in order. The robustness checks (section 5) are only in the main notebook. Part 1 creates the cleaned file used by parts 2 to 4.
4. **Slides (optional).** Open `slides/slides.pdf` to present. To rebuild it, run `xelatex slides.tex` twice inside `slides/`, or upload the `slides` folder to Overleaf and choose XeLaTeX.

## 6. Paper items and notebook sections

| Paper item | Notebook section |
|---|---|
| Table I, cleaning decisions | 1.1 to 1.3 |
| Table II, label sensitivity | 2.7 |
| Table III, model performance | 3.1, 3.3, 3.6 |
| Table IV, incentive by department | 4.5 |
| Fig. 3, SHAP worked example | 4.7 |
| Fig. 4 to 6, gap, team, department by day | 2.2, 2.4, 2.6 |
| Fig. 7 and 8, ROC curves and confusion matrices | 3.5, 3.4 |
| Fig. 9 to 11, SHAP importance, summary and dependence | 4.1 to 4.4 |
| Robustness checks (bootstrap, February test, removed variables) | 5.1 to 5.3 |

Fig. 1 and Fig. 2 are drawn only by `report/make_figures.py`.

## 7. Method

- **Label:** `met_target = 1` if actual productivity is at least the targeted productivity.
- **Inputs:** department, day, team, targeted productivity, SMV, overtime, incentive, idle time, idle workers, style changes and number of workers (28 features after one-hot encoding).
- **Split:** train on January and February (984 rows), test on March (212 rows). A stratified random 75/25 split is a secondary check.
- **Models:** majority baseline, Logistic Regression (standardised inputs, `max_iter=1000`), Random Forest (300 trees), `random_state=42`, no hyperparameter search.
- **Explanation:** SHAP `TreeExplainer` on the test set, checked with permutation importance (ROC-AUC, 20 repeats).
- **Robustness (notebook section 5):** bootstrap of the March rows, a January to February split, models without some inputs, simpler alternatives, overfitting, departments, random seeds and label margins.

## 8. Key results

| Result | Value |
|---|---|
| Rows meeting the target | 73.1% |
| Majority baseline, accuracy / F1 | 0.750 / 0.857 |
| Logistic Regression, accuracy / F1 / ROC-AUC | 0.774 / 0.859 / 0.757 |
| Random Forest, accuracy / F1 / ROC-AUC | 0.797 / 0.867 / 0.826 |
| Largest mean absolute SHAP values | incentive 0.101, number of workers 0.058 |

## 9. Limitations

- `wip` is missing for all 506 finishing rows. It is not imputed and not used.
- One row with a target of 0.07 is removed as a suspected entry error (next lowest target: 0.35).
- Rows with actual productivity above 1 (37), fractional worker counts (140) and `wip` above 5,000 (8) are kept. No systematic outlier analysis was done.
- The label is sensitive: a margin of 0.005 lowers the sewing share from 82.9% to 26.5% (finishing 59.7% to 58.7%).
- The recording time of incentive, overtime and idle time is unknown, so the models are not forecasts made before the working day.
- The accuracy gain over the baseline is uncertain (95% bootstrap interval -0.019 to 0.108).
- Without incentive, overtime, idle time and idle workers, Random Forest accuracy equals the baseline (0.750).
- With January for training and February for testing, Logistic Regression had the higher ROC-AUC (0.760 against 0.747).
- Results are associations. Number of workers is closely tied to department (finishing 2 to 28, sewing 26 to 89).

References are listed in the paper.

## 10. Use of generative AI

Generative AI (Claude, Anthropic) assisted with code, result checking, documentation and drafting of the paper. The author is responsible for the content.
