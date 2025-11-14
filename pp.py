import json
import pandas as pd

with open("feature_columns.json","r") as f:
    FEATURE_COLUMNS = json.load(f)

def preprocess_input(input_dict):
    """
    Prepare a single-row DataFrame from input_dict according to FEATURE_COLUMNS.
    Expects keys for numeric fields and categorical strings like JobRole, BusinessTravel, Department, EducationField, MaritalStatus.
    """
    # default zeros
    row = {col: 0 for col in FEATURE_COLUMNS}
    # numeric fields
    numeric_fields = ['Age','DailyRate','DistanceFromHome','Education','EnvironmentSatisfaction','HourlyRate',
                      'JobInvolvement','JobLevel','JobSatisfaction','MonthlyIncome','MonthlyRate','NumCompaniesWorked',
                      'PercentSalaryHike','PerformanceRating','RelationshipSatisfaction','StockOptionLevel',
                      'TotalWorkingYears','TrainingTimesLastYear','WorkLifeBalance','YearsAtCompany',
                      'YearsInCurrentRole','YearsSinceLastPromotion','YearsWithCurrManager']
    for nf in numeric_fields:
        if nf in input_dict and input_dict[nf] is not None:
            try:
                row[nf] = float(input_dict[nf])
            except:
                row[nf] = 0.0

    # Gender: accept 'Male'/'Female' or 1/0
    if 'Gender' in input_dict:
        g = input_dict['Gender']
        if isinstance(g, str):
            row['Gender'] = 1 if g.strip().lower().startswith('m') else 0
        else:
            try:
                row['Gender'] = int(g)
            except:
                row['Gender'] = 0

    # OverTime mapping: Yes->1, No->0
    if 'OverTime' in input_dict:
        ot = input_dict['OverTime']
        if isinstance(ot, str):
            row['OverTime'] = 1 if ot.strip().lower().startswith('y') else 0
        else:
            try:
                row['OverTime'] = int(ot)
            except:
                row['OverTime'] = 0

    # One-hot categories mapping helpers
    def set_onehot(prefix, value):
        if not value:
            return
        key = prefix + "_" + value.replace(" ", "_")
        if key in row:
            row[key] = 1

    set_onehot("BusinessTravel", input_dict.get("BusinessTravel", None))
    set_onehot("Department", input_dict.get("Department", None))
    set_onehot("EducationField", input_dict.get("EducationField", None))
    set_onehot("JobRole", input_dict.get("JobRole", None))
    set_onehot("MaritalStatus", input_dict.get("MaritalStatus", None))

    df = pd.DataFrame([row], columns=FEATURE_COLUMNS)
    return df
