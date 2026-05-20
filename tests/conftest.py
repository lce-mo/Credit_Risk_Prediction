from __future__ import annotations

import pandas as pd

from src.data_io import RawDataBundle


def make_train_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "id": [1, 2, 3, 4],
            "loanAmnt": [1000.0, 2000.0, None, 4000.0],
            "term": [3, 5, 3, 5],
            "interestRate": [10.0, 12.5, 8.5, 14.0],
            "installment": [30.0, 50.0, 25.0, 80.0],
            "grade": ["A", "B", "C", "A"],
            "subGrade": ["A1", "B2", "C3", "A4"],
            "employmentTitle": [10, 20, 10, 30],
            "employmentLength": ["1 year", "10+ years", "< 1 year", None],
            "homeOwnership": [0, 1, 0, 2],
            "annualIncome": [50000.0, 80000.0, 30000.0, 90000.0],
            "verificationStatus": [0, 1, 2, 1],
            "issueDate": ["2018-01-01", "2018-02-01", "2018-03-01", "2018-04-01"],
            "purpose": [1, 2, 1, 3],
            "postCode": [100, 101, 100, 102],
            "regionCode": [1, 1, 2, 2],
            "dti": [10.0, 20.0, None, 15.0],
            "delinquency_2years": [0, 1, 0, 2],
            "ficoRangeLow": [700, 660, 720, 680],
            "ficoRangeHigh": [704, 664, 724, 684],
            "openAcc": [5, 8, 4, 10],
            "pubRec": [0, 0, 1, 0],
            "pubRecBankruptcies": [0, 0, 1, 0],
            "revolBal": [1000, 2000, 1500, 3000],
            "revolUtil": [20.0, 40.0, None, 55.0],
            "totalAcc": [10, 12, 9, 14],
            "initialListStatus": [0, 1, 0, 1],
            "applicationType": [0, 0, 1, 0],
            "earliesCreditLine": ["Jan-2000", "Feb-2001", "Mar-2002", "Apr-2003"],
            "title": [1, 2, 1, 3],
            "policyCode": [1, 1, 1, 1],
            "n0": [0.0, 1.0, None, 2.0],
            "n1": [1.0, None, 1.0, 3.0],
            "isDefault": [0, 1, 0, 1],
        }
    )


def make_test_frame() -> pd.DataFrame:
    return make_train_frame().drop(columns=["isDefault"]).assign(id=[101, 102, 103, 104])


def make_sample_submit(test: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({"id": test["id"].to_numpy(), "isDefault": [0.5] * len(test)})


def make_raw_data() -> RawDataBundle:
    test = make_test_frame()
    return {
        "train": make_train_frame(),
        "test": test,
        "sample_submit": make_sample_submit(test),
    }
