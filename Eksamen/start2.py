from Eksamen.HW1_extended import HW1

model = HW1(
    data="VARSWE.xlsx",
    sheet_name="Data",
    index_col="Date",
    columns=["GDP", "Inflation", "Interest_rate"],
    exog_columns=["Dummy1", "Dummy2"],
    p=4,
    constant=True
)

model.summary()