import pandas as pd
import random

df = pd.read_csv("output.csv")

diseases = df.iloc[:,0].unique()
genes = df["Gene ID"].unique()

positive_pairs = set(
    zip(df.iloc[:,0], df["Gene ID"])
)

negative_pairs = set()

while len(negative_pairs) < len(positive_pairs):

    d = random.choice(diseases)
    g = random.choice(genes)

    if (d, g) not in positive_pairs:
        negative_pairs.add((d, g))

negative_df = pd.DataFrame(
    list(negative_pairs),
    columns=["Disease ID", "Gene ID"]
)

negative_df["label"] = 0

positive_df = df.iloc[:, [0,2]].copy()
positive_df.columns = ["Disease ID", "Gene ID"]
positive_df["label"] = 1

final_df = pd.concat(
    [positive_df, negative_df],
    ignore_index=True
)

final_df.to_csv("training_data.csv", index=False)

print(final_df.head())
print(final_df["label"].value_counts())