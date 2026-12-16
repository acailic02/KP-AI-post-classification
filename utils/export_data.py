import os

import pandas as pd
from dotenv import load_dotenv
from sqlalchemy import URL, create_engine


def export_data(path="data/raw.parquet"):
    load_dotenv()
    url = URL.create(
        "mysql+pymysql",
        username=os.environ["DB_USER"],
        password=os.environ["DB_PASSWORD"],
        host=os.environ["DB_HOST"],
        port=int(os.environ["DB_PORT"]),
        database=os.environ["DB_NAME"],
        query={"charset": "utf8mb4"},
    )
    df = pd.read_sql("SELECT * FROM ml_dataset", create_engine(url))
    os.makedirs("data", exist_ok=True)
    df.to_parquet(path, index=False)
    print(f"Sačuvano {len(df)} redova u {path}")


if __name__ == "__main__":
    export_data()
