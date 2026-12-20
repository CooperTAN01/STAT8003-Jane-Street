"""Score one model and one information regime on the shared test set."""
import argparse
import duckdb

def evaluate(path, arima=None):
    con = duckdb.connect()
    try:
        con.read_parquet(path.replace(chr(92), "/")).create_view("pred")
        target = "actual" if arima else "y_true"
        prediction = {None: "y_pred", "delayed": "P_Delayed_Adjusted",
                      "immediate": "P_Immediate_Selected"}[arima]
        con.execute(f"""CREATE TEMP VIEW scored AS
            SELECT date_id d, time_id t, symbol_id s, weight::DOUBLE w,
                   {target}::DOUBLE y, {prediction}::DOUBLE p FROM pred""")
        n, keys, dates, symbols, valid, r2, mae, rmse = con.execute("""
            SELECT count(*), count(distinct (d,t,s)), count(distinct d), count(distinct s),
              count(*) filter (where d between 1530 and 1698 and s between 0 and 38
              and t between 0 and 967 and d=floor(d) and s=floor(s) and t=floor(t)
              and isfinite(w) and w>=0 and isfinite(p) and isfinite(y)),
              1-sum(w*(p-y)^2)/nullif(sum(w*y^2),0), avg(abs(p-y)), sqrt(avg((p-y)^2))
            FROM scored""").fetchone()
        if not (n == keys == valid == 6274576 and dates == 169 and symbols == 39 and r2 is not None):
            raise ValueError(f"Check test rows, keys and values: {n=}, {keys=}, {valid=}, {dates=}, {symbols=}")
        return dict(n=n, weighted_R2=r2, MAE=mae, RMSE=rmse)
    finally:
        con.close()

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("path")
    parser.add_argument("--arima", choices=["delayed", "immediate"])
    args = parser.parse_args()
    print(evaluate(args.path, args.arima))
