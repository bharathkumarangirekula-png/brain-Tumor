import argparse
import os
import pandas as pd
from agent import StrokeRiskAgent


def main():
    p = argparse.ArgumentParser(description="Run Stroke Risk Agent on a CSV file")
    p.add_argument("--input", "-i", required=True, help="Input CSV file with patient records")
    p.add_argument("--output", "-o", default="predictions.csv", help="Output CSV file to write predictions")
    p.add_argument("--monitor", "-m", default="monitoring_records.csv", help="Monitoring records CSV (will be appended)")
    args = p.parse_args()

    if not os.path.exists(args.input):
        raise FileNotFoundError(f"Input file not found: {args.input}")

    df = pd.read_csv(args.input)

    agent = StrokeRiskAgent()
    out = agent.predict_df(df)

    out.to_csv(args.output, index=False)
    print(f"Wrote predictions to {args.output}")

    report_df = agent.generate_report_rows(out)
    appended = agent.append_monitoring(report_df, path=args.monitor)
    print(f"Appended {len(report_df)} records to {args.monitor} (total {len(appended)}).")


if __name__ == "__main__":
    main()
