"""
run_pipeline.py
End-to-end runner: generate data → train → evaluate → (optionally) deploy.
"""
import sys
import argparse
from pathlib import Path

SRC = Path(__file__).parent / 'src'
sys.path.insert(0, str(SRC))

DATA_PATH = Path(__file__).parent / 'data' / 'telecom_customers.csv'


def step_generate():
    print("\n[1/3] Generating synthetic telecom dataset …")
    from src.generate_data import generate_telecom_data
    DATA_PATH.parent.mkdir(exist_ok=True)
    df = generate_telecom_data(n=5000)
    df.to_csv(DATA_PATH, index=False)
    print(f"      {len(df):,} rows  |  churn rate: {df['churn'].mean():.1%}")


def step_train():
    print("\n[2/3] Training models …")
    from src.train import main as train_main
    train_main(str(DATA_PATH))


def step_evaluate():
    print("\n[3/3] Evaluating & writing reports …")
    from src.evaluate import main as eval_main
    eval_main()


def step_deploy(project, bucket, region, dry_run):
    print("\n[4/4] Deploying to GCP Vertex AI …")
    from src.deploy_vertex import build_vertex_export, upload_to_gcs, deploy_to_vertex, _print_manual_steps
    build_vertex_export()
    if dry_run:
        artifact_uri = f"gs://{bucket}/churn_model/artifacts"
        _print_manual_steps(project, region, artifact_uri, "churn-predictor")
    else:
        artifact_uri = upload_to_gcs(bucket, project)
        deploy_to_vertex(project, region, artifact_uri)


def main():
    parser = argparse.ArgumentParser(description='Churn Prediction End-to-End Pipeline')
    parser.add_argument('--skip-generate', action='store_true')
    parser.add_argument('--deploy',        action='store_true', help='Deploy to Vertex AI')
    parser.add_argument('--dry-run',       action='store_true', help='Dry-run deploy (print steps)')
    parser.add_argument('--project',  default='your-gcp-project')
    parser.add_argument('--bucket',   default='your-gcs-bucket')
    parser.add_argument('--region',   default='us-central1')
    args = parser.parse_args()

    print("=" * 56)
    print("  Telecom Churn Prediction — Full ML Pipeline")
    print("=" * 56)

    if not args.skip_generate:
        step_generate()

    step_train()
    step_evaluate()

    if args.deploy or args.dry_run:
        step_deploy(args.project, args.bucket, args.region, args.dry_run)

    print("\n✅  Pipeline complete.")
    print("   Reports  →  reports/")
    print("   Models   →  models/")


if __name__ == '__main__':
    main()
