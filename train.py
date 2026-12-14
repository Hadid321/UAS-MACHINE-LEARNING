"""Train and save trusted pipelines and held-out test metrics, following chapters 3–7."""
from pathlib import Path
import joblib
from ml import load_data, prepare, train_models

if __name__ == '__main__':
    bundle = train_models(prepare(load_data()))
    out = Path(__file__).resolve().parent / 'artifacts'
    out.mkdir(exist_ok=True)
    for i, (name, model) in enumerate(bundle['models'].items(), 1):
        joblib.dump(model, out / f'model_{i}.joblib')
    joblib.dump(bundle['models'][bundle['best']], out / 'best_model.joblib')
    bundle['metrics'].to_csv(out / 'metrics.csv')
    print(bundle['metrics'].round(4).to_string())
    print('Model terbaik berdasarkan CV:', bundle['best'])
