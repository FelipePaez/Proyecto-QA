"""Experimentos reproducibles del Resultado 3 con las vistas locales completas."""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'app'))

from model_provenance import write_json
from almacenamiento import data_path
from model_services import evaluate_model, sentiment
from model_training import train_model


SENTIMENT_CASES = [
    ('es', 'La explicación fue clara y el ejemplo útil.', 'positive'),
    ('es', 'El procedimiento fue confuso y frustrante.', 'negative'),
    ('es', 'El trabajo se entrega el viernes.', 'neutral'),
    ('es', 'No entendí y el tema fue difícil.', 'negative'),
    ('es', 'Al final me gustó mucho la actividad.', 'positive'),
    ('es', 'El material estuvo excelente... tanto que me dormí.', 'negative'),
    ('en', 'The explanation was helpful and clear.', 'positive'),
    ('en', 'The instructions were confusing and frustrating.', 'negative'),
    ('en', 'The quiz contains ten questions.', 'neutral'),
    ('en', 'The instructions were not clear.', 'negative'),
    ('en', 'That walkthrough made sense to me.', 'positive'),
    ('en', 'The forum did not open in my browser.', 'neutral'),
]


def experiment(root, dataset, external, task, algorithm, target):
    print(f'Ajuste {algorithm}: {dataset}. Evaluación independiente: {external}.', flush=True)
    training = train_model(root, dataset, {'task': task, 'model': algorithm, 'target': target,
                                           'features': 'similarities_and_text' if task == 'regression' else 'text'})
    report = evaluate_model(root, training['model_id'], external)
    print(f"{report['records']} registros externos. {report['metrics']}", flush=True)
    fields = ('model_id', 'model_version', 'dataset', 'view_sha256', 'artifact_sha256', 'model',
              'features', 'train_records', 'test_records', 'metrics', 'baseline', 'score_scale')
    return {'training': {key: training[key] for key in fields}, 'external_evaluation': report}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results-dir', type=Path, default=data_path('preparados'))
    parser.add_argument('--report', type=Path, required=True)
    args = parser.parse_args()
    experiments = [experiment(args.results_dir, 'mohler_v1.0', 'mohler_v2.0', 'regression', algorithm, 'score')
                   for algorithm in ('ridge', 'random_forest')]
    experiments.append(experiment(args.results_dir, 'boolq_train', 'boolq_dev', 'classification',
                                  'logistic_regression', 'answer_text'))
    cases = [{'language': language, 'text': text, 'expected': expected,
              'predicted': sentiment(text, language)['label']} for language, text, expected in SENTIMENT_CASES]
    write_json(args.report, {'experiments': experiments, 'sentiment': {'cases': cases,
               'matches': sum(case['expected'] == case['predicted'] for case in cases),
               'sample_size': len(cases), 'sample_type': 'Ejemplos redactados para una prueba funcional del servicio.'}})


if __name__ == '__main__':
    main()
