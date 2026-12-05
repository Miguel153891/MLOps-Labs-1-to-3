
import mlflow
import mlflow.pytorch
import optuna

from training.config import (
    EXPERIMENT_NAME,
    MODEL_NAME,
    RANDOM_SEED,
    configure_mlflow,
)
from training.train import train_model

TRIALS = 5
TRIAL_EPOCHS = 2
FINAL_EPOCHS = 5


def objective(trial):
    learning_rate = trial.suggest_float(
        "learning_rate",
        1e-4,
        1e-2,
        log=True,
    )

    batch_size = trial.suggest_categorical(
        "batch_size",
        [16, 32, 64],
    )

    with mlflow.start_run(
        nested=True,
        run_name=f"trial-{trial.number}",
    ):
        mlflow.log_params(
            {
                "trial_number": trial.number,
                "learning_rate": learning_rate,
                "batch_size": batch_size,
                "epochs": TRIAL_EPOCHS,
                "seed": RANDOM_SEED,
                "model": "MobileNetV2",
                "dataset": "Oxford-IIIT Pet",
            }
        )

        _, history = train_model(
            learning_rate=learning_rate,
            batch_size=batch_size,
            epochs=TRIAL_EPOCHS,
            seed=RANDOM_SEED,
            trial=trial,
        )

        return history[-1]["validation_accuracy"]


def main():
    configure_mlflow()
    mlflow.set_experiment(EXPERIMENT_NAME)

    sampler = optuna.samplers.TPESampler(
        seed=RANDOM_SEED,
        n_startup_trials=2,
    )

    pruner = optuna.pruners.MedianPruner(
        n_startup_trials=2,
        n_warmup_steps=1,
    )

    study = optuna.create_study(
        direction="maximize",
        sampler=sampler,
        pruner=pruner,
    )

    # Start the parent run BEFORE optimization so trials are nested under it.
    with mlflow.start_run(run_name="optuna-study"):
        mlflow.log_params(
            {
                "model": "MobileNetV2",
                "sampler": "TPESampler",
                "pruner": "MedianPruner",
                "number_of_trials": TRIALS,
                "epochs_per_trial": TRIAL_EPOCHS,
                "final_training_epochs": FINAL_EPOCHS,
                "seed": RANDOM_SEED,
                "search_space_learning_rate": "1e-4 to 1e-2 (log)",
                "search_space_batch_size": "[16, 32, 64]",
                "tpe_startup_trials": 2,
            }
        )

        study.optimize(
            objective,
            n_trials=TRIALS,
        )

        mlflow.log_metric(
            "best_validation_accuracy",
            study.best_value,
        )

        mlflow.log_params(
            {f"best_{key}": value for key, value in study.best_params.items()}
        )

        trials = study.trials_dataframe()

        mlflow.log_text(
            trials.to_json(orient="records", indent=2),
            "trials.json",
        )

        print("Best validation accuracy:", study.best_value)
        print("Best parameters:", study.best_params)
        print(
            "Pruned trials:",
            sum(
                trial.state == optuna.trial.TrialState.PRUNED
                for trial in study.trials
            ),
        )

        # Retrain the best configuration as a nested run.
        with mlflow.start_run(
            nested=True,
            run_name="best-configuration",
        ):
            mlflow.log_params(
                {
                    "model": "MobileNetV2",
                    "seed": RANDOM_SEED,
                    "epochs": FINAL_EPOCHS,
                    "optimizer": "Adam",
                    "loss": "CrossEntropyLoss",
                    "pretrained_weights": "IMAGENET1K_V1",
                    **study.best_params,
                }
            )

            model, history = train_model(
                learning_rate=study.best_params["learning_rate"],
                batch_size=study.best_params["batch_size"],
                epochs=FINAL_EPOCHS,
                seed=RANDOM_SEED,
            )

            mlflow.pytorch.log_model(
                model,
                artifact_path="model",
                registered_model_name=MODEL_NAME,
                serialization_format="pickle",
            )

            mlflow.log_dict(
                {"epochs": history},
                "training_history.json",
            )


if __name__ == "__main__":
    main()
