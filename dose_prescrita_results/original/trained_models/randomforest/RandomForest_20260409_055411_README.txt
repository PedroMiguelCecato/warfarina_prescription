======================================================================
        MODELO SALVO: RandomForest
        ======================================================================

        Data de Salvamento: 2026-04-09 05:54:11
        Versão: 20260409_055411
        Tipo: Modelo

        ARQUIVOS:
        - Modelo:      RandomForest_20260409_055411_model.pkl
        - Parâmetros:  RandomForest_20260409_055411_params.json
        - Metadata:    RandomForest_20260409_055411_metadata.json
        - Diagnósticos: RandomForest_20260409_055411_diagnostics.json

        INFORMAÇÕES DO MODELO:
        - MAE (CV):           1.5940442033605995
        - Features:           7
        - Amostras de Treino: 5471


        COMO CARREGAR E USAR:
```python
        import joblib

        model = joblib.load("dose_prescrita_results\original\trained_models\randomforest\RandomForest_20260409_055411_model.pkl")
        predictions = model.predict(X_test)

        # Ou com metadata completo:
        model, metadata = ModelTrainer.load_model_complete(
            base_name="RandomForest_20260409_055411",
            model_dir="dose_prescrita_results/original/trained_models/randomforest"
        )
```
        ======================================================================