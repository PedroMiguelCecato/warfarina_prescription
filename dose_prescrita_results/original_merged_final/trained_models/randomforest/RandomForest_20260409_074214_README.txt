======================================================================
        MODELO SALVO: RandomForest
        ======================================================================

        Data de Salvamento: 2026-04-09 07:42:14
        Versão: 20260409_074214
        Tipo: Modelo

        ARQUIVOS:
        - Modelo:      RandomForest_20260409_074214_model.pkl
        - Parâmetros:  RandomForest_20260409_074214_params.json
        - Metadata:    RandomForest_20260409_074214_metadata.json
        - Diagnósticos: RandomForest_20260409_074214_diagnostics.json

        INFORMAÇÕES DO MODELO:
        - MAE (CV):           1.3671431364167144
        - Features:           19
        - Amostras de Treino: 3976


        COMO CARREGAR E USAR:
```python
        import joblib

        model = joblib.load("dose_prescrita_results\original_merged_final\trained_models\randomforest\RandomForest_20260409_074214_model.pkl")
        predictions = model.predict(X_test)

        # Ou com metadata completo:
        model, metadata = ModelTrainer.load_model_complete(
            base_name="RandomForest_20260409_074214",
            model_dir="dose_prescrita_results/original_merged_final/trained_models/randomforest"
        )
```
        ======================================================================