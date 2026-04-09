======================================================================
        MODELO SALVO: RandomForest
        ======================================================================

        Data de Salvamento: 2026-04-09 06:36:59
        Versão: 20260409_063659
        Tipo: Modelo

        ARQUIVOS:
        - Modelo:      RandomForest_20260409_063659_model.pkl
        - Parâmetros:  RandomForest_20260409_063659_params.json
        - Metadata:    RandomForest_20260409_063659_metadata.json
        - Diagnósticos: RandomForest_20260409_063659_diagnostics.json

        INFORMAÇÕES DO MODELO:
        - MAE (CV):           1.3335278224554854
        - Features:           17
        - Amostras de Treino: 4132


        COMO CARREGAR E USAR:
```python
        import joblib

        model = joblib.load("dose_prescrita_results\original_final\trained_models\randomforest\RandomForest_20260409_063659_model.pkl")
        predictions = model.predict(X_test)

        # Ou com metadata completo:
        model, metadata = ModelTrainer.load_model_complete(
            base_name="RandomForest_20260409_063659",
            model_dir="dose_prescrita_results/original_final/trained_models/randomforest"
        )
```
        ======================================================================