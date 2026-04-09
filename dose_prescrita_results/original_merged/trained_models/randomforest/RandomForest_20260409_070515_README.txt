======================================================================
        MODELO SALVO: RandomForest
        ======================================================================

        Data de Salvamento: 2026-04-09 07:05:15
        Versão: 20260409_070515
        Tipo: Modelo

        ARQUIVOS:
        - Modelo:      RandomForest_20260409_070515_model.pkl
        - Parâmetros:  RandomForest_20260409_070515_params.json
        - Metadata:    RandomForest_20260409_070515_metadata.json
        - Diagnósticos: RandomForest_20260409_070515_diagnostics.json

        INFORMAÇÕES DO MODELO:
        - MAE (CV):           1.7995804179411872
        - Features:           9
        - Amostras de Treino: 5173


        COMO CARREGAR E USAR:
```python
        import joblib

        model = joblib.load("dose_prescrita_results\original_merged\trained_models\randomforest\RandomForest_20260409_070515_model.pkl")
        predictions = model.predict(X_test)

        # Ou com metadata completo:
        model, metadata = ModelTrainer.load_model_complete(
            base_name="RandomForest_20260409_070515",
            model_dir="dose_prescrita_results/original_merged/trained_models/randomforest"
        )
```
        ======================================================================