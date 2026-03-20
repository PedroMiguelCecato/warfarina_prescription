======================================================================
        MODELO SALVO: RandomForest
        ======================================================================

        Data de Salvamento: 2026-03-20 08:06:03
        Versão: 20260320_080603
        Tipo: Modelo

        ARQUIVOS:
        - Modelo:      RandomForest_20260320_080603_model.pkl
        - Parâmetros:  RandomForest_20260320_080603_params.json
        - Metadata:    RandomForest_20260320_080603_metadata.json


        INFORMAÇÕES DO MODELO:
        - MAE (CV):           1.5388441599386895
        - Features:           7
        - Amostras de Treino: 6146


        COMO CARREGAR E USAR:
```python
        import joblib

        model = joblib.load("dose_prescrita_results\trained_models\randomforest\RandomForest_20260320_080603_model.pkl")
        predictions = model.predict(X_test)

        # Ou com metadata completo:
        model, metadata = ModelTrainer.load_model_complete(
            base_name="RandomForest_20260320_080603",
            model_dir="dose_prescrita_results/trained_models/randomforest"
        )
```
        ======================================================================