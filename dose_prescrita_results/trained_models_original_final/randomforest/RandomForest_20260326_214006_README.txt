======================================================================
        MODELO SALVO: RandomForest
        ======================================================================

        Data de Salvamento: 2026-03-26 21:40:06
        Versão: 20260326_214006
        Tipo: Modelo

        ARQUIVOS:
        - Modelo:      RandomForest_20260326_214006_model.pkl
        - Parâmetros:  RandomForest_20260326_214006_params.json
        - Metadata:    RandomForest_20260326_214006_metadata.json


        INFORMAÇÕES DO MODELO:
        - MAE (CV):           1.2809137805781026
        - Features:           17
        - Amostras de Treino: 4189


        COMO CARREGAR E USAR:
```python
        import joblib

        model = joblib.load("dose_prescrita_results\trained_models_original_final\randomforest\RandomForest_20260326_214006_model.pkl")
        predictions = model.predict(X_test)

        # Ou com metadata completo:
        model, metadata = ModelTrainer.load_model_complete(
            base_name="RandomForest_20260326_214006",
            model_dir="dose_prescrita_results/trained_models_original_final/randomforest"
        )
```
        ======================================================================