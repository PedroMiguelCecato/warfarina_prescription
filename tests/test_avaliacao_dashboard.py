"""Ensaios da avaliação com dados e estimadores exclusivamente sintéticos."""

import math
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import nbformat
import numpy as np
import pandas as pd

import avaliacao_final_utils as av


RAIZ = Path(__file__).resolve().parents[1]


class EstimadorSintetico:
    def __init__(self, dataset, nome):
        self.dataset = dataset
        self.nome = nome
        self.chamadas = 0
        self.feature_names_in_ = np.array(av.FEATURES[dataset])
        self.feature_importances_ = np.zeros(len(self.feature_names_in_))
        self.named_steps = {"model": SimpleNamespace(coef_=-np.arange(len(self.feature_names_in_)))}
        self.booster_ = self
        self.feature_names = self.feature_names_in_.tolist()

    def predict(self, matriz):
        self.chamadas += 1
        if list(matriz) != self.feature_names:
            raise AssertionError("Ordem de features incompatível com a fixture.")
        ajuste = 1.0 if self.dataset == av.CLEAN else -0.75
        if self.nome == "elasticnet":
            ajuste -= 4.0
        return matriz["dose_atual"].to_numpy() + ajuste

    def feature_name(self):
        return self.feature_names

    def feature_importance(self, importance_type):
        if importance_type != "gain":
            raise AssertionError("A fixture aceita somente gain.")
        return self.feature_importances_

    def get_booster(self):
        return self

    def get_score(self, importance_type):
        if importance_type != "gain":
            raise AssertionError("A fixture aceita somente gain.")
        return {}


def consultas_sinteticas():
    clean = pd.DataFrame({
        "record_id": [f"R{i:06d}" for i in range(1, 6)],
        "paciente": ["P0001", "P0001", "P0002", "P0003", "P0003"],
        "test_data": pd.to_datetime(["2026-01-01", "2026-01-01", "2026-02-01", "2026-03-01", "2026-03-02"]),
        "fonte_dados": ["HM", "HM", "HNE", "HM", "HM"],
        "dose_prescrita": [0.0, 30.0, 45.0, 50.0, 10.0],
        "dose_atual": [2.5, 31.25, 45.0, 51.0, 12.0],
        "inr": [1.99, 2.0, 3.0, 3.01, 2.5],
        "inr_min": 2.0,
        "inr_max": 3.0,
        "inr_medio_alvo": 2.5,
        "inr_medio_erro": [0.51, 0.5, -0.5, -0.51, 0.0],
    }).astype(dict.fromkeys(av.IDS, "string"))
    incremented = clean.iloc[:3].copy()
    incremented["history_count"] = [4, 4, 6]
    incremented["history_latest_date"] = incremented["test_data"] - pd.Timedelta(days=1)
    incremented["month"] = incremented["test_data"].dt.month
    for feature in av.FEATURES[av.INCREMENTED][7:]:
        incremented[feature] = 2.0
    return {av.CLEAN: clean, av.INCREMENTED: incremented}


def manifesto_sintetico(testes):
    return pd.DataFrame({
        "paciente": pd.Series(["P0001", "P0002", "P0003", "P0004"], dtype="string"),
        "fonte_dados": pd.Series(["HM", "HNE", "HM", "HM"], dtype="string"),
        "partition": ["test", "test", "test", "train"],
        **{f"n_{dataset}": [int(quadro["paciente"].eq(p).sum()) for p in ("P0001", "P0002", "P0003")] + [1]
           for dataset, quadro in testes.items()},
    })


def protocolo_sintetico(testes):
    protocolo = av.validar_protocolo(RAIZ)
    for escopo, dataset in ((av.ESCOPOS_BASE[av.CLEAN], av.CLEAN), (av.ESCOPOS_BASE[av.INCREMENTED], av.INCREMENTED),
                            (av.PAREADO, av.INCREMENTED)):
        quadro = testes[dataset]
        protocolo["escopos"][escopo].update(registros=len(quadro), pacientes=quadro["paciente"].nunique())
    return protocolo


def contratos_sinteticos(testes, protocolo):
    return {
        "datasets": {
            dataset: {
                "colunas": list(quadro),
                "schema": av._schema_tabela(quadro),
                "test": {
                    **protocolo["escopos"][av.ESCOPOS_BASE[dataset]],
                    "sha256": av._hash_registros(quadro),
                },
            }
            for dataset, quadro in testes.items()
        }
    }


class MetricasTest(unittest.TestCase):
    def test_regressao_com_zero_sinais_tolerancia_e_quantis(self):
        valores = av.calcular_metricas([0, 1, 2, 3], [-1.25, 2.25, 2, 7], ["a", "a", "b", "b"])
        esperados = {
            "n_consultas": 4, "n_pacientes": 2, "mae": 1.625, "rmse": math.sqrt(19.125 / 4), "r2": -2.825,
            "bias": 1.0, "mediana_erro_absoluto": 1.25, "p90_erro_absoluto": 3.175, "p95_erro_absoluto": 3.5875,
            "pct_subestimacao": 25.0, "pct_superestimacao": 50.0, "pct_igualdade": 25.0,
            "pct_erro_absoluto_le_1_25": 75.0,
        }
        for metrica, esperado in esperados.items():
            self.assertAlmostEqual(valores[metrica], esperado, msg=metrica)

    def test_r2_indefinido_e_grupo_vazio(self):
        self.assertTrue(math.isnan(av.calcular_metricas([0, 0], [0, 2], ["a", "b"])["r2"]))
        self.assertTrue(math.isnan(av.calcular_metricas([3], [3], ["a"])["r2"]))
        metricas = av.calcular_metricas([], [], [])
        self.assertEqual(metricas["n_consultas"], 0)
        self.assertEqual(metricas["n_pacientes"], 0)
        self.assertTrue(all(math.isnan(metricas[c]) for c in av.CAMPOS_METRICAS))

    def test_bootstrap_inclui_multiplicidade_e_peso_por_consulta(self):
        erros = [np.array([[1, 3], [5, 7]]), np.array([[10, 12]])]
        sorteios = np.array([[0, 0], [0, 1], [1, 1]])
        esperado = np.vstack([np.concatenate([erros[i] for i in escolha]).mean(axis=0) for escolha in sorteios])
        obtido = av._maes_reamostrados(np.vstack([e.sum(axis=0) for e in erros]), np.array([2, 1]), sorteios)
        np.testing.assert_array_equal(esperado, obtido)
        np.testing.assert_array_equal(obtido[:, 1] - obtido[:, 0], [2, 2, 2])


class ContratosTest(unittest.TestCase):
    def setUp(self):
        self.testes = consultas_sinteticas()
        self.protocolo = protocolo_sintetico(self.testes)
        self.pacientes = manifesto_sintetico(self.testes)
        self.config = contratos_sinteticos(self.testes, self.protocolo)

    def validar_clean(self, quadro):
        av._validar_holdout(quadro, av.CLEAN, self.config["datasets"][av.CLEAN],
                           self.pacientes, self.protocolo["escopos"]["clean_completa"])

    def test_holdout_identifica_id_duplicado(self):
        quadro = self.testes[av.CLEAN].copy()
        quadro.loc[1, "record_id"] = quadro.loc[0, "record_id"]
        with self.assertRaisesRegex(av.ErroAvaliacao, "record_id duplicado"):
            self.validar_clean(quadro)

    def test_holdout_bloqueia_paciente_compartilhado_com_treino(self):
        quadro = self.testes[av.CLEAN].copy()
        quadro.loc[0, "paciente"] = "P0004"
        with self.assertRaisesRegex(av.ErroAvaliacao, "paciente compartilhado com treino"):
            self.validar_clean(quadro)

    def test_holdout_bloqueia_schema_e_hash_invalidos(self):
        quadro = self.testes[av.CLEAN].copy()
        with self.assertRaisesRegex(av.ErroAvaliacao, "schema"):
            self.validar_clean(quadro.drop(columns="inr"))
        quadro.loc[0, av.TARGET] = 15.0
        with self.assertRaisesRegex(av.ErroAvaliacao, "hash canônico"):
            self.validar_clean(quadro)

    def test_rejeita_features_fora_de_ordem(self):
        quadro = self.testes[av.CLEAN]
        with self.assertRaisesRegex(av.ErroAvaliacao, "ordem de features"):
            av.construir_X(quadro, av.CLEAN, tuple(reversed(av.FEATURES[av.CLEAN])))
        self.assertEqual(tuple(av.construir_X(quadro, av.CLEAN, av.FEATURES_CLEAN)), av.FEATURES_CLEAN)

    def test_pacote_confere_ordem_de_features_dos_metadados(self):
        dataset, nome = av.CLEAN, "elasticnet"
        rel = av._pasta_modelo(dataset, nome)
        config = {"datasets": {dataset: {"train": {"sha256": "fixture", "registros": 6}}},
                  "seed": 42, "n_splits": 5}
        params = {"hiperparametros": {}, "fixos_cv": {}, "fixos_fit_final": {}}
        metadata = {
            "modelo": nome, "dataset": dataset, "estimador": "Pipeline", "target": av.TARGET, "modo": "oficial",
            "features": list(reversed(av.FEATURES[dataset])), "split_id": av.SPLIT_ID, "sha256_treino": "fixture",
            "n_registros_treino": 6, "seed": 42, "n_splits": 5, **params,
        }
        with av._pasta_temporaria(RAIZ, ".avaliacao-fixture-") as raiz:
            (raiz / rel).mkdir(parents=True)
            arquivos = []
            for arquivo, conteudo in (("metadata.json", metadata), ("params.json", params)):
                dados = av._json_canonico(conteudo)
                (raiz / rel / arquivo).write_bytes(dados)
                arquivos.append({"caminho": (rel / arquivo).as_posix(), "sha256": av._hash_bytes(dados)})
            with self.assertRaisesRegex(av.ErroAvaliacao, "features divergente"):
                av.validar_pacote_modelo(raiz, dataset, nome, config, {"arquivos": arquivos})

    def test_pareamento_rejeita_alvo_ou_dose_atual_diferentes(self):
        for coluna in (av.TARGET, "dose_atual"):
            with self.subTest(coluna=coluna):
                testes = {d: quadro.copy() for d, quadro in self.testes.items()}
                testes[av.INCREMENTED].loc[0, coluna] += 1e-13
                with self.assertRaisesRegex(av.ErroAvaliacao, f"Pareamento inconsistente em {coluna}"):
                    av.validar_pareamento(testes, self.protocolo["escopos"][av.PAREADO])

    def test_estratos_inclusivos_e_cortes_congelados(self):
        ids = av.validar_pareamento(self.testes, self.protocolo["escopos"][av.PAREADO])
        quadro = av.preparar_consultas(self.testes, ids, self.protocolo)[av.CLEAN]
        self.assertEqual(quadro["faixa_inr"].tolist(), ["abaixo", "dentro", "dentro", "acima", "dentro"])
        self.assertEqual(quadro["faixa_dose"].tolist(), ["baixa", "baixa", "media", "alta", "baixa"])
        self.assertEqual(quadro["elegivel_pareado"].tolist(), [True, True, True, False, False])

    def test_auditoria_rejeita_hash_round_split_e_acesso(self):
        with av._pasta_temporaria(RAIZ, ".avaliacao-fixture-") as raiz:
            caminho = raiz / av.AUDITORIA
            caminho.parent.mkdir(parents=True)
            inventario = av._inventario_oficial()
            self.assertEqual(len(inventario), 90)
            entradas = []
            for rel, (modelo, dataset) in inventario.items():
                artefato = raiz / rel
                artefato.parent.mkdir(parents=True, exist_ok=True)
                artefato.write_bytes(b"fixture")
                entradas.append({
                    "caminho": rel, "sha256": av._hash_bytes(b"fixture"), "tamanho_bytes": 7,
                    "modelo": modelo, "dataset": dataset,
                })
            manifesto = {
                "arquivos": entradas, "versao_manifesto": 1, "algoritmo_hash": "SHA-256",
                "id_rodada_sha256": av.ROUND_ID, "split_id": av.SPLIT_ID,
            }
            for campo, erro in (("id_rodada_sha256", "Round ID"), ("split_id", "Split ID")):
                caminho.write_bytes(av._json_canonico({**manifesto, campo: "divergente"}))
                with self.assertRaisesRegex(av.ErroAvaliacao, erro):
                    av.validar_manifesto_auditoria(raiz)
            conteudo = av._json_canonico(manifesto)
            caminho.write_bytes(conteudo)
            with patch.object(av, "AUDITORIA_SHA256", av._hash_bytes(conteudo)):
                self.assertEqual(len(av.validar_manifesto_auditoria(raiz)["arquivos"]), 90)
                artefato.write_bytes(b"alterou")
                with self.assertRaisesRegex(av.ErroAvaliacao, "SHA-256 divergente"):
                    av.validar_manifesto_auditoria(raiz)
                with patch.object(av, "_hash_arquivo", side_effect=PermissionError("Acesso negado")):
                    with self.assertRaisesRegex(av.ErroAvaliacao, "0/90 artefatos verificados"):
                        av.validar_manifesto_auditoria(raiz)

    def test_protocolo_rejeita_corte_modificado(self):
        with av._pasta_temporaria(RAIZ, ".avaliacao-fixture-") as raiz:
            protocolo = av.validar_protocolo(RAIZ)
            protocolo["regras_dose"]["q1"] += 1
            caminho = raiz / av.PROTOCOLO
            caminho.parent.mkdir()
            caminho.write_bytes(av._json_canonico(protocolo))
            with self.assertRaisesRegex(av.ErroAvaliacao, "versão congelada"):
                av.validar_protocolo(raiz)


class PublicacaoTest(unittest.TestCase):
    def setUp(self):
        self.raiz = self.enterContext(av._pasta_temporaria(RAIZ, ".avaliacao-fixture-"))
        self.destino = self.raiz / av.DESTINO
        self.destino.parent.mkdir()
        self.testes = consultas_sinteticas()
        self.protocolo = protocolo_sintetico(self.testes)
        self.manifesto = {"timestamp_auditoria": "2026-01-01T00:00:00+00:00", "arquivos": []}
        self.ambiente = {"python": "fixture"}
        self.modelos = {chave: EstimadorSintetico(*chave) for chave in av.PACOTES}

    def inferir(self):
        return av.gerar_predicoes_oficiais(
            self.destino, self.testes, self.modelos, self.protocolo, self.manifesto, self.ambiente
        )

    def calcular(self, predicoes):
        ids = av.validar_pareamento(self.testes, self.protocolo["escopos"][av.PAREADO])
        consultas = av.preparar_consultas(self.testes, ids, self.protocolo)
        analise = av.organizar_predicoes_por_escopo(consultas, predicoes)
        return av.montar_tabelas(
            consultas, predicoes, av.calcular_metricas_teste(analise), av.calcular_metricas_por_paciente(analise),
            av.calcular_metricas_por_estrato(analise, self.protocolo), av.calcular_comparacao_pareada(analise),
            av.bootstrap_por_paciente(analise, self.protocolo), av.extrair_interpretacao(self.modelos)
        )

    def publicar(self, tabelas):
        return av.publicar_resultados(self.destino, tabelas, self.protocolo, self.manifesto, self.ambiente)

    def test_baseline_pareamento_e_bootstrap_deterministico(self):
        predicoes, existente = self.inferir()
        self.assertIsNone(existente)
        self.assertEqual(sum(m.chamadas for m in self.modelos.values()), 8)
        for dataset, quadro in predicoes.items():
            baseline = quadro.loc[quadro["modelo"].eq(av.BASELINE)]
            np.testing.assert_array_equal(baseline["predito"], self.testes[dataset]["dose_atual"])
        self.assertLess(predicoes[av.CLEAN]["predito"].min(), 0)
        tabelas = self.calcular(predicoes)
        pares = tabelas["comparacao_pareada_registros.csv"]
        foco = pares.loc[pares["modelo"].eq("randomforest") & pares["record_id"].eq("R000001")].iloc[0]
        self.assertEqual(foco["delta_erro"], -1.75)
        self.assertTrue(pares.loc[pares["modelo"].eq(av.BASELINE), "delta_erro"].eq(0).all())
        resumo = tabelas["comparacao_pareada_pacientes.csv"]
        paciente = resumo.loc[resumo["modelo"].eq("randomforest") & resumo["paciente"].eq("P0001")].iloc[0]
        self.assertEqual(paciente["n_consultas"], 2)
        self.assertEqual(paciente["mae_incremented"] - paciente["mae_clean"], paciente["delta_mae"])
        bootstrap = tabelas["bootstrap_metricas.csv"]
        pd.testing.assert_frame_equal(bootstrap, self.calcular(predicoes)["bootstrap_metricas.csv"])
        delta_baseline = bootstrap.loc[
            bootstrap["estimando"].eq("incremented_vs_clean") & bootstrap["modelo_a"].eq(av.BASELINE)
        ]
        self.assertEqual(len(delta_baseline), 1)
        self.assertTrue(delta_baseline[["estimativa_mg", "ic_inf_mg", "ic_sup_mg"]].eq(0).all().all())
        contraste = bootstrap.loc[bootstrap["estimando"].eq("algoritmo_vs_algoritmo")
                                  & bootstrap["modelo_a"].eq("randomforest") & bootstrap["modelo_b"].eq("lightgbm")]
        self.assertEqual(len(contraste), 4)
        self.assertTrue(contraste[["estimativa_mg", "ic_inf_mg", "ic_sup_mg"]].eq(0).all().all())

    def test_retomada_reutiliza_checkpoints_e_publicacao_valida(self):
        predicoes, _ = self.inferir()
        reabertas, _ = self.inferir()
        for dataset in av.DATASETS:
            pd.testing.assert_frame_equal(predicoes[dataset], reabertas[dataset], check_dtype=False)
        self.assertEqual({m.chamadas for m in self.modelos.values()}, {1})
        publicada = self.publicar(self.calcular(predicoes))
        self.assertEqual(publicada.manifesto["status"], av.CONCLUIDA)
        self.assertEqual(len(publicada.tabelas), 11)
        self.assertFalse(av._staging(self.destino).exists())
        sem_predicoes, existente = self.inferir()
        self.assertIsNone(sem_predicoes)
        self.assertEqual(existente.manifesto, publicada.manifesto)
        self.assertEqual(self.publicar({}).manifesto, publicada.manifesto)
        self.assertEqual({m.chamadas for m in self.modelos.values()}, {1})

    def test_csv_preserva_float64_na_fronteira_da_tolerancia(self):
        valores = np.array([np.nextafter(1.25, -np.inf), 1.25, np.nextafter(1.25, np.inf), np.pi, -1e-100])
        with patch.object(self.modelos[av.CLEAN, "elasticnet"], "predict", return_value=valores):
            predicoes, _ = self.inferir()
        publicada = self.publicar(self.calcular(predicoes))
        quadro = publicada.tabelas["predicoes_teste_clean.csv"]
        relidos = quadro.loc[quadro["modelo"].eq("elasticnet")].sort_values("record_id")["predito"]
        np.testing.assert_array_equal(valores.view(np.uint64), relidos.to_numpy().view(np.uint64))

    def test_interrupcao_ambigua_nao_repete_chamada(self):
        estimador = self.modelos[av.CLEAN, "randomforest"]
        with patch.object(estimador, "predict", side_effect=RuntimeError("fixture interrompida")) as chamada:
            with self.assertRaisesRegex(RuntimeError, "fixture interrompida"):
                self.inferir()
            with self.assertRaisesRegex(av.ErroAvaliacao, "interrompida ou ambígua"):
                self.inferir()
            chamada.assert_called_once()
        self.assertFalse(self.destino.exists())
        self.assertEqual(self.modelos[av.CLEAN, "elasticnet"].chamadas, 1)
        self.assertEqual(self.modelos[av.CLEAN, "lightgbm"].chamadas, 0)

    def test_publicacao_incompleta_ou_corrompida_bloqueia_inferencia(self):
        self.destino.mkdir()
        with self.assertRaisesRegex(av.ErroAvaliacao, "manifest.json"):
            self.inferir()
        self.destino.rmdir()
        predicoes, _ = self.inferir()
        tabelas = self.calcular(predicoes)
        sem_bootstrap = {k: v for k, v in tabelas.items() if k != "bootstrap_metricas.csv"}
        with self.assertRaisesRegex(av.ErroAvaliacao, "incompleto"):
            self.publicar(sem_bootstrap)
        self.assertFalse(self.destino.exists())
        self.publicar(tabelas)
        with (self.destino / "metricas_teste.csv").open("ab") as arquivo:
            arquivo.write(b"corrompido")
        with self.assertRaisesRegex(av.ErroAvaliacao, "tamanho ou SHA-256 divergente"):
            self.inferir()
        self.assertEqual({m.chamadas for m in self.modelos.values()}, {1})

    def test_notebook_celulas_run_all_e_reuso_apenas_com_xlsx_sinteticos(self):
        config = contratos_sinteticos(self.testes, self.protocolo)
        pacientes = manifesto_sintetico(self.testes)
        for dataset, quadro in self.testes.items():
            caminho = self.raiz / self.protocolo["datasets"][dataset]["holdout"]
            caminho.parent.mkdir(parents=True)
            quadro.to_excel(caminho, index=False, sheet_name="dados")
        notebook = nbformat.read(RAIZ / "avaliacao_final.ipynb", as_version=4)
        nbformat.validate(notebook)
        codigo = [compile(c.source, f"avaliacao_final.ipynb:{i}", "exec")
                  for i, c in enumerate(notebook.cells, 1) if c.cell_type == "code"]
        with (
            patch("pathlib.Path.cwd", return_value=self.raiz),
            patch("IPython.display.display"),
            patch.object(av, "validar_protocolo", return_value=self.protocolo),
            patch.object(av, "validar_ambiente", return_value=self.ambiente),
            patch.object(av, "validar_manifesto_auditoria", return_value=self.manifesto),
            patch.object(av, "carregar_split_validado", return_value=(config, pacientes)),
            patch.object(av, "validar_pacote_modelo", side_effect=lambda raiz, d, m, *_: SimpleNamespace(
                metadata={"features": av.FEATURES[d]}, chave=(d, m))),
            patch.object(av, "carregar_modelo_validado", side_effect=lambda p: self.modelos[p.chave]) as carregar,
            patch.object(av, "carregar_testes_validados", wraps=av.carregar_testes_validados) as ler_testes,
            patch("builtins.print"),
        ):
            primeira, segunda = {}, {}
            for estado in (primeira, segunda):
                for celula in codigo:
                    exec(celula, estado)
        self.assertEqual(primeira["publicacao"].manifesto, segunda["publicacao"].manifesto)
        self.assertEqual(segunda["publicacao"].manifesto["status"], av.CONCLUIDA)
        self.assertEqual(carregar.call_count, 8)
        ler_testes.assert_called_once()
        self.assertEqual({m.chamadas for m in self.modelos.values()}, {1})


if __name__ == "__main__":
    unittest.main()
