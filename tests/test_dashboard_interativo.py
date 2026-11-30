"""Contratos da interface, derivação histórica e isolamento da simulação."""

from datetime import date
import json
from pathlib import Path
import shutil
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from plotly.graph_objects import Figure

import avaliacao_final_utils as av
import dashboard_views as views
import dashboard_widgets as widgets
import simulacao_caso as sim


RAIZ = Path(__file__).resolve().parents[1]
PUBLICACAO = RAIZ / av.DESTINO
CASO = dict(zip(av.FEATURES_CLEAN, (35, 2.375, 2, 3, 2.5, -0.125)))
HISTORICO = [
    {"data": date(2025, 12, dia), "ordem": ordem, "inr": inr, "dose_atual": dose}
    for dia, ordem, inr, dose in [(8, 1, 1.8, 25), (12, 2, 2.0, 30), (12, 3, 2.1, 31), (26, 4, 2.3, 32)]
]
DATA = date(2026, 1, 2)


class TestPublicacaoDashboard(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dashboard = views.carregar_publicacao_dashboard(RAIZ)

    def test_leitura_unica_e_sem_inferencia(self):
        with patch.object(pd, "read_csv", wraps=pd.read_csv) as ler, \
                patch.object(av, "carregar_modelo_validado", side_effect=AssertionError("Modelo carregado")), \
                patch.object(av, "bootstrap_por_paciente", side_effect=AssertionError("Bootstrap reexecutado")), \
                patch.object(av, "calcular_comparacao_pareada", side_effect=AssertionError("Pareado recalculado")):
            dashboard = views.carregar_publicacao_dashboard(RAIZ)
            self.assertEqual(ler.call_count, 11)
            self.assertEqual(len({chamada.args[0] for chamada in ler.call_args_list}), 11)
            for base in av.DATASETS:
                consultas = views.filtrar_consultas(dashboard, base, faixa_inr="dentro")
                dados = views.predicoes_recorte(dashboard, base, consultas)
                views.fig_residuos(dados)
                views.obter_metricas_recorte(dados)
            self.assertEqual(ler.call_count, 11)

    def _manifesto_com_id_invalido(self, campo, rotulo):
        with av._pasta_temporaria(RAIZ, ".dashboard-fixture-") as destino:
            manifesto = json.loads((PUBLICACAO / "manifest.json").read_bytes())
            manifesto[campo] = "0" * 64
            (destino / "manifest.json").write_text(json.dumps(manifesto), encoding="utf-8")
            with self.assertRaisesRegex(av.ErroAvaliacao, rotulo):
                views.validar_publicacao_dashboard(RAIZ, destino)

    def test_round_id_invalido(self):
        self._manifesto_com_id_invalido("round_id", "Round ID")

    def test_split_id_invalido(self):
        self._manifesto_com_id_invalido("split_id", "Split ID")

    def test_hash_divergente_mesmo_tamanho(self):
        with av._pasta_temporaria(RAIZ, ".dashboard-fixture-") as pasta:
            destino = pasta / "publicacao"
            shutil.copytree(PUBLICACAO, destino)
            tabela = destino / "metricas_teste.csv"
            tabela.write_bytes(tabela.read_bytes().replace(b"clean_completa", b"clean_modifica", 1))
            with self.assertRaisesRegex(av.ErroAvaliacao, "SHA-256 divergente"):
                views.validar_publicacao_dashboard(RAIZ, destino)

    def test_denominadores_e_baseline(self):
        for escopo, (registros, pacientes, linhas) in zip(views.ESCOPOS, [(1471, 100, 5), (1119, 73, 5), (1119, 73, 10)]):
            with self.subTest(escopo=escopo):
                dados = views.metricas_oficiais(self.dashboard, escopo)
                self.assertEqual(len(dados), linhas)
                self.assertEqual(set(dados.n_consultas), {registros})
                self.assertEqual(set(dados.n_pacientes), {pacientes})
                self.assertIn(av.BASELINE, set(dados.modelo))
        delta = views.obter_ic(self.dashboard, av.PAREADO, "incremented_vs_clean")
        linha = delta.loc[delta["modelo_a"].eq(av.BASELINE)].iloc[0]
        self.assertEqual(linha["estimativa_mg"], 0)
        self.assertEqual((linha["ic_inf_mg"], linha["ic_sup_mg"]), (0, 0))

    def test_filtro_sem_resultado(self):
        consultas = views.filtrar_consultas(self.dashboard, av.CLEAN, paciente="P9999")
        previsoes = views.predicoes_recorte(self.dashboard, av.CLEAN, consultas)
        self.assertTrue(consultas.empty)
        self.assertTrue(views.obter_metricas_recorte(previsoes).empty)
        self.assertIn(views.SEM_REGISTROS, views.fig_residuos(previsoes).to_json())

    def test_paciente_e_consulta(self):
        pacientes = self.dashboard.por_paciente[av.CLEAN]
        for n in (1, 2):
            paciente = next(p for p, posicoes in pacientes.items() if len(posicoes) == n)
            with self.subTest(consultas=n):
                consultas, previsoes, metricas = views.obter_visao_paciente(self.dashboard, av.CLEAN, paciente)
                self.assertEqual((len(consultas), len(previsoes), len(metricas)), (n, n * 5, 5))
                self.assertEqual(len(views.tabela_cronologica(consultas, previsoes)), n)
                identificador = consultas.index[0]
                dados, tabela = views.obter_detalhe_consulta(self.dashboard, av.CLEAN, identificador, paciente=paciente)
                self.assertEqual(dados["record_id"], identificador)
                self.assertEqual(set(tabela.modelo), set(av.COMPARADORES))
                self.assertEqual(tabela.loc[tabela.modelo.eq(av.BASELINE), "predito"].iloc[0], dados["dose_atual"])
                self.assertIsNone(views.obter_detalhe_consulta(self.dashboard, av.CLEAN, identificador, paciente="P9999")[0])
        self.assertTrue(views.obter_visao_paciente(self.dashboard, av.CLEAN, None)[0].empty)

    def test_metricas_e_cdf_do_recorte(self):
        consultas = views.filtrar_consultas(self.dashboard, av.CLEAN, faixa_inr="dentro")
        dados = views.predicoes_recorte(self.dashboard, av.CLEAN, consultas, [av.BASELINE])
        quadro = views.obter_metricas_recorte(dados).iloc[0]
        oficial = views.obter_estratos(self.dashboard, av.CLEAN, "inr", [av.BASELINE])
        oficial = oficial[oficial.nivel.eq("dentro")].iloc[0]
        for metrica in views.METRICAS:
            self.assertAlmostEqual(quadro[metrica], oficial[metrica])
        curva = views.fig_cdf_erros(dados).data[0]
        i = np.where(curva.x == av.TOLERANCIA)[0].item()
        self.assertEqual(curva.y[i], quadro.pct_erro_absoluto_le_1_25)

    def test_histograma_inclui_residuos_extremos(self):
        residuos = [-50.0, 0.0, 80.0]
        predicoes = pd.DataFrame({"modelo": av.BASELINE, "residuo": residuos})
        histograma = views.fig_histograma_residuos(predicoes).data[0]
        np.testing.assert_array_equal(histograma.x, residuos)
        intervalos = histograma.xbins
        self.assertLess(intervalos.start, min(residuos))
        self.assertGreater(intervalos.end, max(residuos))
        self.assertAlmostEqual((intervalos.end - intervalos.start) / intervalos.size, 34)

    def test_figuras_plotly(self):
        d = self.dashboard
        base = av.CLEAN
        paciente = next(iter(d.por_paciente[base]))
        c, y, _ = views.obter_visao_paciente(d, base, paciente)
        consulta, detalhe = views.obter_detalhe_consulta(d, base, c.index[0])
        escopo = av.ESCOPOS_BASE[base]
        metricas = views.metricas_oficiais(d, escopo)
        ic = views.obter_ic(d, escopo, "MAE")
        distribuicao = d.tabelas["comparacao_pareada_registros.csv"]
        interpretacao = d.tabelas["interpretacao_modelos.csv"]
        figuras = (
            views.fig_ranking_metricas(metricas), views.fig_mae_intervalos(ic),
            views.fig_real_predito(y[y.modelo.isin([av.BASELINE, "xgboost"])]), views.fig_residuos(y),
            views.fig_histograma_residuos(y), views.fig_cdf_erros(y), views.fig_distribuicao_erros(y),
            views.fig_estratos(views.obter_estratos(d, base, "inr"), "inr", "bias"),
            views.fig_comparacao_pareada(views.obter_ic(d, av.PAREADO, "incremented_vs_clean")),
            views.fig_distribuicao_pareada(distribuicao[distribuicao.modelo.eq("elasticnet")]),
            views.fig_trajetoria_paciente(c, y), views.fig_doses_consulta(detalhe, consulta[av.TARGET]),
            views.fig_interpretacao_modelo(interpretacao, base, "elasticnet", 5),
            views.fig_discordancia_modelos(detalhe),
        )
        for figura in figuras:
            with self.subTest(titulo=figura.layout.title.text):
                self.assertIsInstance(figura, Figure)
                self.assertGreater(len(figura.data), 0)
                self.assertTrue(figura.to_json())

    def test_contexto_treino_de_artefatos_em_cache(self):
        with patch.object(av, "carregar_modelo_validado", side_effect=AssertionError("Modelo carregado")):
            contexto = views.obter_contexto_treino(self.dashboard, av.INCREMENTED, "lightgbm")
        with patch.object(views, "_ler_artefato_treino", side_effect=AssertionError("Arquivo relido")):
            self.assertIs(contexto, views.obter_contexto_treino(self.dashboard, av.INCREMENTED, "lightgbm"))
        self.assertTrue(contexto["png"].startswith(b"\x89PNG"))
        self.assertIsInstance(views.fig_trials(contexto["trials"], contexto["melhor_trial"]), Figure)


class TestSimulacaoDashboard(unittest.TestCase):
    def test_campos_json_safe_e_derivacao_automatica(self):
        for features in (av.FEATURES_CLEAN, av.FEATURES[av.INCREMENTED]):
            with self.subTest(features=features):
                campos = widgets._campos_caso(features)
                for campo in campos.values():
                    self.addCleanup(campo.close)
                    json.dumps(campo.get_state(), allow_nan=False)
                    self.assertEqual(campo.value, "")
                for nome in sim.CAMPOS_INR_DERIVADOS:
                    self.assertTrue(campos[nome].disabled)
                for nome in sim.CAMPOS_INR_ORIGEM:
                    campos[nome].value = str(CASO[nome])
                self.assertEqual([campos[nome].value for nome in sim.CAMPOS_INR_DERIVADOS], ["2.5", "-0.125"])
                self.assertEqual(tuple(widgets._valores_caso(campos)), features)
                self.assertEqual(widgets._valores_caso(campos)["dose_atual"], "")
                campos["dose_atual"].value = "0"
                self.assertEqual(widgets._valores_caso(campos)["dose_atual"], "0")
                campos["inr_min"].value = "4"
                self.assertEqual([campos[nome].value for nome in sim.CAMPOS_INR_DERIVADOS], ["", ""])
                with self.assertRaisesRegex(ValueError, "inr_min"):
                    widgets._valores_caso(campos)

    def test_clean_valido_e_ordem(self):
        self.assertEqual(sim.validar_caso_clean(CASO), CASO)
        self.assertEqual(tuple(sim.validar_caso_clean(CASO)), av.FEATURES_CLEAN)
        with self.assertRaisesRegex(ValueError, "ordem"):
            sim.validar_caso_clean(dict(reversed(CASO.items())))

    def test_clean_entradas_invalidas(self):
        for campo, valor in [("dose_atual", np.nan), ("inr", np.inf), ("dose_atual", -0.01),
                             ("inr_min", 4), ("inr", 0), ("inr_medio_alvo", -1)]:
            with self.subTest(campo=campo, valor=valor), self.assertRaises(ValueError):
                sim.validar_caso_clean({**CASO, campo: valor})

    def test_inr_inconsistente_bloqueado_nos_tres_modos(self):
        completo = sim.derivar_features_incremented(CASO, DATA, HISTORICO).features
        for campo, valor in (("inr_medio_alvo", 2.6), ("inr_medio_erro", 0.125)):
            clean = {**CASO, campo: valor}
            manual = {**completo, campo: valor}
            with self.subTest(campo=campo, modo="clean"), self.assertRaisesRegex(ValueError, campo):
                sim.validar_caso_clean(clean)
            with self.subTest(campo=campo, modo="histórico"), self.assertRaisesRegex(ValueError, campo):
                sim.derivar_features_incremented(clean, DATA, HISTORICO)
            with self.subTest(campo=campo, modo="manual"), self.assertRaisesRegex(ValueError, campo):
                sim.validar_incremented_avancado(manual, historico_atestado=True)

    def test_inr_aceita_arredondamento_e_preserva_valores_derivados(self):
        clean = {**CASO, "inr_medio_alvo": 2.5 + 1e-12, "inr_medio_erro": -0.125 - 1e-12}
        self.assertEqual(sim.validar_caso_clean(clean), CASO)
        historico = sim.derivar_features_incremented(clean, DATA, HISTORICO).features
        self.assertEqual({nome: historico[nome] for nome in CASO}, CASO)
        manual = sim.validar_incremented_avancado({**historico, **clean}, historico_atestado=True)
        self.assertEqual(manual, historico)

    def test_incremented_lags_rolling_ordem_e_virada_ano(self):
        caso = sim.derivar_features_incremented(CASO, DATA, list(reversed(HISTORICO)))
        self.assertEqual(caso.history_count, 4)
        self.assertEqual(caso.history_latest_date, pd.Timestamp("2025-12-26"))
        self.assertEqual(tuple(caso.features), av.FEATURES[av.INCREMENTED])
        esperado = (1, 2.3, 2.1, 2.0, 1.8, 2.2, 2.05, 32, 31, 31.5)
        np.testing.assert_allclose(list(caso.features.values())[6:], esperado)
        self.assertEqual(caso.features["inr"], CASO["inr"])

    def test_incremented_historico_insuficiente(self):
        with self.assertRaisesRegex(ValueError, "histórico elegível insuficiente"):
            sim.derivar_features_incremented(CASO, DATA, HISTORICO[:3])

    def test_incremented_data_igual_futura_e_empate_duplicado(self):
        for data in (DATA, date(2026, 2, 1)):
            with self.subTest(data=data), self.assertRaisesRegex(ValueError, "estritamente anterior"):
                sim.derivar_features_incremented(CASO, DATA, [*HISTORICO, {**HISTORICO[0], "data": data}])
        with self.assertRaisesRegex(ValueError, "ordens distintas"):
            sim.derivar_features_incremented(CASO, DATA, [*HISTORICO, HISTORICO[0]])

    def test_incremented_avancado_validacoes(self):
        derivado = sim.derivar_features_incremented(CASO, DATA, HISTORICO).features
        self.assertEqual(sim.validar_incremented_avancado(derivado, historico_atestado=True), derivado)
        with self.assertRaisesRegex(ValueError, "insuficiente"):
            sim.validar_incremented_avancado(derivado, historico_atestado=False)
        for incorreto in (dict(reversed(derivado.items())), {**derivado, "month": 1.5},
                          {**derivado, "inr_lag_4": np.nan}, {**derivado, "inr_roll_window_2": 3.0}):
            with self.assertRaises(ValueError):
                sim.validar_incremented_avancado(incorreto, historico_atestado=True)

    def test_paridade_com_treino_congelado(self):
        treino = {
            base: pd.read_excel(RAIZ / av.SPLIT / base / "train.xlsx", sheet_name="dados")
            for base in av.DATASETS
        }
        clean = treino[av.CLEAN].sort_values(["test_data", "record_id"])
        incremented = treino[av.INCREMENTED]
        self.assertTrue(clean["test_data"].eq(clean["test_data"].dt.normalize()).all())
        self.assertTrue(incremented["test_data"].eq(incremented["test_data"].dt.normalize()).all())
        empatados = incremented.loc[incremented.duplicated(["paciente", "test_data"], keep=False)]
        exemplos = pd.concat([incremented.sample(n=24, random_state=42), empatados.head(12)]).drop_duplicates("record_id")
        for _, atual in exemplos.iterrows():
            anterior = clean.loc[clean["paciente"].eq(atual.paciente) & clean["test_data"].lt(atual.test_data)]
            eventos = anterior.rename(columns={"test_data": "data"})[["data", "inr", "dose_atual"]].to_dict("records")
            caso = sim.derivar_features_incremented({f: atual[f] for f in av.FEATURES_CLEAN}, atual.test_data, eventos)
            self.assertEqual(caso.history_count, atual.history_count)
            self.assertEqual(caso.history_latest_date, atual.history_latest_date)
            np.testing.assert_allclose(list(caso.features.values()), atual[list(av.FEATURES[av.INCREMENTED])].astype(float),
                                       atol=1e-12, rtol=1e-12)

    def test_inferencia_cache_ordem_e_integridade_publicacao(self):
        def hashes():
            return {p.name: av._hash_arquivo(p) for p in PUBLICACAO.iterdir()}

        visitados = []

        class Estimador:
            def __init__(self, pacote):
                self.pacote = pacote

            def predict(self, x):
                visitados.append((self.pacote, tuple(x), len(x)))
                return x["dose_atual"].to_numpy()

        antes = hashes()
        cache = sim.CacheSimulacao(RAIZ)
        derivado = sim.derivar_features_incremented(CASO, DATA, HISTORICO).features
        with patch.object(av, "validar_pacote_modelo", side_effect=lambda raiz, d, m, *args: (d, m)), \
                patch.object(av, "validar_ambiente"), \
                patch.object(av, "carregar_modelo_validado", side_effect=Estimador) as carregar:
            with self.assertRaises(ValueError):
                sim.predizer_caso_ficticio({**CASO, "inr": np.inf}, av.CLEAN, cache)
            carregar.assert_not_called()
            for dataset, caso in [(av.CLEAN, CASO), (av.CLEAN, CASO), (av.INCREMENTED, derivado)]:
                previsoes = sim.predizer_caso_ficticio(caso, dataset, cache)
                self.assertEqual(list(previsoes.modelo), list(av.MODELOS))
                np.testing.assert_array_equal(previsoes.predito, [CASO["dose_atual"]] * 4)
            self.assertEqual(carregar.call_count, 8)
        self.assertEqual(len(visitados), 12)
        for (base, _), colunas, n in visitados:
            self.assertEqual(colunas, av.FEATURES[base])
            self.assertEqual(n, 1)
        self.assertEqual(hashes(), antes)
