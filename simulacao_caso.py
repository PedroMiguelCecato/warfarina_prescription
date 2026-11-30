"""Validação e inferência experimental de casos fictícios, em memória."""

from dataclasses import dataclass, field
from datetime import date, datetime
from functools import cached_property
from numbers import Integral
from pathlib import Path

import numpy as np
import pandas as pd

import avaliacao_final_utils as av


TITULO = "SIMULAÇÃO / INFERÊNCIA EXPERIMENTAL"
AVISO = "As predições são experimentais e destinam-se exclusivamente à análise retrospectiva."
HISTORICO_INSUFICIENTE = "Modelo incremented indisponível — histórico elegível insuficiente."
AVISO_AVANCADO = "Entrada declarada. A origem histórica das features não pode ser verificada neste modo."
CAMPOS_INR_ORIGEM = ("inr", "inr_min", "inr_max")
CAMPOS_INR_DERIVADOS = ("inr_medio_alvo", "inr_medio_erro")


def _numero(valor, campo):
    try:
        valor = float(valor)
    except (TypeError, ValueError, OverflowError) as erro:
        raise ValueError(f"Preencha {campo} com um número finito.") from erro
    if not np.isfinite(valor):
        raise ValueError(f"Preencha {campo} com um número finito.")
    return valor


def _linha(caso, dataset):
    features = av.FEATURES[dataset]
    if tuple(caso) != features:
        raise ValueError(f"Informe as features de {dataset} na ordem do treinamento.")
    return {campo: _numero(caso[campo], campo) for campo in features}


def derivar_inr(inr, inr_min, inr_max):
    inr = _numero(inr, "inr")
    inr_min = _numero(inr_min, "inr_min")
    inr_max = _numero(inr_max, "inr_max")
    if min(inr, inr_min, inr_max) <= 0:
        raise ValueError("O INR e os valores-alvo de INR devem ser positivos.")
    if inr_min > inr_max:
        raise ValueError("inr_min deve ser menor ou igual a inr_max.")
    alvo = _numero((inr_min + inr_max) / 2, "inr_medio_alvo")
    return {"inr_medio_alvo": alvo, "inr_medio_erro": inr - alvo}


def validar_caso_clean(caso):
    """Normaliza os seis valores na ordem congelada e confere as derivações de INR."""
    linha = _linha(caso, av.CLEAN)
    if linha["dose_atual"] < 0:
        raise ValueError("dose_atual deve ser não negativa.")
    derivados = derivar_inr(*(linha[campo] for campo in CAMPOS_INR_ORIGEM))
    for campo, esperado in derivados.items():
        if not np.isclose(linha[campo], esperado, rtol=1e-10, atol=1e-10):
            raise ValueError(f"{campo} deve corresponder ao valor derivado de inr, inr_min e inr_max.")
    linha.update(derivados)
    return linha


def _data(valor, campo):
    try:
        if not isinstance(valor, (str, date, datetime, np.datetime64)):
            raise ValueError
        data = pd.Timestamp(valor)
        if pd.isna(data) or data.tz is not None:
            raise ValueError
    except (TypeError, ValueError, OverflowError) as erro:
        raise ValueError(f"Informe {campo} como data válida, sem fuso horário.") from erro
    return data


@dataclass(frozen=True)
class CasoIncremented:
    features: dict
    history_count: int
    history_latest_date: pd.Timestamp


def derivar_features_incremented(caso, data_atual, historico):
    """Fotografia da EDA para uma única consulta, com uma linha por evento anterior elegível."""
    linha = validar_caso_clean(caso)
    atual = _data(data_atual, "a data da consulta")
    eventos = []
    for posicao, evento in enumerate(historico, start=1):
        data = _data(evento.get("data"), f"a data do evento {posicao}")
        if data >= atual:
            raise ValueError(f"Evento {posicao}: a data deve ser estritamente anterior à consulta atual.")
        ordem = evento.get("ordem", posicao)
        if isinstance(ordem, bool) or not isinstance(ordem, Integral) or ordem < 1:
            raise ValueError(f"Evento {posicao}: informe uma ordem inteira positiva para desempate.")
        inr = _numero(evento.get("inr"), f"INR do evento {posicao}")
        dose = _numero(evento.get("dose_atual"), f"dose atual do evento {posicao}")
        if inr <= 0 or dose < 0:
            raise ValueError(f"Evento {posicao}: INR deve ser positivo e dose atual não negativa.")
        eventos.append((data, ordem, inr, dose))
    if len({evento[:2] for evento in eventos}) != len(eventos):
        raise ValueError("Informe ordens distintas para consultas históricas no mesmo instante.")
    if len(eventos) < 4:
        raise ValueError(HISTORICO_INSUFICIENTE)
    eventos.sort()
    inrs = [evento[2] for evento in eventos[-4:][::-1]]
    doses = [evento[3] for evento in eventos[-2:][::-1]]
    linha.update({
        "month": atual.month,
        **{f"inr_lag_{i}": v for i, v in enumerate(inrs, start=1)},
        "inr_roll_window_2": np.mean(inrs[:2]),
        "inr_roll_window_4": np.mean(inrs),
        "dose_atual_lag_1": doses[0],
        "dose_atual_lag_2": doses[1],
        "dose_atual_roll_window_2": np.mean(doses),
    })
    return CasoIncremented(validar_caso_incremented(linha), len(eventos), eventos[-1][0])


def validar_caso_incremented(caso):
    linha = _linha(caso, av.INCREMENTED)
    linha.update(validar_caso_clean({c: linha[c] for c in av.FEATURES_CLEAN}))
    mes = linha["month"]
    if not mes.is_integer() or not 1 <= mes <= 12:
        raise ValueError("month deve ser um mês inteiro de 1 a 12.")
    linha["month"] = int(mes)
    for campo, prefixo, janela in (
        ("inr_roll_window_2", "inr", 2), ("inr_roll_window_4", "inr", 4),
        ("dose_atual_roll_window_2", "dose_atual", 2),
    ):
        lags = [linha[f"{prefixo}_lag_{i}"] for i in range(1, janela + 1)]
        if min(lags) < 0 or (prefixo == "inr" and min(lags) == 0):
            raise ValueError("Os lags exigem INR positivo e dose atual não negativa.")
        if not np.isclose(linha[campo], np.mean(lags), rtol=1e-10, atol=1e-10):
            raise ValueError(f"{campo} deve corresponder à média dos lags informados.")
    return linha


def validar_incremented_avancado(caso, *, historico_atestado):
    if not historico_atestado:
        raise ValueError(HISTORICO_INSUFICIENTE)
    return validar_caso_incremented(caso)


def carregar_manifesto_fonte(raiz):
    """Valida a âncora do inventário. Cada consumidor confere os arquivos que usa."""
    caminho = av._caminho_local(Path(raiz), av.AUDITORIA)
    manifesto = av._ler_json(caminho, av.AUDITORIA_SHA256)
    av._validar_ids(manifesto, "Auditoria", "id_rodada_sha256")
    av._exigir(manifesto.get("versao_manifesto") == 1 and manifesto.get("algoritmo_hash") == "SHA-256",
               "Versão ou algoritmo do manifesto de auditoria incompatível.")
    av._validar_inventario(manifesto, av._inventario_oficial())
    return manifesto


@dataclass
class CacheSimulacao:
    """Estado local ao kernel. Só um caso válido demanda o pacote de sua base."""

    raiz: Path
    _modelos: dict = field(default_factory=dict, init=False, repr=False)

    @cached_property
    def manifesto(self):
        return carregar_manifesto_fonte(self.raiz)

    @cached_property
    def protocolo(self):
        return av.validar_protocolo(self.raiz)

    @cached_property
    def config(self):
        rel = av.SPLIT / "configuracao_split.json"
        entrada = next(e for e in self.manifesto["arquivos"] if e["caminho"] == rel.as_posix())
        config = av._ler_json(av._caminho_local(self.raiz, rel), entrada["sha256"])
        av._exigir(config.get("split_id") == av.SPLIT_ID, "Split ID divergente na configuração.")
        return config


def carregar_modelos_simulacao(cache, dataset):
    if dataset not in av.DATASETS:
        raise ValueError("Selecione uma base de simulação válida.")
    faltantes = [m for m in av.MODELOS if (dataset, m) not in cache._modelos]
    pacotes = {
        m: av.validar_pacote_modelo(cache.raiz, dataset, m, cache.config, cache.manifesto)
        for m in faltantes
    }
    if pacotes:
        av.validar_ambiente(cache.protocolo, pacotes.values())
        for modelo, pacote in pacotes.items():
            cache._modelos[dataset, modelo] = av.carregar_modelo_validado(pacote)
    return {m: cache._modelos[dataset, m] for m in av.MODELOS}


def predizer_caso_ficticio(caso, dataset, cache):
    """Aplica apenas os quatro ajustes da base a uma linha de dados fictícios."""
    if dataset not in av.DATASETS:
        raise ValueError("Selecione uma base de simulação válida.")
    validar = validar_caso_clean if dataset == av.CLEAN else validar_caso_incremented
    dados = pd.DataFrame([validar(caso)])
    x = av.construir_X(dados, dataset, list(av.FEATURES[dataset]))
    modelos = carregar_modelos_simulacao(cache, dataset)
    valores = []
    for nome, modelo in modelos.items():
        predito = np.asarray(modelo.predict(x), dtype=float)
        if predito.shape != (1,) or not np.isfinite(predito[0]):
            raise ValueError(f"{av.ROTULOS_MODELOS[nome]} retornou uma predição experimental inválida.")
        valores.append(predito[0])
    return pd.DataFrame({"modelo": list(modelos), "predito": valores})
